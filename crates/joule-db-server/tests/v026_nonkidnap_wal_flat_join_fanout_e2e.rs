//! End-to-end verification suite for JouleDB v0.26.0:
//! 1. Non-Kidnapping Single-Wave `GroupSync` WAL Leader Hand-Off (`drop(synced)` before `wake_all_waiters`)
//!    + Zero-Alloc `pgwire` `Describe Portal` (`b'D'`) under 16-client TCP concurrency + cold WAL reopen.
//! 2. Worker-Folded Unboxed Medium-Domain Integer `GROUP BY` (`4,097..=524,288` keys) + Zero-JSON
//!    `execute_segmented_to_table_columns` (`TPC-H Q15` `10,000`-key `revenue0` `.jcol` `VIEW`) +
//!    Small-Domain L1/L2 Flat-Array Multi-Table Join `GROUP BY` (`Q05`/`Q07`/`Q08`/`Q09`/`Q12`).
//! 3. Parallel Speculative `WORLD FANOUT SNAPSHOT` (`std::thread::scope` across `K` isolated CoW child
//!    worlds + 4-sort algebraic `MERGE INTO`) + `WORLD PRUNE SNAPSHOTS` across SQL, REST, and `81` MCP Tools.

use arrow::array::{Float64Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use inv_mcp_core::ToolCallRequest;
use joule_db_server::mcp_bridge::DatabaseToolHandler;
use joule_db_server::mcp_transport::all_sota_tool_definitions;
use joule_db_server::pgwire::{PgWireConfig, PgWireServer};
use joule_db_server::query::{QueryExecutor, QueryRequest, SimpleQueryExecutor};
use joule_db_server::world_commit::{WorldCapabilityPolicy, WorldHttpState};
use joule_db_server::world_mount::world_mount_router;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
use tower::ServiceExt;

fn exec_sql(
    db: &SimpleQueryExecutor,
    sql: &str,
    args: Vec<serde_json::Value>,
    session_id: Option<String>,
    branch_id: Option<String>,
) -> joule_db_server::query::QueryResponse {
    db.execute(&QueryRequest {
        sql: sql.to_string(),
        args,
        session_id,
        branch_id,
        ..Default::default()
    })
    .unwrap_or_else(|e| panic!("SQL failed `{sql}`: {} ({})", e.message, e.code))
}

fn send_pg_msg(stream: &mut TcpStream, tag: u8, body: &[u8]) {
    let len = (body.len() + 4) as i32;
    let mut pkt = Vec::with_capacity(1 + 4 + body.len());
    pkt.push(tag);
    pkt.extend_from_slice(&len.to_be_bytes());
    pkt.extend_from_slice(body);
    stream.write_all(&pkt).expect("write pg pkt");
}

fn read_until_ready_for_query(stream: &mut TcpStream) -> Vec<(u8, Vec<u8>)> {
    let mut frames = Vec::new();
    loop {
        let mut hdr = [0u8; 5];
        stream.read_exact(&mut hdr).expect("read pg hdr");
        let tag = hdr[0];
        let len = i32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
        let mut body = vec![0u8; len.saturating_sub(4)];
        if !body.is_empty() {
            stream.read_exact(&mut body).expect("read pg body");
        }
        frames.push((tag, body));
        if tag == b'Z' {
            break;
        }
    }
    frames
}

fn connect_pgwire_tcp(port: u16) -> TcpStream {
    let mut client = {
        let mut s = None;
        for _ in 0..80 {
            if let Ok(c) = TcpStream::connect(format!("127.0.0.1:{port}")) {
                let _ = c.set_nodelay(true);
                s = Some(c);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(15));
        }
        s.expect("connect pgwire")
    };
    let mut startup_body = Vec::new();
    startup_body.extend_from_slice(&196608i32.to_be_bytes());
    startup_body.extend_from_slice(b"user\0postgres\0\0");
    let startup_len = (startup_body.len() + 4) as i32;
    client
        .write_all(&startup_len.to_be_bytes())
        .expect("startup len");
    client.write_all(&startup_body).expect("startup body");
    let _ = read_until_ready_for_query(&mut client);
    client
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_v026_nonkidnapping_wal_and_zero_alloc_describe_portal_pgwire() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("oltp_v026_db");
    let expected_sum: i64;
    let expected_hist: i64;

    {
        let db = Arc::new(SimpleQueryExecutor::open(&db_path));
        exec_sql(
            &db,
            "CREATE TABLE accounts (id BIGINT, wh_id BIGINT, balance BIGINT)",
            vec![],
            None,
            None,
        );
        exec_sql(
            &db,
            "CREATE TABLE history (seq BIGINT, acct_id BIGINT, delta BIGINT)",
            vec![],
            None,
            None,
        );
        for id in 1..=320i64 {
            let wh = ((id - 1) / 32) + 1;
            exec_sql(
                &db,
                "INSERT INTO accounts (id, wh_id, balance) VALUES ($1, $2, 1000)",
                vec![serde_json::json!(id), serde_json::json!(wh)],
                None,
                None,
            );
        }

        let std_listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = std_listener.local_addr().expect("addr").port();
        drop(std_listener);

        let srv = Arc::new(PgWireServer::new(
            PgWireConfig {
                bind_addr: format!("127.0.0.1:{port}"),
                ..Default::default()
            },
            db.clone(),
        ));
        let srv_bg = srv.clone();
        let srv_handle = tokio::spawn(async move {
            let _ = srv_bg.run().await;
        });

        let committed_delta = Arc::new(AtomicI64::new(0));
        let committed_txns = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();

        for tid in 0..16usize {
            let cd = committed_delta.clone();
            let ct = committed_txns.clone();
            handles.push(std::thread::spawn(move || {
                let mut cli = connect_pgwire_tcp(port);
                // Prepare named statements including SELECT + BEGIN + UPDATE + INSERT + COMMIT
                for (sname, qsql) in [
                    ("s_b", "BEGIN"),
                    ("s_r", "SELECT balance FROM accounts WHERE id = $1"),
                    (
                        "s_u",
                        "UPDATE accounts SET balance = balance + $1 WHERE id = $2",
                    ),
                    (
                        "s_i",
                        "INSERT INTO history (seq, acct_id, delta) VALUES ($1, $2, $3)",
                    ),
                    ("s_c", "COMMIT"),
                ] {
                    let mut p = Vec::new();
                    p.extend_from_slice(sname.as_bytes());
                    p.push(0);
                    p.extend_from_slice(qsql.as_bytes());
                    p.push(0);
                    p.extend_from_slice(&0i16.to_be_bytes());
                    send_pg_msg(&mut cli, b'P', &p);
                }
                send_pg_msg(&mut cli, b'S', &[]);
                let _ = read_until_ready_for_query(&mut cli);

                for step in 0..20usize {
                    let acct_id = ((tid * 20 + step) % 320 + 1) as i64;
                    let delta = ((tid as i64) + 1) * 5;
                    let seq = (tid * 1000 + step) as i64;
                    let a_str = acct_id.to_string();
                    let d_str = delta.to_string();
                    let s_str = seq.to_string();

                    // First exercise `Bind + Describe Portal ('P') + Execute + Sync` on SELECT
                    let mut br = Vec::new();
                    br.extend_from_slice(b"\0s_r\0");
                    br.extend_from_slice(&0i16.to_be_bytes());
                    br.extend_from_slice(&1i16.to_be_bytes());
                    br.extend_from_slice(&(a_str.len() as i32).to_be_bytes());
                    br.extend_from_slice(a_str.as_bytes());
                    br.extend_from_slice(&0i16.to_be_bytes());
                    send_pg_msg(&mut cli, b'B', &br);
                    send_pg_msg(&mut cli, b'D', b"P\0");
                    send_pg_msg(&mut cli, b'E', &[0, 0, 0, 0, 0]);
                    send_pg_msg(&mut cli, b'S', &[]);
                    let r_frames = read_until_ready_for_query(&mut cli);
                    assert!(
                        r_frames.iter().any(|(t, _)| *t == b'T'),
                        "SELECT Describe Portal must emit RowDescription ('T')"
                    );

                    // Pipelined `[B][D(P)][E]` across BEGIN -> UPDATE -> INSERT -> COMMIT + `[S]`
                    for sname in [b"\0s_b\0".as_slice()] {
                        let mut b0 = Vec::from(sname);
                        b0.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
                        send_pg_msg(&mut cli, b'B', &b0);
                        send_pg_msg(&mut cli, b'D', b"P\0");
                        send_pg_msg(&mut cli, b'E', &[0, 0, 0, 0, 0]);
                    }

                    let mut b1 = Vec::from(b"\0s_u\0".as_slice());
                    b1.extend_from_slice(&0i16.to_be_bytes());
                    b1.extend_from_slice(&2i16.to_be_bytes());
                    for p in [&d_str, &a_str] {
                        b1.extend_from_slice(&(p.len() as i32).to_be_bytes());
                        b1.extend_from_slice(p.as_bytes());
                    }
                    b1.extend_from_slice(&0i16.to_be_bytes());
                    send_pg_msg(&mut cli, b'B', &b1);
                    send_pg_msg(&mut cli, b'D', b"P\0");
                    send_pg_msg(&mut cli, b'E', &[0, 0, 0, 0, 0]);

                    let mut b2 = Vec::from(b"\0s_i\0".as_slice());
                    b2.extend_from_slice(&0i16.to_be_bytes());
                    b2.extend_from_slice(&3i16.to_be_bytes());
                    for p in [&s_str, &a_str, &d_str] {
                        b2.extend_from_slice(&(p.len() as i32).to_be_bytes());
                        b2.extend_from_slice(p.as_bytes());
                    }
                    b2.extend_from_slice(&0i16.to_be_bytes());
                    send_pg_msg(&mut cli, b'B', &b2);
                    send_pg_msg(&mut cli, b'D', b"P\0");
                    send_pg_msg(&mut cli, b'E', &[0, 0, 0, 0, 0]);

                    let mut b3 = Vec::from(b"\0s_c\0".as_slice());
                    b3.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
                    send_pg_msg(&mut cli, b'B', &b3);
                    send_pg_msg(&mut cli, b'D', b"P\0");
                    send_pg_msg(&mut cli, b'E', &[0, 0, 0, 0, 0]);
                    send_pg_msg(&mut cli, b'S', &[]);

                    let w_frames = read_until_ready_for_query(&mut cli);
                    let nodata_cnt = w_frames.iter().filter(|(t, _)| *t == b'n').count();
                    assert!(
                        nodata_cnt >= 1,
                        "non-row Describe Portal must emit NoData ('n')"
                    );
                    let had_err = w_frames.iter().any(|(t, _)| *t == b'E');
                    if !had_err {
                        cd.fetch_add(delta, Ordering::Relaxed);
                        ct.fetch_add(1, Ordering::Relaxed);
                    } else {
                        send_pg_msg(&mut cli, b'Q', b"ROLLBACK\0");
                        let _ = read_until_ready_for_query(&mut cli);
                    }
                }
                send_pg_msg(&mut cli, b'X', &[]);
            }));
        }

        for h in handles {
            h.join().expect("worker join");
        }
        srv.shutdown();
        let _ = srv_handle.await;

        let ok_txns = committed_txns.load(Ordering::Relaxed);
        assert!(
            ok_txns >= 120,
            "expected high concurrency commits, got {ok_txns}"
        );
        expected_sum = 320 * 1000 + committed_delta.load(Ordering::Relaxed);
        expected_hist = ok_txns as i64;

        let live = exec_sql(
            &db,
            "SELECT COUNT(*), SUM(balance) FROM accounts",
            vec![],
            None,
            None,
        );
        assert_eq!(live.rows[0][0], serde_json::json!(320));
        assert_eq!(live.rows[0][1], serde_json::json!(expected_sum));
    }

    // Reopen from cold WAL on disk and verify zero lost or torn commits!
    let reopened = SimpleQueryExecutor::open(&db_path);
    let chk = exec_sql(
        &reopened,
        "SELECT COUNT(*), SUM(balance) FROM accounts",
        vec![],
        None,
        None,
    );
    assert_eq!(chk.rows[0][0], serde_json::json!(320));
    assert_eq!(chk.rows[0][1], serde_json::json!(expected_sum));
    let hchk = exec_sql(
        &reopened,
        "SELECT COUNT(*) FROM history",
        vec![],
        None,
        None,
    );
    assert_eq!(hchk.rows[0][0], serde_json::json!(expected_hist));
}

#[test]
fn test_v026_execute_segmented_to_table_columns_and_small_domain_join_groupby() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = SimpleQueryExecutor::open(dir.path());

    // Create tables where `lineitem` spills to `.jcol` (`> 131,072` rows default threshold: 160,000 rows)
    // and `l_suppkey` spans `1..=10,000` (exercising `4,097..=524,288` medium-domain flat array &
    // `execute_segmented_to_table_columns`!).
    exec_sql(
        &db,
        "CREATE TABLE supplier (s_suppkey BIGINT, s_name TEXT, s_nationkey BIGINT)",
        vec![],
        None,
        None,
    );
    exec_sql(
        &db,
        "CREATE TABLE nation (n_nationkey BIGINT, n_name TEXT)",
        vec![],
        None,
        None,
    );
    exec_sql(
        &db,
        "CREATE TABLE orders (o_orderkey BIGINT, o_orderdate TEXT)",
        vec![],
        None,
        None,
    );
    exec_sql(
        &db,
        "CREATE TABLE lineitem (l_orderkey BIGINT, l_suppkey BIGINT, l_extendedprice FLOAT, l_discount FLOAT, l_shipdate TEXT, l_shipmode TEXT)",
        vec![],
        None,
        None,
    );

    let nations = ["ALGERIA", "BRAZIL", "CANADA", "FRANCE", "JAPAN"];
    for (ni, nname) in nations.iter().enumerate() {
        exec_sql(
            &db,
            "INSERT INTO nation VALUES ($1, $2)",
            vec![serde_json::json!(ni as i64), serde_json::json!(*nname)],
            None,
            None,
        );
    }

    // Bulk load 10,000 suppliers
    {
        let sup_schema = Arc::new(Schema::new(vec![
            Field::new("s_suppkey", DataType::Int64, false),
            Field::new("s_name", DataType::Utf8, false),
            Field::new("s_nationkey", DataType::Int64, false),
        ]));
        let skeys: Vec<i64> = (1..=10_000).collect();
        let snames: Vec<String> = skeys.iter().map(|k| format!("Supplier#{k:05}")).collect();
        let snats: Vec<i64> = skeys.iter().map(|k| k % 5).collect();
        let batch = RecordBatch::try_new(
            sup_schema,
            vec![
                Arc::new(Int64Array::from(skeys)),
                Arc::new(StringArray::from(snames)),
                Arc::new(Int64Array::from(snats)),
            ],
        )
        .expect("sup batch");
        let sup_cols = vec![
            "s_suppkey".to_string(),
            "s_name".to_string(),
            "s_nationkey".to_string(),
        ];
        let _ = db
            .bulk_insert_arrow("supplier", &sup_cols, &[batch])
            .expect("col arrow")
            .expect("load supplier");
    }

    // Bulk load 40,000 orders (`o_orderdate` across 1994..1997)
    {
        let ord_schema = Arc::new(Schema::new(vec![
            Field::new("o_orderkey", DataType::Int64, false),
            Field::new("o_orderdate", DataType::Utf8, false),
        ]));
        let okeys: Vec<i64> = (1..=40_000).map(|k| k * 4).collect();
        let odates: Vec<String> = (1..=40_000)
            .map(|k| format!("{}-0{}-15", 1994 + (k % 4), 1 + (k % 6)))
            .collect();
        let batch = RecordBatch::try_new(
            ord_schema,
            vec![
                Arc::new(Int64Array::from(okeys)),
                Arc::new(StringArray::from(odates)),
            ],
        )
        .expect("ord batch");
        let ord_cols = vec!["o_orderkey".to_string(), "o_orderdate".to_string()];
        let _ = db
            .bulk_insert_arrow("orders", &ord_cols, &[batch])
            .expect("col arrow")
            .expect("load orders");
    }

    // Bulk load 300,000 lineitem rows (> default 262,144 `.jcol` spill threshold!)
    let n_li = 300_000usize;
    let mut expected_rev_by_supp: HashMap<i64, f64> = HashMap::new();
    let mut expected_q09_like: HashMap<(String, i64), f64> = HashMap::new();
    let shipmodes = ["AIR", "MAIL", "RAIL", "SHIP", "TRUCK"];
    {
        let li_schema = Arc::new(Schema::new(vec![
            Field::new("l_orderkey", DataType::Int64, false),
            Field::new("l_suppkey", DataType::Int64, false),
            Field::new("l_extendedprice", DataType::Float64, false),
            Field::new("l_discount", DataType::Float64, false),
            Field::new("l_shipdate", DataType::Utf8, false),
            Field::new("l_shipmode", DataType::Utf8, false),
        ]));
        let mut l_ok = Vec::with_capacity(n_li);
        let mut l_sk = Vec::with_capacity(n_li);
        let mut l_ep = Vec::with_capacity(n_li);
        let mut l_dc = Vec::with_capacity(n_li);
        let mut l_sd = Vec::with_capacity(n_li);
        let mut l_sm = Vec::with_capacity(n_li);

        for i in 0..n_li {
            let ord_idx = (i % 40_000) + 1;
            let okey = (ord_idx as i64) * 4;
            let skey = ((i % 10_000) + 1) as i64;
            let ep = 100.0 + ((i % 50) as f64) * 10.0 + (if skey == 7778 { 500.0 } else { 0.0 });
            let dc = ((i % 5) as f64) * 0.02;
            let yr = 1995 + (i % 3);
            let mo = 1 + (i % 6);
            let sdate = format!("{yr:04}-{mo:02}-10");
            let smode = shipmodes[i % shipmodes.len()];
            let rev = ep * (1.0 - dc);

            if sdate.as_str() >= "1996-01-01" && sdate.as_str() < "1996-04-01" {
                *expected_rev_by_supp.entry(skey).or_insert(0.0) += rev;
            }
            let nat = nations[(skey % 5) as usize].to_string();
            let o_yr = (1994 + (ord_idx % 4)) as i64;
            *expected_q09_like.entry((nat, o_yr)).or_insert(0.0) += rev;

            l_ok.push(okey);
            l_sk.push(skey);
            l_ep.push(ep);
            l_dc.push(dc);
            l_sd.push(sdate);
            l_sm.push(smode.to_string());
        }
        let batch = RecordBatch::try_new(
            li_schema,
            vec![
                Arc::new(Int64Array::from(l_ok)),
                Arc::new(Int64Array::from(l_sk)),
                Arc::new(Float64Array::from(l_ep)),
                Arc::new(Float64Array::from(l_dc)),
                Arc::new(StringArray::from(l_sd)),
                Arc::new(StringArray::from(l_sm)),
            ],
        )
        .expect("li batch");
        let li_cols = vec![
            "l_orderkey".to_string(),
            "l_suppkey".to_string(),
            "l_extendedprice".to_string(),
            "l_discount".to_string(),
            "l_shipdate".to_string(),
            "l_shipmode".to_string(),
        ];
        let _ = db
            .bulk_insert_arrow("lineitem", &li_cols, &[batch])
            .expect("col arrow")
            .expect("load lineitem");
    }
    assert!(
        db.amorphic().disk_column_table("lineitem").is_some(),
        "300k-row lineitem must spill to .jcol DiskColumnTable"
    );

    // 1. Verify `Q15` `revenue0` VIEW (`10,000` integer keys -> `execute_segmented_to_table_columns`!)
    exec_sql(
        &db,
        "CREATE VIEW revenue0 (supplier_no, total_revenue) AS \
         SELECT l_suppkey, SUM(l_extendedprice * (1.0 - l_discount)) \
         FROM lineitem \
         WHERE l_shipdate >= CAST('1996-01-01' AS date) AND l_shipdate < CAST('1996-04-01' AS date) \
         GROUP BY l_suppkey",
        vec![],
        None,
        None,
    );
    let q15 = exec_sql(
        &db,
        "SELECT s_suppkey, s_name, total_revenue \
         FROM supplier, revenue0 \
         WHERE s_suppkey = supplier_no \
           AND total_revenue = (SELECT MAX(total_revenue) FROM revenue0) \
         ORDER BY s_suppkey",
        vec![],
        None,
        None,
    );
    assert_eq!(q15.rows.len(), 1);
    assert_eq!(q15.rows[0][0], serde_json::json!(7778));
    let got_max = q15.rows[0][2].as_f64().expect("float");
    let exp_max = expected_rev_by_supp[&7778];
    assert!(
        (got_max - exp_max).abs() < 1e-4,
        "Q15 revenue mismatch: got {got_max} vs expected {exp_max}"
    );

    // 2. Verify Small-Domain L1/L2 Flat-Array Join `GROUP BY` (`BranchTextDict` + `BranchDictMapped` `EXTRACT(YEAR ...)`)
    let q09 = exec_sql(
        &db,
        "SELECT n.n_name, EXTRACT(YEAR FROM o.o_orderdate) AS o_year, SUM(l.l_extendedprice * (1.0 - l.l_discount)) AS amount \
         FROM lineitem l \
         JOIN supplier s ON s.s_suppkey = l.l_suppkey \
         JOIN nation n ON n.n_nationkey = s.s_nationkey \
         JOIN orders o ON o.o_orderkey = l.l_orderkey \
         GROUP BY n.n_name, EXTRACT(YEAR FROM o.o_orderdate) \
         ORDER BY n.n_name ASC, o_year DESC",
        vec![],
        None,
        None,
    );
    assert_eq!(q09.rows.len(), expected_q09_like.len());
    for row in &q09.rows {
        let nat = row[0].as_str().expect("nat").to_string();
        let yr = row[1].as_i64().expect("yr");
        let amt = row[2].as_f64().expect("amt");
        let exp = expected_q09_like[&(nat.clone(), yr)];
        assert!(
            (amt - exp).abs() / exp.max(1.0) < 1e-9,
            "Q09 flat-array join group mismatch for ({nat}, {yr}): got {amt} vs {exp}"
        );
    }

    // 3. Verify `ProbeSmallText` + `ProbeExtractYear` axes (`l_shipmode`, `EXTRACT(YEAR FROM l_shipdate)`)
    let q_probe_axes = exec_sql(
        &db,
        "SELECT l.l_shipmode, EXTRACT(YEAR FROM l.l_shipdate) AS s_yr, COUNT(*) \
         FROM lineitem l \
         JOIN orders o ON o.o_orderkey = l.l_orderkey \
         GROUP BY l.l_shipmode, EXTRACT(YEAR FROM l.l_shipdate) \
         ORDER BY l.l_shipmode ASC, s_yr ASC",
        vec![],
        None,
        None,
    );
    let total_cnt: i64 = q_probe_axes
        .rows
        .iter()
        .map(|r| r[2].as_i64().expect("cnt"))
        .sum();
    assert_eq!(total_cnt, n_li as i64);
}

fn push_leb_u32(out: &mut Vec<u8>, mut val: u32) {
    loop {
        let mut b = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            b |= 0x80;
        }
        out.push(b);
        if val == 0 {
            break;
        }
    }
}

fn push_leb_i32(out: &mut Vec<u8>, mut val: i32) {
    loop {
        let b = (val & 0x7F) as u8;
        val >>= 7;
        let done = (val == 0 && (b & 0x40) == 0) || (val == -1 && (b & 0x40) != 0);
        if done {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}

fn push_wasm_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    push_leb_u32(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

fn push_wasm_str(out: &mut Vec<u8>, s: &str) {
    push_leb_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

/// Build a 2-page (128 KiB) Wasm module exercising speculative `WORLD FANOUT SNAPSHOT`:
/// - Fresh (`jdb_is_resumed() == 0`): sets `mem[8192] = 500`, `global[0] = 7`, yields `"fanout-cp"`.
/// - Resumed (`jdb_is_resumed() == 1`): reads `argv[1]` (branch digit `'0'..'7'`) via WASI `args_get`,
///   executes disjoint SQL `UPDATE fanout_slots SET val = 100 + digit WHERE slot = digit` via `jdb_sql_query`,
///   and returns `0` (`_start`-style exit 0) when `'0' <= ch <= '7'` or returns `9` on `'X'` (simulating a rejected branch!).
fn build_fanout_speculative_wasm() -> Vec<u8> {
    let mut wasm = b"\x00asm\x01\x00\x00\x00".to_vec();

    // Types:
    // 0: () -> i32 (`jdb_is_resumed`, `main`)
    // 1: (i32, i32, i32) -> i32 (`jdb_snapshot_yield`)
    // 2: (i32, i32) -> i32 (`args_get`)
    // 3: (i32, i32, i32, i32, i32) -> i32 (`jdb_sql_query`)
    let mut sec_type = Vec::new();
    push_leb_u32(&mut sec_type, 4);
    sec_type.extend_from_slice(&[0x60, 0x00, 0x01, 0x7F]);
    sec_type.extend_from_slice(&[0x60, 0x03, 0x7F, 0x7F, 0x7F, 0x01, 0x7F]);
    sec_type.extend_from_slice(&[0x60, 0x02, 0x7F, 0x7F, 0x01, 0x7F]);
    sec_type.extend_from_slice(&[0x60, 0x05, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 0x01, 0x7F]);
    push_wasm_section(&mut wasm, 1, &sec_type);

    let mut sec_imp = Vec::new();
    push_leb_u32(&mut sec_imp, 4);
    for (m, f, tidx) in [
        ("jouledb_env", "jdb_is_resumed", 0u32),
        ("jouledb_env", "jdb_snapshot_yield", 1u32),
        ("wasi_snapshot_preview1", "args_get", 2u32),
        ("jouledb_env", "jdb_sql_query", 3u32),
    ] {
        push_wasm_str(&mut sec_imp, m);
        push_wasm_str(&mut sec_imp, f);
        sec_imp.push(0x00);
        push_leb_u32(&mut sec_imp, tidx);
    }
    push_wasm_section(&mut wasm, 2, &sec_imp);
    push_wasm_section(&mut wasm, 3, &[0x01, 0x00]); // func 4 -> type 0
    push_wasm_section(&mut wasm, 5, &[0x01, 0x00, 0x02]); // 2 pages

    let mut sec_glob = Vec::new();
    push_leb_u32(&mut sec_glob, 1);
    sec_glob.extend_from_slice(&[0x7F, 0x01, 0x41]);
    push_leb_i32(&mut sec_glob, 0);
    sec_glob.push(0x0B);
    push_wasm_section(&mut wasm, 6, &sec_glob);

    let mut sec_exp = Vec::new();
    push_leb_u32(&mut sec_exp, 2);
    push_wasm_str(&mut sec_exp, "memory");
    sec_exp.extend_from_slice(&[0x02, 0x00]);
    push_wasm_str(&mut sec_exp, "main");
    sec_exp.extend_from_slice(&[0x00, 0x04]);
    push_wasm_section(&mut wasm, 7, &sec_exp);

    // Data template at 256:
    // "fanout-cp" (9 bytes at 256)
    // SQL template at 272 (49 bytes): "UPDATE fanout_slots SET val = 10X WHERE slot = X"
    //                                  offset +32 is first 'X', offset +47 is second 'X'!
    let sql_tmpl = b"UPDATE fanout_slots SET val = 100 WHERE slot = 0";
    // Indices inside `sql_tmpl`: `100` has `'0'` at index 32; `slot = 0` has `'0'` at index 47!
    assert_eq!(sql_tmpl[32], b'0');
    assert_eq!(sql_tmpl[47], b'0');

    let mut data_blob = Vec::new();
    data_blob.extend_from_slice(b"fanout-cp"); // 256..265
    while data_blob.len() < 16 {
        data_blob.push(0);
    }
    let sql_off = 256 + data_blob.len() as i32; // 272
    data_blob.extend_from_slice(sql_tmpl);
    let sql_len = sql_tmpl.len() as i32;

    // 1 local of type i32 (`ch`)
    let mut code = Vec::new();
    code.extend_from_slice(&[0x01, 0x01, 0x7F]); // 1 local i32 (#0)
    code.extend_from_slice(&[0x10, 0x00, 0x45, 0x04, 0x7F]); // if (jdb_is_resumed() == 0)
    // THEN: mem[8192] = 500; global[0] = 7; yield(256, 9, 0)
    code.push(0x41);
    push_leb_i32(&mut code, 8192);
    code.push(0x41);
    push_leb_i32(&mut code, 500);
    code.extend_from_slice(&[0x36, 0x02, 0x00]);
    code.push(0x41);
    push_leb_i32(&mut code, 7);
    code.extend_from_slice(&[0x24, 0x00]);
    for v in [256, 9, 0] {
        code.push(0x41);
        push_leb_i32(&mut code, v);
    }
    code.extend_from_slice(&[0x10, 0x01]);

    // ELSE: call args_get(argv=1024, argv_buf=1100); argv[1] ptr is i32.load(1028); first byte is i32.load8_u(ptr)
    code.push(0x05);
    code.push(0x41);
    push_leb_i32(&mut code, 1024);
    code.push(0x41);
    push_leb_i32(&mut code, 1100);
    code.extend_from_slice(&[0x10, 0x02, 0x1A]); // drop errno

    code.push(0x41);
    push_leb_i32(&mut code, 1028);
    code.extend_from_slice(&[0x28, 0x02, 0x00]); // load argv[1] pointer
    code.extend_from_slice(&[0x2D, 0x00, 0x00]); // i32.load8_u
    code.extend_from_slice(&[0x22, 0x00]); // local.tee 0 (`ch`)

    // If `ch == b'X'` (88), return 9 (non-zero -> skipped by MERGE INTO!)
    code.push(0x41);
    push_leb_i32(&mut code, 88);
    code.push(0x46); // i32.eq
    code.extend_from_slice(&[0x04, 0x7F]); // if -> i32
    code.push(0x41);
    push_leb_i32(&mut code, 9);
    code.push(0x05); // else
    // Patch sql_tmpl[32] = ch and sql_tmpl[47] = ch, run jdb_sql_query, return 0!
    code.push(0x41);
    push_leb_i32(&mut code, sql_off + 32);
    code.extend_from_slice(&[0x20, 0x00]); // local.get 0
    code.extend_from_slice(&[0x3A, 0x00, 0x00]); // i32.store8

    code.push(0x41);
    push_leb_i32(&mut code, sql_off + 47);
    code.extend_from_slice(&[0x20, 0x00]); // local.get 0
    code.extend_from_slice(&[0x3A, 0x00, 0x00]); // i32.store8

    for v in [sql_off, sql_len, 2048, 512, 2400] {
        code.push(0x41);
        push_leb_i32(&mut code, v);
    }
    code.extend_from_slice(&[0x10, 0x03, 0x1A]); // drop byte len
    code.push(0x41);
    push_leb_i32(&mut code, 0); // exit_code = 0!
    code.push(0x0B); // end inner if

    code.push(0x0B); // end outer if
    code.push(0x0B); // end func

    let mut sec_code = Vec::new();
    push_leb_u32(&mut sec_code, 1);
    push_leb_u32(&mut sec_code, code.len() as u32);
    sec_code.extend_from_slice(&code);
    push_wasm_section(&mut wasm, 10, &sec_code);

    let mut sec_data = Vec::new();
    push_leb_u32(&mut sec_data, 1);
    sec_data.push(0x00);
    sec_data.push(0x41);
    push_leb_i32(&mut sec_data, 256);
    sec_data.push(0x0B);
    push_leb_u32(&mut sec_data, data_blob.len() as u32);
    sec_data.extend_from_slice(&data_blob);
    push_wasm_section(&mut wasm, 11, &sec_data);

    wasm
}

#[tokio::test]
async fn test_v026_wasm_snapshot_parallel_fanout_commutative_merge_and_prune() {
    let tools = all_sota_tool_definitions();
    assert_eq!(tools.len(), 124);
    assert!(tools.iter().any(|t| t.name == "world.fanout_snapshot"));
    assert!(tools.iter().any(|t| t.name == "world.prune_snapshots"));

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(SimpleQueryExecutor::open(dir.path()));
    let world_rt = db.world_runtime_handle();

    exec_sql(
        &db,
        "CREATE TABLE fanout_slots (slot INT PRIMARY KEY, val INT)",
        vec![],
        None,
        None,
    );
    for s in 0..8i64 {
        exec_sql(
            &db,
            "INSERT INTO fanout_slots VALUES ($1, 0)",
            vec![serde_json::json!(s)],
            None,
            None,
        );
    }

    world_rt
        .grant_capability(
            "main",
            WorldCapabilityPolicy {
                allowed_vfs_prefixes: vec!["/mod".into(), "/work".into()],
                allowed_sql_tables: vec!["fanout_slots".into()],
                allowed_egress_hosts: vec![],
                sealed_secret_handles: vec![],
                max_energy_uj: Some(100_000),
            },
        )
        .expect("grant cap");

    let wasm = build_fanout_speculative_wasm();
    world_rt
        .write_vfs_bytes("main", "/mod/fanout_v026.wasm", &wasm, "test")
        .expect("write wasm");

    // 1. Capture base snapshot (`snap_root`) on `main`
    let r_cap = exec_sql(
        &db,
        "WORLD SNAPSHOT IN 'main' MODULE '/mod/fanout_v026.wasm' TAG 'fanout-root'",
        vec![],
        None,
        None,
    );
    let snap_root = r_cap.rows[0][0].as_str().expect("snap_root").to_string();
    assert!(snap_root.starts_with("snap-"));

    // 2. Fan out 5 branches in parallel (`"0"`, `"1"`, `"2"`, `"3"`, and `"X"` failing branch!)
    //    with automatic 4-sort `MERGE INTO 'main'`:
    //    - Branches 0..3 update disjoint PK rows `slot = 0..3 -> val = 100..103` and merge cleanly!
    //    - Branch 4 (`"X"`) exits with code `9` (`ok = false`, `merged = false`) and is cleanly aborted!
    let fanout_sql = format!(
        "WORLD FANOUT SNAPSHOT '{snap_root}' ARGS_JSON '[[\"0\"],[\"1\"],[\"2\"],[\"3\"],[\"X\"]]' MERGE INTO 'main'"
    );
    let r_fan = exec_sql(&db, &fanout_sql, vec![], None, None);
    assert_eq!(r_fan.rows.len(), 5);
    assert_eq!(r_fan.affected_rows, Some(4));
    for i in 0..4usize {
        assert_eq!(r_fan.rows[i][3], serde_json::json!(true)); // ok
        assert_eq!(r_fan.rows[i][4], serde_json::json!(0)); // exit_code
        assert_eq!(r_fan.rows[i][8], serde_json::json!(true)); // merged
    }
    assert_eq!(r_fan.rows[4][3], serde_json::json!(false)); // "X" failed
    assert_eq!(r_fan.rows[4][4], serde_json::json!(9));
    assert_eq!(r_fan.rows[4][8], serde_json::json!(false)); // not merged

    // Verify all 4 winning branches merged their SQL mutations into `main`!
    let check_main = exec_sql(
        &db,
        "SELECT slot, val FROM fanout_slots ORDER BY slot ASC",
        vec![],
        None,
        None,
    );
    assert_eq!(check_main.rows[0][1], serde_json::json!(100));
    assert_eq!(check_main.rows[1][1], serde_json::json!(101));
    assert_eq!(check_main.rows[2][1], serde_json::json!(102));
    assert_eq!(check_main.rows[3][1], serde_json::json!(103));
    assert_eq!(check_main.rows[4][1], serde_json::json!(0));

    // Verify zero ephemeral `__jdb_fanout_*` worlds leaked into `SHOW WORLDS`!
    let worlds = exec_sql(&db, "SHOW WORLDS", vec![], None, None);
    assert!(
        !worlds.rows.iter().any(|r| r[0]
            .as_str()
            .is_some_and(|n| n.starts_with("__jdb_fanout_"))),
        "ephemeral fanout branches must be cleaned up"
    );

    // 3. Test HTTP REST `/api/v1/worlds/snapshots/{id}/fanout` for remaining slots 4..7!
    let app = world_mount_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    });
    let http_fan_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/api/v1/worlds/snapshots/{snap_root}/fanout"))
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"branch_args":[["4"],["5"],["6"],["7"]],"merge_into":"main"}"#,
                ))
                .expect("req"),
        )
        .await
        .expect("http fanout");
    assert_eq!(http_fan_resp.status(), StatusCode::OK);
    let fan_body: serde_json::Value = serde_json::from_slice(
        &http_fan_resp
            .into_body()
            .collect()
            .await
            .expect("bytes")
            .to_bytes(),
    )
    .expect("json");
    assert_eq!(fan_body["ok"], serde_json::json!(true));
    assert_eq!(fan_body["fanout"]["merged_count"], serde_json::json!(4));

    let check_all8 = exec_sql(&db, "SELECT SUM(val) FROM fanout_slots", vec![], None, None);
    // 100 + 101 + 102 + 103 + 104 + 105 + 106 + 107 = 828
    assert_eq!(check_all8.rows[0][0], serde_json::json!(828));

    // 4. Capture 3 extra tagged snapshots & verify MCP `world.fanout_snapshot` + `world.prune_snapshots` + REST prune!
    for tag in ["extra-1", "extra-2", "extra-3"] {
        let _ = exec_sql(
            &db,
            &format!("WORLD SNAPSHOT IN 'main' MODULE '/mod/fanout_v026.wasm' TAG '{tag}'"),
            vec![],
            None,
            None,
        );
    }
    let before_snaps = exec_sql(
        &db,
        "SELECT COUNT(*) FROM sys_world_snapshots",
        vec![],
        None,
        None,
    );
    assert!(before_snaps.rows[0][0].as_i64().unwrap_or(0) >= 4);

    let mcp = DatabaseToolHandler::new(db.clone());
    let mcp_prune = mcp.call_tool(ToolCallRequest {
        id: "p1".into(),
        tool: "world.prune_snapshots".into(),
        arguments: HashMap::from([("keep_latest".into(), serde_json::json!(2))]),
    });
    assert!(mcp_prune.error.is_none(), "{:?}", mcp_prune.error);

    let after_snaps = exec_sql(
        &db,
        "SELECT COUNT(*) FROM sys_world_snapshots",
        vec![],
        None,
        None,
    );
    assert_eq!(after_snaps.rows[0][0], serde_json::json!(2));

    let http_prune_resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/worlds/snapshots/prune")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"keep_latest":1}"#))
                .expect("req"),
        )
        .await
        .expect("http prune");
    assert_eq!(http_prune_resp.status(), StatusCode::OK);
    let after_http_prune = exec_sql(
        &db,
        "SELECT COUNT(*) FROM sys_world_snapshots",
        vec![],
        None,
        None,
    );
    assert_eq!(after_http_prune.rows[0][0], serde_json::json!(1));
}
