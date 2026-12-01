//! End-to-end verification suite for JouleDB v0.25.0:
//! 1. Non-Blocking Async Group-Coalesced `GroupSync::wait_durable_async` (`0` `block_in_place` on
//!    `pgwire` `COMMIT`) + Shorter `MvccStore::commit_lock` under 16-client TCP concurrency + cold WAL reopen.
//! 2. Direct `.jcol` SQL `VIEW` Pushdown (`TPC-H Q15` `revenue0` double-reference join + `MAX` subquery
//!    with watermark-keyed `view_col_cache`) + L3-Resident `PackedU32Unique1` & `PackedU32Unique2` Flat Hash Probes.
//! 3. `O(changed_4k_chunks)` `WORLD DIFF SNAPSHOT`, Cryptographic `BLAKE3` + Dual-Branch Deterministic
//!    `WORLD VERIFY SNAPSHOT ... REPLAY`, REST `/api/v1/worlds/snapshots/{diff,verify}`, and `79` SOTA MCP Tools.

use arrow::array::{Float64Array, Int64Array};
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
async fn test_v025_async_wal_group_commit_pgwire_16_clients_conservation() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("oltp_v025_db");
    let expected_sum_after_shutdown: i64;
    let expected_hist_rows: i64;

    {
        let db = Arc::new(SimpleQueryExecutor::open(&db_path));
        exec_sql(
            &db,
            "CREATE TABLE accounts (id BIGINT, branch_id BIGINT, balance BIGINT)",
            vec![],
            None,
            None,
        );
        exec_sql(
            &db,
            "CREATE TABLE history (tx_seq BIGINT, acct_id BIGINT, delta BIGINT)",
            vec![],
            None,
            None,
        );
        for id in 1..=320i64 {
            let bid = ((id - 1) / 32) + 1;
            exec_sql(
                &db,
                "INSERT INTO accounts (id, branch_id, balance) VALUES ($1, $2, 1000)",
                vec![serde_json::json!(id), serde_json::json!(bid)],
                None,
                None,
            );
        }
        // Prime 64-shard `eq_row_shards` and `eq_agg_shards`
        let _ = exec_sql(
            &db,
            "SELECT balance FROM accounts WHERE id = $1",
            vec![serde_json::json!(1)],
            None,
            None,
        );
        for bid in 1..=10i64 {
            let a = exec_sql(
                &db,
                "SELECT COUNT(*), SUM(balance) FROM accounts WHERE branch_id = $1",
                vec![serde_json::json!(bid)],
                None,
                None,
            );
            assert_eq!(a.rows[0][0], serde_json::json!(32));
            assert_eq!(a.rows[0][1], serde_json::json!(32_000));
        }

        let std_listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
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

        // Spawn 16 concurrent OS threads over real TCP `pgwire` sockets:
        // - 8 Simple-Query clients (`Q` `BEGIN` -> `UPDATE` -> `INSERT` -> `COMMIT`)
        // - 8 Extended-Pipeline clients (`Parse`/`Bind`/`Execute`/`Sync` `COMMIT`)
        let committed_delta = Arc::new(AtomicI64::new(0));
        let committed_txns = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();

        for tid in 0..16usize {
            let cd = committed_delta.clone();
            let ct = committed_txns.clone();
            handles.push(std::thread::spawn(move || {
                let mut cli = connect_pgwire_tcp(port);
                if tid % 2 == 1 {
                    // Prepare named statement for Extended Query pipeline
                    let mut p_upd = Vec::new();
                    p_upd.extend_from_slice(
                        b"s_u\0UPDATE accounts SET balance = balance + $1 WHERE id = $2\0",
                    );
                    p_upd.extend_from_slice(&0i16.to_be_bytes());
                    send_pg_msg(&mut cli, b'P', &p_upd);

                    let mut p_ins = Vec::new();
                    p_ins.extend_from_slice(
                        b"s_i\0INSERT INTO history (tx_seq, acct_id, delta) VALUES ($1, $2, $3)\0",
                    );
                    p_ins.extend_from_slice(&0i16.to_be_bytes());
                    send_pg_msg(&mut cli, b'P', &p_ins);

                    let mut p_com = Vec::new();
                    p_com.extend_from_slice(b"s_c\0COMMIT\0");
                    p_com.extend_from_slice(&0i16.to_be_bytes());
                    send_pg_msg(&mut cli, b'P', &p_com);
                    send_pg_msg(&mut cli, b'S', &[]);
                    let _ = read_until_ready_for_query(&mut cli);
                }

                for step in 0..20usize {
                    let acct_id = ((tid * 20 + step) % 320 + 1) as i64;
                    let delta = ((tid as i64) + 1) * 3;
                    let seq = (tid * 1000 + step) as i64;

                    if tid % 2 == 0 {
                        // Simple Query 4-RTT path exercising `execute_and_write` -> `run_statement_async` -> `wait_durable_async`
                        send_pg_msg(&mut cli, b'Q', b"BEGIN\0");
                        let _ = read_until_ready_for_query(&mut cli);

                        let upd_sql = format!(
                            "UPDATE accounts SET balance = balance + {delta} WHERE id = {acct_id}\0"
                        );
                        send_pg_msg(&mut cli, b'Q', upd_sql.as_bytes());
                        let f_u = read_until_ready_for_query(&mut cli);

                        let ins_sql = format!(
                            "INSERT INTO history (tx_seq, acct_id, delta) VALUES ({seq}, {acct_id}, {delta})\0"
                        );
                        send_pg_msg(&mut cli, b'Q', ins_sql.as_bytes());
                        let f_i = read_until_ready_for_query(&mut cli);

                        let mut had_err = f_u.iter().any(|(t, _)| *t == b'E')
                            || f_i.iter().any(|(t, _)| *t == b'E');
                        if !had_err {
                            send_pg_msg(&mut cli, b'Q', b"COMMIT\0");
                            let f_c = read_until_ready_for_query(&mut cli);
                            had_err = f_c.iter().any(|(t, _)| *t == b'E');
                        }
                        if !had_err {
                            cd.fetch_add(delta, Ordering::Relaxed);
                            ct.fetch_add(1, Ordering::Relaxed);
                        } else {
                            send_pg_msg(&mut cli, b'Q', b"ROLLBACK\0");
                            let _ = read_until_ready_for_query(&mut cli);
                        }
                    } else {
                        // Extended Query path exercising `'E'` `Execute` -> `run_statement_async` -> `wait_durable_async`
                        send_pg_msg(&mut cli, b'Q', b"BEGIN\0");
                        let _ = read_until_ready_for_query(&mut cli);

                        let d_str = delta.to_string();
                        let a_str = acct_id.to_string();
                        let s_str = seq.to_string();

                        let mut b1 = Vec::new();
                        b1.extend_from_slice(b"\0s_u\0");
                        b1.extend_from_slice(&0i16.to_be_bytes());
                        b1.extend_from_slice(&2i16.to_be_bytes());
                        b1.extend_from_slice(&(d_str.len() as i32).to_be_bytes());
                        b1.extend_from_slice(d_str.as_bytes());
                        b1.extend_from_slice(&(a_str.len() as i32).to_be_bytes());
                        b1.extend_from_slice(a_str.as_bytes());
                        b1.extend_from_slice(&0i16.to_be_bytes());
                        send_pg_msg(&mut cli, b'B', &b1);
                        send_pg_msg(&mut cli, b'E', &[0, 0, 0, 0, 0]);

                        let mut b2 = Vec::new();
                        b2.extend_from_slice(b"\0s_i\0");
                        b2.extend_from_slice(&0i16.to_be_bytes());
                        b2.extend_from_slice(&3i16.to_be_bytes());
                        for p in [&s_str, &a_str, &d_str] {
                            b2.extend_from_slice(&(p.len() as i32).to_be_bytes());
                            b2.extend_from_slice(p.as_bytes());
                        }
                        b2.extend_from_slice(&0i16.to_be_bytes());
                        send_pg_msg(&mut cli, b'B', &b2);
                        send_pg_msg(&mut cli, b'E', &[0, 0, 0, 0, 0]);

                        let mut b3 = Vec::new();
                        b3.extend_from_slice(b"\0s_c\0");
                        b3.extend_from_slice(&0i16.to_be_bytes());
                        b3.extend_from_slice(&0i16.to_be_bytes());
                        b3.extend_from_slice(&0i16.to_be_bytes());
                        send_pg_msg(&mut cli, b'B', &b3);
                        send_pg_msg(&mut cli, b'E', &[0, 0, 0, 0, 0]);
                        send_pg_msg(&mut cli, b'S', &[]);

                        let frames = read_until_ready_for_query(&mut cli);
                        let had_err = frames.iter().any(|(t, _)| *t == b'E');
                        if !had_err {
                            cd.fetch_add(delta, Ordering::Relaxed);
                            ct.fetch_add(1, Ordering::Relaxed);
                        } else {
                            send_pg_msg(&mut cli, b'Q', b"ROLLBACK;\0");
                            let _ = read_until_ready_for_query(&mut cli);
                        }
                    }
                }
                send_pg_msg(&mut cli, b'X', &[]);
            }));
        }

        for h in handles {
            h.join().expect("pgwire worker thread panicked");
        }

        srv.shutdown();
        let _ = srv_handle.await;

        let total_txns = committed_txns.load(Ordering::Relaxed);
        assert!(
            total_txns >= 100,
            "expected substantial committed concurrency, got {total_txns}"
        );
        expected_sum_after_shutdown = 320 * 1000 + committed_delta.load(Ordering::Relaxed);
        expected_hist_rows = total_txns as i64;

        let live_tot = exec_sql(
            &db,
            "SELECT COUNT(*), SUM(balance) FROM accounts",
            vec![],
            None,
            None,
        );
        assert_eq!(live_tot.rows[0][0], serde_json::json!(320));
        assert_eq!(
            live_tot.rows[0][1],
            serde_json::json!(expected_sum_after_shutdown)
        );

        let mut shard_sum = 0i64;
        for bid in 1..=10i64 {
            let r = exec_sql(
                &db,
                "SELECT COUNT(*), SUM(balance) FROM accounts WHERE branch_id = $1",
                vec![serde_json::json!(bid)],
                None,
                None,
            );
            assert_eq!(r.rows[0][0], serde_json::json!(32));
            shard_sum += r.rows[0][1].as_i64().expect("int sum");
        }
        assert_eq!(
            shard_sum, expected_sum_after_shutdown,
            "post-lock PendingEqShardBatch must conserve 100% of committed deltas"
        );
    }

    // Reopen from cold disk WAL to prove `GroupSync::wait_durable_async` persisted every committed transaction!
    let reopened = SimpleQueryExecutor::open(&db_path);
    let rec_tot = exec_sql(
        &reopened,
        "SELECT COUNT(*), SUM(balance) FROM accounts",
        vec![],
        None,
        None,
    );
    assert_eq!(rec_tot.rows[0][0], serde_json::json!(320));
    assert_eq!(
        rec_tot.rows[0][1],
        serde_json::json!(expected_sum_after_shutdown)
    );
    let rec_hist = exec_sql(
        &reopened,
        "SELECT COUNT(*) FROM history",
        vec![],
        None,
        None,
    );
    assert_eq!(rec_hist.rows[0][0], serde_json::json!(expected_hist_rows));
}

#[test]
fn test_v025_jcol_sql_view_pushdown_and_packed_u32_hash_probes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = SimpleQueryExecutor::open(dir.path());

    // 1. Create `.jcol` segmented `lineitem_v025` (`300,000` rows > `262,144` `.jcol` threshold)
    exec_sql(
        &db,
        "CREATE TABLE lineitem_v025 (l_orderkey BIGINT, l_partkey BIGINT, l_suppkey BIGINT, l_extendedprice DOUBLE PRECISION, l_discount DOUBLE PRECISION, l_shipdate BIGINT)",
        vec![],
        None,
        None,
    );
    let n_li = 300_000usize;
    let mut l_ok = Vec::with_capacity(n_li);
    let mut l_pk = Vec::with_capacity(n_li);
    let mut l_sk = Vec::with_capacity(n_li);
    let mut l_ep = Vec::with_capacity(n_li);
    let mut l_dc = Vec::with_capacity(n_li);
    let mut l_sd = Vec::with_capacity(n_li);

    let mut expected_rev_q1: HashMap<i64, f64> = HashMap::new();
    let mut expected_rev_q2: HashMap<i64, f64> = HashMap::new();

    for i in 0..n_li {
        // Sparse u32 orderkeys (`k * 1000 + 7` spanning `7..4,000,007`) so `span >> 12 * n` -> triggers `PackedU32Unique1`!
        let okey = ((i % 4_000) as i64) * 1_000 + 7;
        let pkey = ((i % 500) + 1) as i64;
        let skey = ((i % 100) + 1) as i64;
        let price = 100.0 + ((i % 97) as f64) * 1.5;
        let disc = ((i % 5) as f64) * 0.02;
        let sdate = if i % 3 == 0 {
            19960215i64
        } else if i % 3 == 1 {
            19960515i64
        } else {
            19951110i64
        };
        if (19960101..19960401).contains(&sdate) {
            *expected_rev_q1.entry(skey).or_insert(0.0) += price * (1.0 - disc);
        }
        if (19960401..19960701).contains(&sdate) {
            *expected_rev_q2.entry(skey).or_insert(0.0) += price * (1.0 - disc);
        }
        l_ok.push(okey);
        l_pk.push(pkey);
        l_sk.push(skey);
        l_ep.push(price);
        l_dc.push(disc);
        l_sd.push(sdate);
    }

    let li_schema = Arc::new(Schema::new(vec![
        Field::new("l_orderkey", DataType::Int64, false),
        Field::new("l_partkey", DataType::Int64, false),
        Field::new("l_suppkey", DataType::Int64, false),
        Field::new("l_extendedprice", DataType::Float64, false),
        Field::new("l_discount", DataType::Float64, false),
        Field::new("l_shipdate", DataType::Int64, false),
    ]));
    let li_batch = RecordBatch::try_new(
        li_schema,
        vec![
            Arc::new(Int64Array::from(l_ok)),
            Arc::new(Int64Array::from(l_pk)),
            Arc::new(Int64Array::from(l_sk)),
            Arc::new(Float64Array::from(l_ep)),
            Arc::new(Float64Array::from(l_dc)),
            Arc::new(Int64Array::from(l_sd)),
        ],
    )
    .expect("li batch");
    let li_cols = vec![
        "l_orderkey".into(),
        "l_partkey".into(),
        "l_suppkey".into(),
        "l_extendedprice".into(),
        "l_discount".into(),
        "l_shipdate".into(),
    ];
    let _ = db
        .bulk_insert_arrow("lineitem_v025", &li_cols, &[li_batch])
        .expect("columnar arrow")
        .expect("import lineitem_v025");
    assert!(
        db.amorphic().disk_column_table("lineitem_v025").is_some(),
        "expected lineitem_v025 to spill to .jcol DiskColumnTable"
    );

    // 2. Create `supplier_v025` (`100` suppliers), sparse-key `orders_v025` (`4,000` rows -> `PackedU32Unique1`),
    //    and composite 2-key `partsupp_v025` (`5,000` unique `(ps_partkey, ps_suppkey)` -> `PackedU32Unique2`)!
    exec_sql(
        &db,
        "CREATE TABLE supplier_v025 (s_suppkey BIGINT, s_nationkey BIGINT)",
        vec![],
        None,
        None,
    );
    for sk in 1..=100i64 {
        exec_sql(
            &db,
            "INSERT INTO supplier_v025 VALUES ($1, $2)",
            vec![serde_json::json!(sk), serde_json::json!(sk % 25)],
            None,
            None,
        );
    }

    exec_sql(
        &db,
        "CREATE TABLE orders_v025 (o_orderkey BIGINT, o_cust_tier BIGINT)",
        vec![],
        None,
        None,
    );
    let mut o_keys = Vec::with_capacity(4_000);
    let mut o_tiers = Vec::with_capacity(4_000);
    for k in 0..4_000i64 {
        o_keys.push(k * 1_000 + 7); // span = 3,999,000 > 12 * 4,000 = 48,000 -> `PackedU32Unique1`!
        o_tiers.push(k % 4);
    }
    let ord_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("o_orderkey", DataType::Int64, false),
            Field::new("o_cust_tier", DataType::Int64, false),
        ])),
        vec![
            Arc::new(Int64Array::from(o_keys)),
            Arc::new(Int64Array::from(o_tiers)),
        ],
    )
    .expect("ord batch");
    let ord_cols = vec!["o_orderkey".into(), "o_cust_tier".into()];
    let _ = db
        .bulk_insert_arrow("orders_v025", &ord_cols, &[ord_batch])
        .expect("columnar arrow")
        .expect("import orders_v025");

    exec_sql(
        &db,
        "CREATE TABLE partsupp_v025 (ps_partkey BIGINT, ps_suppkey BIGINT, ps_supplycost DOUBLE PRECISION)",
        vec![],
        None,
        None,
    );
    let mut ps_pk = Vec::with_capacity(5_000);
    let mut ps_sk = Vec::with_capacity(5_000);
    let mut ps_sc = Vec::with_capacity(5_000);
    for idx in 0..5_000usize {
        // Unique `(pk, sk)` pairs matching `(i % 500 + 1, i % 100 + 1)` (LCM(500, 100) = 500, plus extra unique pairs)
        let pk = ((idx % 500) + 1) as i64;
        let sk = (((idx / 500) * 10 + (idx % 100)) % 100 + 1) as i64;
        ps_pk.push(pk);
        ps_sk.push(sk);
        ps_sc.push(12.5 + (pk as f64) * 0.1);
    }
    // Deduplicate `(pk, sk)` so `PackedU32Unique2` is guaranteed to trigger!
    let mut seen_ps = std::collections::HashSet::new();
    let mut u_pk = Vec::new();
    let mut u_sk = Vec::new();
    let mut u_sc = Vec::new();
    for idx in 0..ps_pk.len() {
        if seen_ps.insert((ps_pk[idx], ps_sk[idx])) {
            u_pk.push(ps_pk[idx]);
            u_sk.push(ps_sk[idx]);
            u_sc.push(ps_sc[idx]);
        }
    }
    let ps_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ps_partkey", DataType::Int64, false),
            Field::new("ps_suppkey", DataType::Int64, false),
            Field::new("ps_supplycost", DataType::Float64, false),
        ])),
        vec![
            Arc::new(Int64Array::from(u_pk)),
            Arc::new(Int64Array::from(u_sk)),
            Arc::new(Float64Array::from(u_sc)),
        ],
    )
    .expect("ps batch");
    let ps_cols = vec![
        "ps_partkey".into(),
        "ps_suppkey".into(),
        "ps_supplycost".into(),
    ];
    let _ = db
        .bulk_insert_arrow("partsupp_v025", &ps_cols, &[ps_batch])
        .expect("columnar arrow")
        .expect("import partsupp_v025");

    // 3. Test TPC-H `Q15` `.jcol` SQL `VIEW` pushdown + `view_col_cache` hit!
    exec_sql(
        &db,
        "CREATE VIEW revenue0 (supplier_no, total_revenue) AS \
         SELECT l_suppkey, SUM(l_extendedprice * (1.0 - l_discount)) \
         FROM lineitem_v025 \
         WHERE l_shipdate >= 19960101 AND l_shipdate < 19960401 \
         GROUP BY l_suppkey",
        vec![],
        None,
        None,
    );

    let q15 = exec_sql(
        &db,
        "SELECT s_suppkey, s_nationkey, total_revenue \
         FROM supplier_v025 \
         JOIN revenue0 ON s_suppkey = supplier_no \
         WHERE total_revenue = (SELECT MAX(total_revenue) FROM revenue0) \
         ORDER BY s_suppkey",
        vec![],
        None,
        None,
    );
    assert!(!q15.rows.is_empty(), "expected top supplier row in Q15");
    let max_q1 = expected_rev_q1
        .values()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let got_q1_rev = q15.rows[0][2].as_f64().expect("total_revenue f64");
    assert!(
        (got_q1_rev - max_q1).abs() < 1e-4,
        "Q15 revenue mismatch: got {got_q1_rev}, expected {max_q1}"
    );
    let (vsql, _) = db.amorphic().get_view("revenue0").expect("view exists");
    assert!(
        db.amorphic()
            .get_cached_view_columns("revenue0", &vsql)
            .is_some(),
        "expected Q15 to populate watermark-keyed columnar view_col_cache"
    );

    // Replace view definition (`CREATE OR REPLACE VIEW`) and verify instant invalidation + fresh accuracy!
    exec_sql(
        &db,
        "CREATE OR REPLACE VIEW revenue0 (supplier_no, total_revenue) AS \
         SELECT l_suppkey, SUM(l_extendedprice * (1.0 - l_discount)) \
         FROM lineitem_v025 \
         WHERE l_shipdate >= 19960401 AND l_shipdate < 19960701 \
         GROUP BY l_suppkey",
        vec![],
        None,
        None,
    );
    let q15_q2 = exec_sql(
        &db,
        "SELECT s_suppkey, total_revenue \
         FROM supplier_v025 \
         JOIN revenue0 ON s_suppkey = supplier_no \
         WHERE total_revenue = (SELECT MAX(total_revenue) FROM revenue0) \
         ORDER BY s_suppkey",
        vec![],
        None,
        None,
    );
    let max_q2 = expected_rev_q2
        .values()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let got_q2_rev = q15_q2.rows[0][1].as_f64().expect("q2 total_revenue");
    assert!(
        (got_q2_rev - max_q2).abs() < 1e-4,
        "Q15 after CREATE OR REPLACE VIEW mismatch: got {got_q2_rev}, expected {max_q2}"
    );

    // 4. Test `PackedU32Unique1` (`orders_v025`) + `PackedU32Unique2` (`partsupp_v025`) multi-way join!
    let join_res = exec_sql(
        &db,
        "SELECT o.o_cust_tier, COUNT(*), SUM(l.l_extendedprice - ps.ps_supplycost) \
         FROM lineitem_v025 l \
         JOIN orders_v025 o ON l.l_orderkey = o.o_orderkey \
         JOIN partsupp_v025 ps ON l.l_partkey = ps.ps_partkey AND l.l_suppkey = ps.ps_suppkey \
         WHERE o.o_cust_tier IN (1, 3) \
         GROUP BY o.o_cust_tier \
         ORDER BY o.o_cust_tier",
        vec![],
        None,
        None,
    );
    assert_eq!(join_res.rows.len(), 2);
    let tier1_cnt = join_res.rows[0][1].as_i64().expect("tier1 cnt");
    let tier3_cnt = join_res.rows[1][1].as_i64().expect("tier3 cnt");
    assert_eq!(
        tier1_cnt + tier3_cnt,
        (n_li / 2) as i64,
        "every lineitem row with o_cust_tier in (1, 3) must match PackedU32Unique1 + PackedU32Unique2"
    );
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

fn push_wasm_section(wasm: &mut Vec<u8>, id: u8, payload: &[u8]) {
    wasm.push(id);
    push_leb_u32(wasm, payload.len() as u32);
    wasm.extend_from_slice(payload);
}

fn push_wasm_str(out: &mut Vec<u8>, s: &str) {
    push_leb_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

/// 2-page (`128 KiB` = `32` `4 KiB` chunks) Wasm module:
/// - Fresh start (`jdb_is_resumed() == 0`): writes `777` to `mem[8192]` (chunk `2`), sets `global[0] = 42`,
///   and yields snapshot `cp1` (`resume_code = 77`).
/// - Resumed (`jdb_is_resumed() == 1`): updates `mem[8192] = 999` (mutating chunk `2`), writes `123456` to
///   `mem[40960]` (newly dirtying chunk `10`), updates `global[0] = 108`, writes deterministic VFS output via
///   `jdb_sql_query`, and returns `999 + 108 + 77 == 1184`!
fn build_two_stage_diff_verify_wasm() -> Vec<u8> {
    let mut wasm = Vec::from(&b"\0asm\x01\x00\x00\x00"[..]);

    let mut sec_type = Vec::new();
    push_leb_u32(&mut sec_type, 3);
    sec_type.extend_from_slice(&[0x60, 0x00, 0x01, 0x7F]); // 0: () -> i32
    sec_type.extend_from_slice(&[0x60, 0x03, 0x7F, 0x7F, 0x7F, 0x01, 0x7F]); // 1: yield
    sec_type.extend_from_slice(&[0x60, 0x04, 0x7F, 0x7F, 0x7F, 0x7F, 0x01, 0x7F]); // 2: fd_write
    push_wasm_section(&mut wasm, 1, &sec_type);

    let mut sec_imp = Vec::new();
    push_leb_u32(&mut sec_imp, 4);
    for (m, f, tidx) in [
        ("jouledb_env", "jdb_is_resumed", 0u32),
        ("jouledb_env", "jdb_resume_code", 0u32),
        ("jouledb_env", "jdb_snapshot_yield", 1u32),
        ("wasi_snapshot_preview1", "fd_write", 2u32),
    ] {
        push_wasm_str(&mut sec_imp, m);
        push_wasm_str(&mut sec_imp, f);
        sec_imp.push(0x00);
        push_leb_u32(&mut sec_imp, tidx);
    }
    push_wasm_section(&mut wasm, 2, &sec_imp);
    push_wasm_section(&mut wasm, 3, &[0x01, 0x00]); // func 4 -> type 0
    push_wasm_section(&mut wasm, 5, &[0x01, 0x00, 0x02]); // 2 pages = 128 KiB

    let mut sec_glob = Vec::new();
    push_leb_u32(&mut sec_glob, 1);
    sec_glob.extend_from_slice(&[0x7F, 0x01, 0x41]);
    push_leb_i32(&mut sec_glob, 10);
    sec_glob.push(0x0B);
    push_wasm_section(&mut wasm, 6, &sec_glob);

    let mut sec_exp = Vec::new();
    push_leb_u32(&mut sec_exp, 2);
    push_wasm_str(&mut sec_exp, "memory");
    sec_exp.extend_from_slice(&[0x02, 0x00]);
    push_wasm_str(&mut sec_exp, "main");
    sec_exp.extend_from_slice(&[0x00, 0x04]);
    push_wasm_section(&mut wasm, 7, &sec_exp);

    let base_off = 256i32;
    let mut mem_blob = Vec::new();
    let tag_p = base_off;
    mem_blob.extend_from_slice(b"cp1");
    let tag_l = 3i32;
    let msg_p = base_off + mem_blob.len() as i32;
    mem_blob.extend_from_slice(b"VERIFY_DETERMINISTIC_OK\n");
    let msg_l = 24i32;

    let mut code = Vec::new();
    code.push(0x00); // 0 locals
    code.extend_from_slice(&[0x10, 0x00, 0x45, 0x04, 0x7F]); // if (jdb_is_resumed() == 0)

    // THEN: write 777 at mem[8192] (chunk 2), global[0] = 42, yield("cp1", 77)
    code.push(0x41);
    push_leb_i32(&mut code, 8192);
    code.push(0x41);
    push_leb_i32(&mut code, 777);
    code.extend_from_slice(&[0x36, 0x02, 0x00]);

    code.push(0x41);
    push_leb_i32(&mut code, 42);
    code.extend_from_slice(&[0x24, 0x00]);

    for v in [tag_p, tag_l, 77] {
        code.push(0x41);
        push_leb_i32(&mut code, v);
    }
    code.extend_from_slice(&[0x10, 0x02]);

    // ELSE: modify mem[8192] = 999 (chunk 2), add mem[40960] = 123456 (chunk 10), global[0] = 108, write stdout, return 999+108+77 = 1184
    code.push(0x05);
    code.push(0x41);
    push_leb_i32(&mut code, 8192);
    code.push(0x41);
    push_leb_i32(&mut code, 999);
    code.extend_from_slice(&[0x36, 0x02, 0x00]);

    code.push(0x41);
    push_leb_i32(&mut code, 40960);
    code.push(0x41);
    push_leb_i32(&mut code, 123456);
    code.extend_from_slice(&[0x36, 0x02, 0x00]);

    code.push(0x41);
    push_leb_i32(&mut code, 108);
    code.extend_from_slice(&[0x24, 0x00]);

    // fd_write(1, iov=1900, 1, nwritten=1916)
    code.push(0x41);
    push_leb_i32(&mut code, 1900);
    code.push(0x41);
    push_leb_i32(&mut code, msg_p);
    code.extend_from_slice(&[0x36, 0x02, 0x00]);
    code.push(0x41);
    push_leb_i32(&mut code, 1904);
    code.push(0x41);
    push_leb_i32(&mut code, msg_l);
    code.extend_from_slice(&[0x36, 0x02, 0x00]);
    for v in [1, 1900, 1, 1916] {
        code.push(0x41);
        push_leb_i32(&mut code, v);
    }
    code.extend_from_slice(&[0x10, 0x03, 0x1A]);

    code.push(0x41);
    push_leb_i32(&mut code, 8192);
    code.extend_from_slice(&[0x28, 0x02, 0x00]); // 999
    code.extend_from_slice(&[0x23, 0x00]); // 108
    code.push(0x6A);
    code.extend_from_slice(&[0x10, 0x01]); // 77
    code.push(0x6A); // 1184

    code.push(0x0B); // end if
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
    push_leb_i32(&mut sec_data, base_off);
    sec_data.push(0x0B);
    push_leb_u32(&mut sec_data, mem_blob.len() as u32);
    sec_data.extend_from_slice(&mem_blob);
    push_wasm_section(&mut wasm, 11, &sec_data);

    wasm
}

#[tokio::test]
async fn test_v025_wasm_snapshot_diff_and_cryptographic_replay_attestation() {
    let tools = all_sota_tool_definitions();
    assert_eq!(tools.len(), 108);
    assert!(tools.iter().any(|t| t.name == "world.diff_snapshots"));
    assert!(tools.iter().any(|t| t.name == "world.verify_snapshot"));

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(SimpleQueryExecutor::open(dir.path()));
    let world_rt = db.world_runtime_handle();

    exec_sql(&db, "FORK WORLD 'w_snap' FROM 'main'", vec![], None, None);
    world_rt
        .grant_capability(
            "w_snap",
            WorldCapabilityPolicy {
                allowed_vfs_prefixes: vec!["/mod".into(), "/work".into()],
                allowed_sql_tables: vec![],
                allowed_egress_hosts: vec![],
                sealed_secret_handles: vec![],
                max_energy_uj: Some(50_000),
            },
        )
        .expect("grant cap");

    let wasm = build_two_stage_diff_verify_wasm();
    world_rt
        .write_vfs_bytes("w_snap", "/mod/agent_v025.wasm", &wasm, "test")
        .expect("write wasm");

    // 1. Capture checkpoint 1 (`snap_a`)
    let r1 = exec_sql(
        &db,
        "WORLD SNAPSHOT IN 'w_snap' MODULE '/mod/agent_v025.wasm' TAG 'cp1'",
        vec![],
        None,
        None,
    );
    let snap_a = r1.rows[0][0].as_str().expect("snap_a").to_string();
    assert!(snap_a.starts_with("snap-"));

    // 2. Resume `snap_a` and capture post-resume checkpoint 2 (`snap_b`)!
    let r2 = exec_sql(
        &db,
        &format!("WORLD RESUME SNAPSHOT '{snap_a}' IN 'w_snap' TAG 'cp2'"),
        vec![],
        None,
        None,
    );
    assert_eq!(r2.rows[0][2], serde_json::json!(1184));
    let snap_b = r2.rows[0][6].as_str().expect("snap_b").to_string();
    assert!(snap_b.starts_with("snap-"));
    assert_ne!(snap_a, snap_b);

    // 3. Verify `WORLD DIFF SNAPSHOT` via SQL, direct API, MCP, and HTTP REST!
    let diff_rep = world_rt
        .diff_wasm_snapshots(&snap_a, &snap_b)
        .expect("diff snapshots");
    assert!(diff_rep.same_module);
    assert_eq!(diff_rep.added_chunks, vec![10]);
    assert!(diff_rep.modified_chunks.contains(&2));
    assert!(diff_rep.changed_bytes >= 3 && diff_rep.changed_bytes < 128);
    assert_eq!(diff_rep.globals_changed.len(), 1);
    assert_eq!(diff_rep.globals_changed[0].raw_bits_a, Some(42));
    assert_eq!(diff_rep.globals_changed[0].raw_bits_b, Some(108));

    let sql_diff = exec_sql(
        &db,
        &format!("WORLD DIFF SNAPSHOT '{snap_a}' AND '{snap_b}'"),
        vec![],
        None,
        None,
    );
    assert_eq!(sql_diff.rows[0][2], serde_json::json!(true));
    assert_eq!(sql_diff.rows[0][5], serde_json::json!([10]));
    assert_eq!(sql_diff.rows[0][9], serde_json::json!(1));

    // 4. Verify `WORLD VERIFY SNAPSHOT '<snap_a>' REPLAY` via SQL, MCP, and HTTP REST!
    let sql_verify = exec_sql(
        &db,
        &format!("WORLD VERIFY SNAPSHOT '{snap_a}' REPLAY"),
        vec![],
        None,
        None,
    );
    assert_eq!(sql_verify.rows[0][1], serde_json::json!(true)); // blake3_valid
    assert_eq!(sql_verify.rows[0][2], serde_json::json!(true)); // world_commit_present
    assert_eq!(sql_verify.rows[0][6], serde_json::json!(true)); // replay_performed
    assert_eq!(sql_verify.rows[0][7], serde_json::json!(true)); // replay_deterministic
    assert_eq!(sql_verify.rows[0][8], serde_json::json!(1184)); // replay_exit_code
    assert!(
        sql_verify.rows[0][9]
            .as_str()
            .is_some_and(|h| h.len() == 64)
    );

    // Ensure zero ephemeral `__jdb_vrfy_*` worlds leaked into `SHOW WORLDS`!
    let worlds = exec_sql(&db, "SHOW WORLDS", vec![], None, None);
    assert!(
        !worlds
            .rows
            .iter()
            .any(|r| r[0].as_str().is_some_and(|n| n.starts_with("__jdb_vrfy_"))),
        "ephemeral replay worlds must be completely cleaned up"
    );

    // 5. Verify MCP `DatabaseToolHandler` (`world.diff_snapshots` & `world.verify_snapshot`)
    let mcp = DatabaseToolHandler::new(db.clone());
    let mcp_diff = mcp.call_tool(ToolCallRequest {
        id: "d1".into(),
        tool: "world.diff_snapshots".into(),
        arguments: HashMap::from([
            ("snapshot_a".into(), serde_json::json!(snap_a.clone())),
            ("snapshot_b".into(), serde_json::json!(snap_b.clone())),
        ]),
    });
    assert!(mcp_diff.error.is_none(), "{:?}", mcp_diff.error);

    let mcp_ver = mcp.call_tool(ToolCallRequest {
        id: "v1".into(),
        tool: "world.verify_snapshot".into(),
        arguments: HashMap::from([
            ("snapshot_id".into(), serde_json::json!(snap_a.clone())),
            ("replay".into(), serde_json::json!(true)),
        ]),
    });
    assert!(mcp_ver.error.is_none(), "{:?}", mcp_ver.error);

    // 6. Verify HTTP REST `/api/v1/worlds/snapshots/diff` & `/api/v1/worlds/snapshots/{id}/verify`
    let app = world_mount_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    });
    let http_diff_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri(format!(
                    "/api/v1/worlds/snapshots/diff?a={snap_a}&b={snap_b}"
                ))
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("http diff");
    assert_eq!(http_diff_resp.status(), StatusCode::OK);
    let diff_body: serde_json::Value = serde_json::from_slice(
        &http_diff_resp
            .into_body()
            .collect()
            .await
            .expect("bytes")
            .to_bytes(),
    )
    .expect("json");
    assert_eq!(diff_body["ok"], serde_json::json!(true));
    assert_eq!(diff_body["diff"]["added_chunks"], serde_json::json!([10]));

    let http_ver_resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/api/v1/worlds/snapshots/{snap_a}/verify"))
                .header("content-type", "application/json")
                .body(Body::from(r#"{"replay":true}"#))
                .expect("req"),
        )
        .await
        .expect("http verify");
    assert_eq!(http_ver_resp.status(), StatusCode::OK);
    let ver_body: serde_json::Value = serde_json::from_slice(
        &http_ver_resp
            .into_body()
            .collect()
            .await
            .expect("bytes")
            .to_bytes(),
    )
    .expect("json");
    assert_eq!(ver_body["ok"], serde_json::json!(true));
    assert_eq!(
        ver_body["verification"]["blake3_valid"],
        serde_json::json!(true)
    );
    assert_eq!(
        ver_body["verification"]["replay_deterministic"],
        serde_json::json!(true)
    );
}
