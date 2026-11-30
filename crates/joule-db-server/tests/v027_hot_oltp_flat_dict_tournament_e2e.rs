//! End-to-end verification suite for JouleDB v0.27.0:
//! 1. PostgreSQL `HOT`-style Deferred Secondary Index Maintenance (`DeferredSecOp` with hot-row
//!    update coalescing + race-free `HoloLock::read_with_sec_settled`), Lock-Free `eq_row_shards`
//!    Primary-Key Uniqueness Check, and Pre-Lock `Transaction::rewrite_uncommitted` under 16-client
//!    `pgwire` TCP concurrency + immediate read-after-write secondary range/delete/Cold-WAL checks.
//! 2. Non-Recursive Stack-Bytecode `FlatVColF64Prog` for `.jcol` `TPC-H Q01` 8-Aggregate Dictionary
//!    `GROUP BY` + `Q06` Ungrouped Scans, Dictionary-Mask `CASE WHEN` in `JoinFlatNumProg` (`Q08` /
//!    `Q12` / `Q14`), Flat Unique-Branch Ungrouped Joins (`Q14` / `Q17` / `Q19`), and Bounded
//!    `par_chunks` in `columnar_join.rs`.
//! 3. In-Database Counterfactual Branch Tournament & Pareto Selection (`WORLD TOURNAMENT SNAPSHOT`),
//!    9th `sys_world_*` Virtual SQL Table (`sys_world_tournaments`), `SHOW WORLD TOURNAMENTS`, REST
//!    (`/api/v1/worlds/snapshots/{id}/tournament`, `/api/v1/worlds/tournaments`), and `83` SOTA MCP Tools.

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
use std::sync::atomic::{AtomicI64, Ordering};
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
async fn test_v027_hot_deferred_secondary_indexes_coalescing_and_read_your_writes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("oltp_v027_hot_db");
    let expected_branch_sum: i64;
    let expected_acct_sum: i64;
    let expected_hist_cnt: i64;

    {
        let db = Arc::new(SimpleQueryExecutor::open(&db_path));
        exec_sql(
            &db,
            "CREATE TABLE branches (id BIGINT PRIMARY KEY, balance BIGINT)",
            vec![],
            None,
            None,
        );
        exec_sql(
            &db,
            "CREATE TABLE accounts (id BIGINT PRIMARY KEY, branch_id BIGINT, balance BIGINT)",
            vec![],
            None,
            None,
        );
        exec_sql(
            &db,
            "CREATE TABLE history (seq BIGINT, acct_id BIGINT, branch_id BIGINT, delta BIGINT)",
            vec![],
            None,
            None,
        );

        for b in 1..=16i64 {
            exec_sql(
                &db,
                "INSERT INTO branches VALUES ($1, 1000)",
                vec![serde_json::json!(b)],
                None,
                None,
            );
        }
        for a in 1..=64i64 {
            let b = ((a - 1) % 16) + 1;
            exec_sql(
                &db,
                "INSERT INTO accounts VALUES ($1, $2, 1000)",
                vec![serde_json::json!(a), serde_json::json!(b)],
                None,
                None,
            );
        }

        // Prime lock-free 64-shard `eq_row_shards` for both PK tables and verify duplicate PK rejection!
        let _ = exec_sql(
            &db,
            "SELECT balance FROM accounts WHERE id = 1",
            vec![],
            None,
            None,
        );
        let dup_res = db.execute(&QueryRequest {
            sql: "INSERT INTO accounts VALUES (1, 1, 999)".to_string(),
            ..Default::default()
        });
        assert!(
            dup_res.is_err(),
            "duplicate PRIMARY KEY must fail via lock-free eq_row_shards"
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let port = listener.local_addr().expect("addr").port();
        drop(listener);

        let cfg = PgWireConfig {
            bind_addr: format!("127.0.0.1:{port}"),
            ..Default::default()
        };
        let srv = PgWireServer::new(cfg, db.clone());
        let srv_handle = tokio::spawn(async move {
            let _ = srv.run().await;
        });

        // 16 concurrent clients hammering hot `branches` (each branch updated 12× -> heavy per-RecordId
        // `DeferredSecOp::Update` coalescing!) and `accounts` + `history` inserts via pgwire TCP.
        let total_delta = Arc::new(AtomicI64::new(0));
        let mut workers = Vec::new();
        for wid in 0..16i64 {
            let td = total_delta.clone();
            workers.push(std::thread::spawn(move || {
                let mut stream = connect_pgwire_tcp(port);
                let branch_id = wid + 1;
                for it in 0..12i64 {
                    let acct_id = wid * 4 + (it % 4) + 1;
                    let delta = (it + 1) * 5;
                    let seq = wid * 1_000 + it;
                    for stmt in [
                        "BEGIN\0".to_string(),
                        format!(
                            "UPDATE accounts SET balance = balance + {delta} WHERE id = {acct_id}\0"
                        ),
                        format!(
                            "UPDATE branches SET balance = balance + {delta} WHERE id = {branch_id}\0"
                        ),
                        format!(
                            "INSERT INTO history VALUES ({seq}, {acct_id}, {branch_id}, {delta})\0"
                        ),
                        "COMMIT\0".to_string(),
                    ] {
                        send_pg_msg(&mut stream, b'Q', stmt.as_bytes());
                        let frames = read_until_ready_for_query(&mut stream);
                        assert!(
                            !frames.iter().any(|(t, _)| *t == b'E'),
                            "worker {wid} iter {it} saw pgwire error on `{stmt}`"
                        );
                    }
                    td.fetch_add(delta, Ordering::Relaxed);
                }
            }));
        }
        for w in workers {
            w.join().expect("worker join");
        }
        srv_handle.abort();

        let net_delta = total_delta.load(Ordering::Relaxed);
        expected_branch_sum = 16 * 1000 + net_delta;
        expected_acct_sum = 64 * 1000 + net_delta;
        expected_hist_cnt = 16 * 12;

        // Immediately run secondary/numeric/columnar reads WITHOUT waiting for background catch-up:
        // `HoloLock::read_with_sec_settled` MUST flush `DeferredSecOp` linearly before exposing `StoreReadGuard`!
        let r_bsum = exec_sql(&db, "SELECT SUM(balance) FROM branches", vec![], None, None);
        assert_eq!(r_bsum.rows[0][0], serde_json::json!(expected_branch_sum));

        let r_asum = exec_sql(&db, "SELECT SUM(balance) FROM accounts", vec![], None, None);
        assert_eq!(r_asum.rows[0][0], serde_json::json!(expected_acct_sum));

        let r_range = exec_sql(
            &db,
            "SELECT COUNT(*) FROM accounts WHERE balance > 1000",
            vec![],
            None,
            None,
        );
        assert_eq!(r_range.rows[0][0], serde_json::json!(64));

        let r_hcnt = exec_sql(&db, "SELECT COUNT(*) FROM history", vec![], None, None);
        assert_eq!(r_hcnt.rows[0][0], serde_json::json!(expected_hist_cnt));

        // Verify `DELETE` after `HOT` insert/update works cleanly and updates counts
        exec_sql(
            &db,
            "DELETE FROM history WHERE seq = 0",
            vec![],
            None,
            None,
        );
        let r_hcnt2 = exec_sql(&db, "SELECT COUNT(*) FROM history", vec![], None, None);
        assert_eq!(r_hcnt2.rows[0][0], serde_json::json!(expected_hist_cnt - 1));
    }

    // Reopen from cold WAL to verify `JWB1` / `JWU1` / `Delete` durability matches HOT RAM state!
    let db_reopened = SimpleQueryExecutor::open(&db_path);
    let r_re_b = exec_sql(
        &db_reopened,
        "SELECT SUM(balance) FROM branches",
        vec![],
        None,
        None,
    );
    assert_eq!(r_re_b.rows[0][0], serde_json::json!(expected_branch_sum));
    let r_re_a = exec_sql(
        &db_reopened,
        "SELECT SUM(balance) FROM accounts",
        vec![],
        None,
        None,
    );
    assert_eq!(r_re_a.rows[0][0], serde_json::json!(expected_acct_sum));
    let r_re_h = exec_sql(
        &db_reopened,
        "SELECT COUNT(*) FROM history",
        vec![],
        None,
        None,
    );
    assert_eq!(r_re_h.rows[0][0], serde_json::json!(expected_hist_cnt - 1));
}

#[test]
fn test_v027_flat_vcol_prog_q01_dict_groupby_and_case_mask_join() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = SimpleQueryExecutor::open(dir.path());

    exec_sql(
        &db,
        "CREATE TABLE nation (n_nationkey BIGINT, n_name TEXT)",
        vec![],
        None,
        None,
    );
    exec_sql(
        &db,
        "CREATE TABLE part (p_partkey BIGINT, p_type TEXT)",
        vec![],
        None,
        None,
    );
    exec_sql(
        &db,
        "CREATE TABLE supplier (s_suppkey BIGINT, s_nationkey BIGINT)",
        vec![],
        None,
        None,
    );
    exec_sql(
        &db,
        "CREATE TABLE orders (o_orderkey BIGINT, o_orderpriority TEXT, o_orderdate TEXT)",
        vec![],
        None,
        None,
    );
    exec_sql(
        &db,
        "CREATE TABLE lineitem (
            l_orderkey BIGINT,
            l_partkey BIGINT,
            l_suppkey BIGINT,
            l_quantity DOUBLE PRECISION,
            l_extendedprice DOUBLE PRECISION,
            l_discount DOUBLE PRECISION,
            l_tax DOUBLE PRECISION,
            l_returnflag TEXT,
            l_linestatus TEXT,
            l_shipdate TEXT,
            l_shipmode TEXT
        )",
        vec![],
        None,
        None,
    );

    let nations = ["BRAZIL", "FRANCE", "JAPAN", "PERU", "CANADA"];
    for (i, n) in nations.iter().enumerate() {
        exec_sql(
            &db,
            "INSERT INTO nation VALUES ($1, $2)",
            vec![serde_json::json!(i as i64), serde_json::json!(*n)],
            None,
            None,
        );
    }

    // Load 2,000 parts (`PROMO POLISHED STEEL` vs `STANDARD ANODIZED BRASS`)
    {
        let p_schema = Arc::new(Schema::new(vec![
            Field::new("p_partkey", DataType::Int64, false),
            Field::new("p_type", DataType::Utf8, false),
        ]));
        let pkeys: Vec<i64> = (1..=2_000).collect();
        let ptypes: Vec<String> = (1..=2_000)
            .map(|k| {
                if k % 4 == 0 {
                    "PROMO POLISHED STEEL".to_string()
                } else {
                    "STANDARD ANODIZED BRASS".to_string()
                }
            })
            .collect();
        let batch = RecordBatch::try_new(
            p_schema,
            vec![
                Arc::new(Int64Array::from(pkeys)),
                Arc::new(StringArray::from(ptypes)),
            ],
        )
        .expect("part batch");
        let _ = db
            .bulk_insert_arrow(
                "part",
                &["p_partkey".into(), "p_type".into()],
                &[batch],
            )
            .expect("part arrow")
            .expect("part load");
    }

    // Load 500 suppliers
    {
        let s_schema = Arc::new(Schema::new(vec![
            Field::new("s_suppkey", DataType::Int64, false),
            Field::new("s_nationkey", DataType::Int64, false),
        ]));
        let skeys: Vec<i64> = (1..=500).collect();
        let snats: Vec<i64> = (1..=500).map(|k| k % 5).collect();
        let batch = RecordBatch::try_new(
            s_schema,
            vec![
                Arc::new(Int64Array::from(skeys)),
                Arc::new(Int64Array::from(snats)),
            ],
        )
        .expect("supp batch");
        let _ = db
            .bulk_insert_arrow(
                "supplier",
                &["s_suppkey".into(), "s_nationkey".into()],
                &[batch],
            )
            .expect("supp arrow")
            .expect("supp load");
    }

    // Load 30,000 orders
    let prios = ["1-URGENT", "2-HIGH", "3-MEDIUM", "4-NOT SPECIFIED", "5-LOW"];
    {
        let o_schema = Arc::new(Schema::new(vec![
            Field::new("o_orderkey", DataType::Int64, false),
            Field::new("o_orderpriority", DataType::Utf8, false),
            Field::new("o_orderdate", DataType::Utf8, false),
        ]));
        let okeys: Vec<i64> = (1..=30_000).map(|k| k * 4).collect();
        let oprios: Vec<String> = (1..=30_000)
            .map(|k| prios[(k as usize) % prios.len()].to_string())
            .collect();
        let odates: Vec<String> = (1..=30_000)
            .map(|k| format!("{}-05-10", 1995 + (k % 2)))
            .collect();
        let batch = RecordBatch::try_new(
            o_schema,
            vec![
                Arc::new(Int64Array::from(okeys)),
                Arc::new(StringArray::from(oprios)),
                Arc::new(StringArray::from(odates)),
            ],
        )
        .expect("orders batch");
        let _ = db
            .bulk_insert_arrow(
                "orders",
                &[
                    "o_orderkey".into(),
                    "o_orderpriority".into(),
                    "o_orderdate".into(),
                ],
                &[batch],
            )
            .expect("orders arrow")
            .expect("orders load");
    }

    // Load 300,000 lineitem rows (> 262,144 `.jcol` multi-segment spill!)
    let n_li = 300_000usize;
    let rflags = ["A", "N", "R"];
    let lstats = ["F", "O"];
    let smodes = ["MAIL", "SHIP", "AIR"];
    let mut exp_q06 = 0.0f64;
    let mut exp_q14_promo = 0.0f64;
    let mut exp_q14_tot = 0.0f64;
    let mut exp_q12_high_mail = 0i64;
    let mut exp_q08_brazil_1995 = 0.0f64;
    let mut exp_q08_tot_1995 = 0.0f64;

    {
        let li_schema = Arc::new(Schema::new(vec![
            Field::new("l_orderkey", DataType::Int64, false),
            Field::new("l_partkey", DataType::Int64, false),
            Field::new("l_suppkey", DataType::Int64, false),
            Field::new("l_quantity", DataType::Float64, false),
            Field::new("l_extendedprice", DataType::Float64, false),
            Field::new("l_discount", DataType::Float64, false),
            Field::new("l_tax", DataType::Float64, false),
            Field::new("l_returnflag", DataType::Utf8, false),
            Field::new("l_linestatus", DataType::Utf8, false),
            Field::new("l_shipdate", DataType::Utf8, false),
            Field::new("l_shipmode", DataType::Utf8, false),
        ]));
        let mut c_ok = Vec::with_capacity(n_li);
        let mut c_pk = Vec::with_capacity(n_li);
        let mut c_sk = Vec::with_capacity(n_li);
        let mut c_qt = Vec::with_capacity(n_li);
        let mut c_ep = Vec::with_capacity(n_li);
        let mut c_dc = Vec::with_capacity(n_li);
        let mut c_tx = Vec::with_capacity(n_li);
        let mut c_rf = Vec::with_capacity(n_li);
        let mut c_ls = Vec::with_capacity(n_li);
        let mut c_sd = Vec::with_capacity(n_li);
        let mut c_sm = Vec::with_capacity(n_li);

        for i in 0..n_li {
            let ord_idx = (i % 30_000) + 1;
            let ok = (ord_idx as i64) * 4;
            let pk = ((i % 2_000) + 1) as i64;
            let sk = ((i % 500) + 1) as i64;
            let qt = 1.0 + (i % 20) as f64;
            let ep = 100.0 + (i % 40) as f64 * 5.0;
            let dc = 0.05;
            let tx = 0.02;
            let rf = rflags[i % 3];
            let ls = lstats[i % 2];
            let sdate = if i % 2 == 0 {
                "1995-09-15"
            } else {
                "1996-03-15"
            };
            let sm = smodes[i % 3];
            let vol = ep * (1.0 - dc);

            if sdate == "1995-09-15" && qt < 24.0 {
                exp_q06 += ep * dc;
                exp_q14_tot += vol;
                if pk % 4 == 0 {
                    exp_q14_promo += vol;
                }
            }
            let pr = prios[ord_idx % prios.len()];
            if sm == "MAIL" && (pr == "1-URGENT" || pr == "2-HIGH") {
                exp_q12_high_mail += 1;
            }
            let o_yr = 1995 + (ord_idx % 2);
            let nat = nations[(sk as usize) % 5];
            if o_yr == 1995 {
                exp_q08_tot_1995 += vol;
                if nat == "BRAZIL" {
                    exp_q08_brazil_1995 += vol;
                }
            }

            c_ok.push(ok);
            c_pk.push(pk);
            c_sk.push(sk);
            c_qt.push(qt);
            c_ep.push(ep);
            c_dc.push(dc);
            c_tx.push(tx);
            c_rf.push(rf.to_string());
            c_ls.push(ls.to_string());
            c_sd.push(sdate.to_string());
            c_sm.push(sm.to_string());
        }

        let batch = RecordBatch::try_new(
            li_schema,
            vec![
                Arc::new(Int64Array::from(c_ok)),
                Arc::new(Int64Array::from(c_pk)),
                Arc::new(Int64Array::from(c_sk)),
                Arc::new(Float64Array::from(c_qt)),
                Arc::new(Float64Array::from(c_ep)),
                Arc::new(Float64Array::from(c_dc)),
                Arc::new(Float64Array::from(c_tx)),
                Arc::new(StringArray::from(c_rf)),
                Arc::new(StringArray::from(c_ls)),
                Arc::new(StringArray::from(c_sd)),
                Arc::new(StringArray::from(c_sm)),
            ],
        )
        .expect("li batch");
        let _ = db
            .bulk_insert_arrow(
                "lineitem",
                &[
                    "l_orderkey".into(),
                    "l_partkey".into(),
                    "l_suppkey".into(),
                    "l_quantity".into(),
                    "l_extendedprice".into(),
                    "l_discount".into(),
                    "l_tax".into(),
                    "l_returnflag".into(),
                    "l_linestatus".into(),
                    "l_shipdate".into(),
                    "l_shipmode".into(),
                ],
                &[batch],
            )
            .expect("li arrow")
            .expect("li load");
    }

    // 1. Verify `Q01` 8-aggregate 2-column `.jcol` dictionary `GROUP BY` (`FlatVColF64Prog`)
    let r_q01 = exec_sql(
        &db,
        "SELECT l_returnflag, l_linestatus,
                SUM(l_quantity),
                SUM(l_extendedprice),
                SUM(l_extendedprice * (1 - l_discount)),
                SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax)),
                AVG(l_quantity),
                AVG(l_extendedprice),
                AVG(l_discount),
                COUNT(*)
         FROM lineitem
         WHERE l_shipdate <= '1998-09-02'
         GROUP BY l_returnflag, l_linestatus
         ORDER BY l_returnflag, l_linestatus",
        vec![],
        None,
        None,
    );
    assert_eq!(r_q01.rows.len(), 6);
    let tot_cnt: i64 = r_q01
        .rows
        .iter()
        .map(|r| r[9].as_i64().expect("cnt"))
        .sum();
    assert_eq!(tot_cnt, n_li as i64);

    // 2. Verify `Q06` ungrouped `FlatVColF64Prog`
    let r_q06 = exec_sql(
        &db,
        "SELECT SUM(l_extendedprice * l_discount)
         FROM lineitem
         WHERE l_shipdate >= '1995-01-01' AND l_shipdate < '1996-01-01' AND l_quantity < 24",
        vec![],
        None,
        None,
    );
    let got_q06 = r_q06.rows[0][0].as_f64().expect("q06 f64");
    assert!((got_q06 - exp_q06).abs() < 1e-4, "{got_q06} vs {exp_q06}");

    // 3. Verify `Q14` ungrouped unique-branch `CASE WHEN p_type LIKE 'PROMO%'` (`JoinFlatNumProg`!)
    let r_q14 = exec_sql(
        &db,
        "SELECT 100.00 * SUM(CASE WHEN p_type LIKE 'PROMO%' THEN l_extendedprice * (1 - l_discount) ELSE 0 END)
                / SUM(l_extendedprice * (1 - l_discount))
         FROM lineitem, part
         WHERE l_partkey = p_partkey
           AND l_shipdate >= '1995-09-01' AND l_shipdate < '1995-10-01'",
        vec![],
        None,
        None,
    );
    let got_q14 = r_q14.rows[0][0].as_f64().expect("q14 f64");
    let want_q14 = 100.0 * exp_q14_promo / exp_q14_tot;
    assert!((got_q14 - want_q14).abs() < 1e-6, "{got_q14} vs {want_q14}");

    // 4. Verify `Q12` integer `SUM(CASE WHEN ... THEN 1 ELSE 0 END)` (`int_exact_in_f64` + `SmallJoinAxis` `par_chunks`!)
    let r_q12 = exec_sql(
        &db,
        "SELECT l_shipmode,
                SUM(CASE WHEN o_orderpriority = '1-URGENT' OR o_orderpriority = '2-HIGH' THEN 1 ELSE 0 END) AS high_cnt
         FROM orders, lineitem
         WHERE o_orderkey = l_orderkey AND l_shipmode IN ('MAIL', 'SHIP')
         GROUP BY l_shipmode
         ORDER BY l_shipmode",
        vec![],
        None,
        None,
    );
    assert_eq!(r_q12.rows.len(), 2);
    assert_eq!(r_q12.rows[0][0], serde_json::json!("MAIL"));
    assert_eq!(r_q12.rows[0][1], serde_json::json!(exp_q12_high_mail));

    // 5. Verify `Q08`-style `CASE WHEN nation = 'BRAZIL'` market-share join
    let r_q08 = exec_sql(
        &db,
        "SELECT o_year,
                SUM(CASE WHEN nation = 'BRAZIL' THEN volume ELSE 0 END) / SUM(volume) AS mkt_share
         FROM (
             SELECT EXTRACT(YEAR FROM o.o_orderdate) AS o_year,
                    l.l_extendedprice * (1 - l.l_discount) AS volume,
                    n.n_name AS nation
             FROM lineitem l
             JOIN orders o ON l.l_orderkey = o.o_orderkey
             JOIN supplier s ON l.l_suppkey = s.s_suppkey
             JOIN nation n ON s.s_nationkey = n.n_nationkey
         ) AS all_nations
         GROUP BY o_year
         ORDER BY o_year",
        vec![],
        None,
        None,
    );
    assert_eq!(r_q08.rows[0][0], serde_json::json!(1995));
    let got_q08 = r_q08.rows[0][1].as_f64().expect("q08 share");
    let want_q08 = exp_q08_brazil_1995 / exp_q08_tot_1995;
    assert!((got_q08 - want_q08).abs() < 1e-6, "{got_q08} vs {want_q08}");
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

/// Build a 2-page (128 KiB) Wasm module for counterfactual `WORLD TOURNAMENT SNAPSHOT`:
/// - Fresh (`jdb_is_resumed() == 0`): writes `mem[8192] = 777`, `global[0] = 11`, yields `"tourn-cp"`.
/// - Resumed (`jdb_is_resumed() == 1`): reads candidate digit `argv[1][0]` (`'0'..'9'` or `'X'`),
///   returns `9` if `'X'` (simulating a failed candidate), otherwise updates row `id = 1` in the
///   branch's isolated CoW `strategy_eval` table (`SET score = 10X`) so ONLY the winning branch's
///   row can be merged into `main` via 4-sort `MERGE WORLD ... STRICT`!
fn build_tournament_wasm() -> Vec<u8> {
    let mut wasm = b"\x00asm\x01\x00\x00\x00".to_vec();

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
    push_wasm_section(&mut wasm, 3, &[0x01, 0x00]);
    push_wasm_section(&mut wasm, 5, &[0x01, 0x00, 0x02]);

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

    let sql_tmpl = b"UPDATE strategy_eval SET score = 100 WHERE id = 1";
    assert_eq!(sql_tmpl[35], b'0');

    let mut data_blob = Vec::new();
    data_blob.extend_from_slice(b"tourn-cp");
    while data_blob.len() < 16 {
        data_blob.push(0);
    }
    let sql_off = 256 + data_blob.len() as i32;
    data_blob.extend_from_slice(sql_tmpl);
    let sql_len = sql_tmpl.len() as i32;

    let mut code = Vec::new();
    code.extend_from_slice(&[0x01, 0x01, 0x7F]);
    code.extend_from_slice(&[0x10, 0x00, 0x45, 0x04, 0x7F]);
    code.push(0x41);
    push_leb_i32(&mut code, 8192);
    code.push(0x41);
    push_leb_i32(&mut code, 777);
    code.extend_from_slice(&[0x36, 0x02, 0x00]);
    code.push(0x41);
    push_leb_i32(&mut code, 11);
    code.extend_from_slice(&[0x24, 0x00]);
    for v in [256, 8, 0] {
        code.push(0x41);
        push_leb_i32(&mut code, v);
    }
    code.extend_from_slice(&[0x10, 0x01]);

    code.push(0x05);
    code.push(0x41);
    push_leb_i32(&mut code, 1024);
    code.push(0x41);
    push_leb_i32(&mut code, 1100);
    code.extend_from_slice(&[0x10, 0x02, 0x1A]);

    code.push(0x41);
    push_leb_i32(&mut code, 1028);
    code.extend_from_slice(&[0x28, 0x02, 0x00]);
    code.extend_from_slice(&[0x2D, 0x00, 0x00]);
    code.extend_from_slice(&[0x22, 0x00]);

    code.push(0x41);
    push_leb_i32(&mut code, 88); // 'X'
    code.push(0x46);
    code.extend_from_slice(&[0x04, 0x7F]);
    code.push(0x41);
    push_leb_i32(&mut code, 9);
    code.push(0x05);

    code.push(0x41);
    push_leb_i32(&mut code, sql_off + 35);
    code.extend_from_slice(&[0x20, 0x00]);
    code.extend_from_slice(&[0x3A, 0x00, 0x00]);

    for v in [sql_off, sql_len, 2048, 512, 2400] {
        code.push(0x41);
        push_leb_i32(&mut code, v);
    }
    code.extend_from_slice(&[0x10, 0x03, 0x1A]);
    code.push(0x41);
    push_leb_i32(&mut code, 0);
    code.push(0x0B);

    code.push(0x0B);
    code.push(0x0B);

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
async fn test_v027_world_tournament_snapshot_pareto_sql_rest_mcp_and_virtual_table() {
    let tools = all_sota_tool_definitions();
    assert_eq!(tools.len(), 86);
    assert!(tools.iter().any(|t| t.name == "world.tournament_snapshot"));
    assert!(tools.iter().any(|t| t.name == "world.list_tournaments"));

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(SimpleQueryExecutor::open(dir.path()));
    let world_rt = db.world_runtime_handle();

    exec_sql(
        &db,
        "CREATE TABLE strategy_eval (id INT PRIMARY KEY, score INT)",
        vec![],
        None,
        None,
    );
    exec_sql(
        &db,
        "INSERT INTO strategy_eval VALUES (1, 0)",
        vec![],
        None,
        None,
    );

    world_rt
        .grant_capability(
            "main",
            WorldCapabilityPolicy {
                allowed_vfs_prefixes: vec!["/mod".into()],
                allowed_sql_tables: vec!["strategy_eval".into()],
                allowed_egress_hosts: vec![],
                sealed_secret_handles: vec![],
                max_energy_uj: Some(500_000),
            },
        )
        .expect("grant cap");

    let wasm = build_tournament_wasm();
    world_rt
        .write_vfs_bytes("main", "/mod/tournament_v027.wasm", &wasm, "test")
        .expect("write wasm");

    let r_cap = exec_sql(
        &db,
        "WORLD SNAPSHOT IN 'main' MODULE '/mod/tournament_v027.wasm' TAG 'tourn-root'",
        vec![],
        None,
        None,
    );
    let snap_root = r_cap.rows[0][0].as_str().expect("snap_root").to_string();

    // 1. SQL `WORLD TOURNAMENT SNAPSHOT` (`MAXIMIZE`):
    //    5 candidates (`"2"`, `"7"`, `"4"`, `"X"` failing, `"5"`):
    //    ALL surviving branches update the SAME primary key (`id = 1`), which would conflict under
    //    blind `WORLD FANOUT SNAPSHOT ... MERGE INTO`, whereas `WORLD TOURNAMENT SNAPSHOT` scores
    //    every isolated CoW branch, selects ONLY winner `"7"` (`score = 107`, `rank = 1`), merges it
    //    cleanly into `main`, and aborts all 4 losers!
    let t_sql = format!(
        "WORLD TOURNAMENT SNAPSHOT '{snap_root}' \
         ARGS_JSON '[[\"2\"],[\"7\"],[\"4\"],[\"X\"],[\"5\"]]' \
         SCORE SQL 'SELECT score FROM strategy_eval WHERE id = 1' \
         MAXIMIZE MERGE WINNER INTO 'main'"
    );
    let r_tourn = exec_sql(&db, &t_sql, vec![], None, None);
    assert_eq!(r_tourn.rows.len(), 5);
    assert_eq!(r_tourn.affected_rows, Some(1));
    // Branch 1 (`"7"` -> score 107) must be `selected_winner = true`, `merged = true`, `pareto_optimal = true`, `rank = 1`!
    assert_eq!(r_tourn.rows[1][5], serde_json::json!(107.0));
    assert_eq!(r_tourn.rows[1][8], serde_json::json!(true)); // pareto_optimal
    assert_eq!(r_tourn.rows[1][9], serde_json::json!(1)); // rank
    assert_eq!(r_tourn.rows[1][10], serde_json::json!(true)); // selected_winner
    assert_eq!(r_tourn.rows[1][11], serde_json::json!(true)); // merged
    // Branch 3 (`"X"`) failed (`ok = false`, `eligible = false`)
    assert_eq!(r_tourn.rows[3][4], serde_json::json!(false));
    assert_eq!(r_tourn.rows[3][7], serde_json::json!(false));

    // Verify `main` now holds winner `"7"`'s exact SQL mutation (`score == 107`) and zero leaked worlds!
    let main_row = exec_sql(
        &db,
        "SELECT score FROM strategy_eval WHERE id = 1",
        vec![],
        None,
        None,
    );
    assert_eq!(main_row.rows[0][0], serde_json::json!(107));

    let worlds = exec_sql(&db, "SHOW WORLDS", vec![], None, None);
    assert!(
        !worlds
            .rows
            .iter()
            .any(|r| r[0].as_str().is_some_and(|n| n.starts_with("__jdb_tourn_"))),
        "tournament branches must be cleaned up"
    );

    // 2. REST `POST /api/v1/worlds/snapshots/{id}/tournament` (`MINIMIZE` sense -> `"1"` score 101 beats `"8"` score 108!)
    let app = world_mount_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    });
    let http_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/api/v1/worlds/snapshots/{snap_root}/tournament"))
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"branch_args":[["8"],["1"],["6"]],"score_sql":"SELECT score FROM strategy_eval WHERE id = 1","direction":"MINIMIZE","merge_into":"main"}"#,
                ))
                .expect("req"),
        )
        .await
        .expect("http tournament");
    assert_eq!(http_resp.status(), StatusCode::OK);
    let body: serde_json::Value = serde_json::from_slice(
        &http_resp
            .into_body()
            .collect()
            .await
            .expect("bytes")
            .to_bytes(),
    )
    .expect("json");
    assert_eq!(body["ok"], serde_json::json!(true));
    assert_eq!(body["tournament"]["winner_index"], serde_json::json!(1));
    assert_eq!(body["tournament"]["winner_score"], serde_json::json!(101.0));
    assert_eq!(body["tournament"]["winner_merged"], serde_json::json!(true));
    assert_eq!(body["tournament"]["losers_aborted"], serde_json::json!(2));

    let main_after_min = exec_sql(
        &db,
        "SELECT score FROM strategy_eval WHERE id = 1",
        vec![],
        None,
        None,
    );
    assert_eq!(main_after_min.rows[0][0], serde_json::json!(101));

    // 3. MCP `world.tournament_snapshot` + `world.list_tournaments` + 9th virtual table `sys_world_tournaments`!
    let mcp = DatabaseToolHandler::new(db.clone());
    let mcp_t = mcp.call_tool(ToolCallRequest {
        id: "t1".into(),
        tool: "world.tournament_snapshot".into(),
        arguments: HashMap::from([
            ("snapshot_id".into(), serde_json::json!(snap_root)),
            (
                "score_sql".into(),
                serde_json::json!("SELECT score FROM strategy_eval WHERE id = 1"),
            ),
            (
                "branch_args".into(),
                serde_json::json!([["3"], ["9"], ["4"]]),
            ),
            ("direction".into(), serde_json::json!("MAXIMIZE")),
            ("merge_into".into(), serde_json::json!("main")),
        ]),
    });
    assert!(mcp_t.error.is_none(), "{:?}", mcp_t.error);

    let main_after_mcp = exec_sql(
        &db,
        "SELECT score FROM strategy_eval WHERE id = 1",
        vec![],
        None,
        None,
    );
    assert_eq!(main_after_mcp.rows[0][0], serde_json::json!(109));

    let mcp_ls = mcp.call_tool(ToolCallRequest {
        id: "t2".into(),
        tool: "world.list_tournaments".into(),
        arguments: HashMap::new(),
    });
    assert!(mcp_ls.error.is_none(), "{:?}", mcp_ls.error);

    let vt = exec_sql(
        &db,
        "SELECT tournament_id, direction, candidate_count, eligible_count, winner_score, winner_merged
         FROM sys_world_tournaments
         ORDER BY created_at_ms ASC",
        vec![],
        None,
        None,
    );
    assert_eq!(vt.rows.len(), 3);
    assert_eq!(vt.rows[0][1], serde_json::json!("MAXIMIZE"));
    assert_eq!(vt.rows[0][4], serde_json::json!(107.0));
    assert_eq!(vt.rows[1][1], serde_json::json!("MINIMIZE"));
    assert_eq!(vt.rows[1][4], serde_json::json!(101.0));
    assert_eq!(vt.rows[2][1], serde_json::json!("MAXIMIZE"));
    assert_eq!(vt.rows[2][4], serde_json::json!(109.0));

    let list_http = app
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/api/v1/worlds/tournaments")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("http get tournaments");
    assert_eq!(list_http.status(), StatusCode::OK);
}
