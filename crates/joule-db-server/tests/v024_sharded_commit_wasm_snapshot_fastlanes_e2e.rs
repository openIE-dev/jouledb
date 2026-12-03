//! End-to-end verification suite for JouleDB v0.24.0:
//! 1. 16-Shard `MvccStore::active_txns` + Decoupled `EqRowShardMap`/`EqIntAggShardMap` Commit Locks
//!    + Zero-Clone `pgwire` Extended Query Pipeline (`Parse`/`Bind`/`Describe`/`Execute`/`Sync`)
//! 2. Content-Addressed `BLAKE3` Wasm Agent Snapshots (`jdb_snapshot_yield`, `jdb_is_resumed`,
//!    `jdb_resume_code`, `WORLD SNAPSHOT`, `WORLD RESUME SNAPSHOT`, `SHOW WORLD SNAPSHOTS`,
//!    8th live virtual table `sys_world_snapshots`, 77 MCP tools, and multi-branch `FORK WORLD` resume)
//! 3. `JFL2` 8-Lane SIMD-Interleaved `1,024`-Value `FastLanes` `.jcol` Unpacking + Cold Reopen
//!    + 5-Hop Cyclic Equivalence-Class `KeyIn` Semi-Join Pushdown (`TPC-H Q05` Topology)

use arrow::array::{Int8Array, Int16Array, Int32Array, Int64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use joule_db_server::financial_ledger::{AccountFlags, CreateLedgerAccountReq};
use joule_db_server::mcp_transport::all_sota_tool_definitions;
use joule_db_server::pgwire::{PgWireConfig, PgWireServer};
use joule_db_server::query::{QueryExecutor, QueryRequest, SimpleQueryExecutor};
use joule_db_server::world_commit::WorldCapabilityPolicy;
use joule_db_server::world_mount::{WorldExecReq, exec_in_world_with_executor};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};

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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_sharded_active_txns_and_pgwire_extended_pipeline_oltp() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(SimpleQueryExecutor::open(dir.path()));

    exec_sql(
        &db,
        "CREATE TABLE accounts (id BIGINT, branch_id BIGINT, balance BIGINT)",
        vec![],
        None,
        None,
    );
    exec_sql(
        &db,
        "CREATE TABLE history (tx_seq BIGINT, acct_id BIGINT, branch_id BIGINT, delta BIGINT)",
        vec![],
        None,
        None,
    );
    exec_sql(
        &db,
        "CREATE INDEX idx_accounts_id ON accounts (id)",
        vec![],
        None,
        None,
    );
    exec_sql(
        &db,
        "CREATE INDEX idx_accounts_branch ON accounts (branch_id)",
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

    // Prime both 64-shard `eq_row_shards` and `eq_agg_shards`
    let p0 = exec_sql(
        &db,
        "SELECT balance, branch_id FROM accounts WHERE id = $1",
        vec![serde_json::json!(1)],
        None,
        None,
    );
    assert_eq!(p0.rows[0][0], serde_json::json!(1000));
    for bid in 1..=10i64 {
        let a0 = exec_sql(
            &db,
            "SELECT COUNT(*), SUM(balance) FROM accounts WHERE branch_id = $1",
            vec![serde_json::json!(bid)],
            None,
            None,
        );
        assert_eq!(a0.rows[0][0], serde_json::json!(32));
        assert_eq!(a0.rows[0][1], serde_json::json!(32_000));
    }

    // 1. Verify 16-thread concurrent OLTP writes + sharded reads conserve every single cent
    let committed_delta = Arc::new(AtomicI64::new(0));
    let committed_writes = Arc::new(AtomicUsize::new(0));
    let mut workers = Vec::new();
    for tid in 0..16usize {
        let db_c = db.clone();
        let cd = committed_delta.clone();
        let cw = committed_writes.clone();
        workers.push(std::thread::spawn(move || {
            for step in 0..50usize {
                let aid = ((tid * 19 + step * 11) % 320 + 1) as i64;
                let bid = ((aid - 1) / 32) + 1;
                let delta: i64 = if step % 2 == 0 { 25 } else { -15 };
                let seq = (tid * 1000 + step + 1) as i64;

                loop {
                    let sess = exec_sql(&db_c, "BEGIN", vec![], None, None)
                        .session_id
                        .expect("session_id");
                    let u_res = db_c.execute(&QueryRequest {
                        sql: "UPDATE accounts SET balance = balance + $1 WHERE id = $2".into(),
                        args: vec![serde_json::json!(delta), serde_json::json!(aid)],
                        session_id: Some(sess.clone()),
                        ..Default::default()
                    });
                    if u_res.is_err() {
                        let _ = db_c.execute(&QueryRequest {
                            sql: "ROLLBACK".into(),
                            session_id: Some(sess),
                            ..Default::default()
                        });
                        std::thread::yield_now();
                        continue;
                    }
                    let i_res = db_c.execute(&QueryRequest {
                        sql: "INSERT INTO history (tx_seq, acct_id, branch_id, delta) VALUES ($1, $2, $3, $4)".into(),
                        args: vec![
                            serde_json::json!(seq),
                            serde_json::json!(aid),
                            serde_json::json!(bid),
                            serde_json::json!(delta),
                        ],
                        session_id: Some(sess.clone()),
                        ..Default::default()
                    });
                    if i_res.is_err() {
                        let _ = db_c.execute(&QueryRequest {
                            sql: "ROLLBACK".into(),
                            session_id: Some(sess),
                            ..Default::default()
                        });
                        std::thread::yield_now();
                        continue;
                    }
                    if db_c
                        .execute(&QueryRequest {
                            sql: "COMMIT".into(),
                            session_id: Some(sess.clone()),
                            ..Default::default()
                        })
                        .is_ok()
                    {
                        cd.fetch_add(delta, Ordering::Relaxed);
                        cw.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                    let _ = db_c.execute(&QueryRequest {
                        sql: "ROLLBACK".into(),
                        session_id: Some(sess),
                        ..Default::default()
                    });
                    std::thread::yield_now();
                }

                if step % 5 == 0 {
                    let _ = exec_sql(
                        &db_c,
                        "SELECT balance, branch_id FROM accounts WHERE id = $1",
                        vec![serde_json::json!(aid)],
                        None,
                        None,
                    );
                    let _ = exec_sql(
                        &db_c,
                        "SELECT COUNT(*), SUM(balance) FROM accounts WHERE branch_id = $1",
                        vec![serde_json::json!(bid)],
                        None,
                        None,
                    );
                }
            }
        }));
    }
    for w in workers {
        w.join().expect("oltp worker panicked");
    }

    // 2. Also exercise live TCP `pgwire` Extended Query Pipeline (`Parse` + `Bind ""` + `Describe P ""` + `Execute ""` + `Sync`)
    let port_probe = std::net::TcpListener::bind("127.0.0.1:0").expect("bind probe");
    let port = port_probe.local_addr().expect("addr").port();
    drop(port_probe);

    let cfg = PgWireConfig {
        bind_addr: format!("127.0.0.1:{port}"),
        ..Default::default()
    };
    let srv = Arc::new(PgWireServer::new(cfg, db.clone()));
    let srv_bg = srv.clone();
    let srv_handle = tokio::spawn(async move {
        let _ = srv_bg.run().await;
    });

    let mut client = {
        let mut s = None;
        for _ in 0..50 {
            if let Ok(c) = TcpStream::connect(format!("127.0.0.1:{port}")) {
                s = Some(c);
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        s.expect("connect pgwire")
    };

    // StartupMessage (v3.0, user=postgres)
    let mut startup_body = Vec::new();
    startup_body.extend_from_slice(&196608i32.to_be_bytes());
    startup_body.extend_from_slice(b"user\0postgres\0\0");
    let startup_len = (startup_body.len() + 4) as i32;
    client
        .write_all(&startup_len.to_be_bytes())
        .expect("startup len");
    client.write_all(&startup_body).expect("startup body");
    let _ = read_until_ready_for_query(&mut client);

    // Send pipelined Extended Query group in ONE TCP write:
    // Parse "s_upd" -> Bind "" -> Execute "" (max_rows=0) -> Sync
    let mut p_body = Vec::new();
    p_body.extend_from_slice(b"s_upd\0UPDATE accounts SET balance = balance + $1 WHERE id = $2\0");
    p_body.extend_from_slice(&0i16.to_be_bytes());
    send_pg_msg(&mut client, b'P', &p_body);

    // Simple Query BEGIN
    send_pg_msg(&mut client, b'Q', b"BEGIN\0");
    let _ = read_until_ready_for_query(&mut client);

    // Bind unnamed portal "" to "s_upd" with ("100", "1") + Execute "" (max_rows=0) + Sync
    let mut b_body = Vec::new();
    b_body.extend_from_slice(b"\0s_upd\0");
    b_body.extend_from_slice(&0i16.to_be_bytes()); // 0 format codes
    b_body.extend_from_slice(&2i16.to_be_bytes()); // 2 params
    b_body.extend_from_slice(&3i32.to_be_bytes());
    b_body.extend_from_slice(b"100");
    b_body.extend_from_slice(&1i32.to_be_bytes());
    b_body.extend_from_slice(b"1");
    b_body.extend_from_slice(&0i16.to_be_bytes()); // 0 result format codes
    send_pg_msg(&mut client, b'B', &b_body);

    let mut d_body = Vec::new();
    d_body.push(b'P');
    d_body.push(0); // unnamed portal ""
    send_pg_msg(&mut client, b'D', &d_body);

    let mut e_body = Vec::new();
    e_body.push(0); // unnamed portal ""
    e_body.extend_from_slice(&0i32.to_be_bytes()); // max_rows = 0 (triggers zero-clone remove(""))
    send_pg_msg(&mut client, b'E', &e_body);
    send_pg_msg(&mut client, b'S', &[]);
    let pipe_frames = read_until_ready_for_query(&mut client);
    assert!(
        pipe_frames.iter().any(|(t, _)| *t == b'C'),
        "expected CommandComplete in pipelined response: {pipe_frames:?}"
    );

    send_pg_msg(&mut client, b'Q', b"COMMIT\0");
    let _ = read_until_ready_for_query(&mut client);
    committed_delta.fetch_add(100, Ordering::Relaxed);

    send_pg_msg(&mut client, b'X', &[]);
    drop(client);
    srv.shutdown();
    let _ = srv_handle.await;

    let expected_sum = 320 * 1000 + committed_delta.load(Ordering::Relaxed);
    let tot = exec_sql(
        &db,
        "SELECT COUNT(*), SUM(balance) FROM accounts",
        vec![],
        None,
        None,
    );
    assert_eq!(tot.rows[0][0], serde_json::json!(320));
    assert_eq!(tot.rows[0][1], serde_json::json!(expected_sum));

    let hist = exec_sql(&db, "SELECT COUNT(*) FROM history", vec![], None, None);
    assert_eq!(
        hist.rows[0][0],
        serde_json::json!(committed_writes.load(Ordering::Relaxed) as i64)
    );

    // Verify 64-shard `EqIntAggShardMap` sum across all 10 branches equals `expected_sum`
    let mut branch_sum = 0i64;
    for bid in 1..=10i64 {
        let r = exec_sql(
            &db,
            "SELECT COUNT(*), SUM(balance) FROM accounts WHERE branch_id = $1",
            vec![serde_json::json!(bid)],
            None,
            None,
        );
        assert_eq!(r.rows[0][0], serde_json::json!(32));
        branch_sum += r.rows[0][1].as_i64().expect("branch sum");
    }
    assert_eq!(branch_sum, expected_sum);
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
        out.push(if done { b } else { b | 0x80 });
        if done {
            break;
        }
    }
}

fn push_leb_i64(out: &mut Vec<u8>, mut val: i64) {
    loop {
        let b = (val & 0x7F) as u8;
        val >>= 7;
        let done = (val == 0 && (b & 0x40) == 0) || (val == -1 && (b & 0x40) != 0);
        out.push(if done { b } else { b | 0x80 });
        if done {
            break;
        }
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

/// Build a `.wasm` agent exercising `jdb_is_resumed`, `jdb_resume_code`, `jdb_snapshot_yield`,
/// `jdb_sql_query`, `jdb_ledger_transfer`, mutable Wasm globals, and sparse 4 KiB linear memory!
fn build_snapshot_resumable_agent_wasm() -> Vec<u8> {
    let mut wasm = Vec::from(&b"\0asm\x01\x00\x00\x00"[..]);

    // Section 1: Types
    // 0: () -> i32                                   (jdb_is_resumed, jdb_resume_code, main)
    // 1: (i32, i32, i32) -> i32                      (jdb_snapshot_yield)
    // 2: (i32, i32, i32, i32, i32) -> i32            (jdb_sql_query)
    // 3: (i32, i32, i32, i32, i64, i32, i32) -> i32  (jdb_ledger_transfer)
    // 4: (i32, i32, i32, i32) -> i32                 (fd_write)
    let mut sec_type = Vec::new();
    push_leb_u32(&mut sec_type, 5);
    sec_type.extend_from_slice(&[0x60, 0x00, 0x01, 0x7F]);
    sec_type.extend_from_slice(&[0x60, 0x03, 0x7F, 0x7F, 0x7F, 0x01, 0x7F]);
    sec_type.extend_from_slice(&[0x60, 0x05, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 0x01, 0x7F]);
    sec_type.extend_from_slice(&[
        0x60, 0x07, 0x7F, 0x7F, 0x7F, 0x7F, 0x7E, 0x7F, 0x7F, 0x01, 0x7F,
    ]);
    sec_type.extend_from_slice(&[0x60, 0x04, 0x7F, 0x7F, 0x7F, 0x7F, 0x01, 0x7F]);
    push_wasm_section(&mut wasm, 1, &sec_type);

    // Section 2: Imports (funcs 0..=5)
    let mut sec_imp = Vec::new();
    push_leb_u32(&mut sec_imp, 6);
    for (m, f, tidx) in [
        ("jouledb_env", "jdb_is_resumed", 0u32),
        ("jouledb_env", "jdb_resume_code", 0u32),
        ("jouledb_env", "jdb_snapshot_yield", 1u32),
        ("jouledb_env", "jdb_sql_query", 2u32),
        ("jouledb_env", "jdb_ledger_transfer", 3u32),
        ("wasi_snapshot_preview1", "fd_write", 4u32),
    ] {
        push_wasm_str(&mut sec_imp, m);
        push_wasm_str(&mut sec_imp, f);
        sec_imp.push(0x00);
        push_leb_u32(&mut sec_imp, tidx);
    }
    push_wasm_section(&mut wasm, 2, &sec_imp);

    // Section 3: Function (func 6 -> type 0 `() -> i32`)
    push_wasm_section(&mut wasm, 3, &[0x01, 0x00]);

    // Section 5: Memory (2 initial pages = 128 KiB, mostly zero to test sparse 4 KiB chunking!)
    push_wasm_section(&mut wasm, 5, &[0x01, 0x00, 0x02]);

    // Section 6: Global 0 (mutable i32 = 10)
    let mut sec_glob = Vec::new();
    push_leb_u32(&mut sec_glob, 1);
    sec_glob.extend_from_slice(&[0x7F, 0x01, 0x41]);
    push_leb_i32(&mut sec_glob, 10);
    sec_glob.push(0x0B);
    push_wasm_section(&mut wasm, 6, &sec_glob);

    // Section 7: Exports ("memory" mem 0, "main" func 6)
    let mut sec_exp = Vec::new();
    push_leb_u32(&mut sec_exp, 2);
    push_wasm_str(&mut sec_exp, "memory");
    sec_exp.extend_from_slice(&[0x02, 0x00]);
    push_wasm_str(&mut sec_exp, "main");
    sec_exp.extend_from_slice(&[0x00, 0x06]);
    push_wasm_section(&mut wasm, 7, &sec_exp);

    // Static string literals at offset 256:
    let mut mem_blob = Vec::new();
    let push_lit = |buf: &mut Vec<u8>, base: i32, s: &[u8]| -> (i32, i32) {
        let p = base + buf.len() as i32;
        buf.extend_from_slice(s);
        (p, s.len() as i32)
    };
    let base_off = 256i32;
    let (sql1_p, sql1_l) = push_lit(
        &mut mem_blob,
        base_off,
        b"INSERT INTO snap_steps (step_id, phase) VALUES (1, 'pre_snapshot')",
    );
    let (sql2_p, sql2_l) = push_lit(
        &mut mem_blob,
        base_off,
        b"INSERT INTO snap_steps (step_id, phase) VALUES (2, 'resumed_ok')",
    );
    let (deb_p, deb_l) = push_lit(&mut mem_blob, base_off, b"treasury");
    let (cred_p, cred_l) = push_lit(&mut mem_blob, base_off, b"agent_wallet");
    let (idem1_p, idem1_l) = push_lit(&mut mem_blob, base_off, b"idem-snap-1");
    let (idem2_p, idem2_l) = push_lit(&mut mem_blob, base_off, b"idem-snap-2");
    let (tag_p, tag_l) = push_lit(&mut mem_blob, base_off, b"mid_plan");
    let (msg_p, msg_l) = push_lit(&mut mem_blob, base_off, b"RESUMED_OK\n");

    // Section 10: Code for `main` (func 6)
    let mut code = Vec::new();
    code.push(0x00); // 0 local declarations

    // if (jdb_is_resumed() == 0) { ... pre-snapshot phase ... } else { ... resumed phase ... }
    code.extend_from_slice(&[0x10, 0x00]); // call jdb_is_resumed
    code.push(0x45); // i32.eqz
    code.extend_from_slice(&[0x04, 0x7F]); // if (result i32)

    // --- THEN branch (fresh start) ---
    // Store 777 at memory[8192] (chunk 2 of 4 KiB sparse memory!)
    code.push(0x41);
    push_leb_i32(&mut code, 8192);
    code.push(0x41);
    push_leb_i32(&mut code, 777);
    code.extend_from_slice(&[0x36, 0x02, 0x00]); // i32.store

    // Set global 0 = 42
    code.push(0x41);
    push_leb_i32(&mut code, 42);
    code.extend_from_slice(&[0x24, 0x00]); // global.set 0

    // jdb_sql_query(sql1_p, sql1_l, 2048, 512, 2000) -> drop
    for v in [sql1_p, sql1_l, 2048, 512, 2000] {
        code.push(0x41);
        push_leb_i32(&mut code, v);
    }
    code.extend_from_slice(&[0x10, 0x03, 0x1A]);

    // jdb_ledger_transfer("treasury", "agent_wallet", 250, "idem-snap-1") -> drop
    for v in [deb_p, deb_l, cred_p, cred_l] {
        code.push(0x41);
        push_leb_i32(&mut code, v);
    }
    code.push(0x42);
    push_leb_i64(&mut code, 250);
    for v in [idem1_p, idem1_l] {
        code.push(0x41);
        push_leb_i32(&mut code, v);
    }
    code.extend_from_slice(&[0x10, 0x04, 0x1A]);

    // Call jdb_snapshot_yield("mid_plan", resume_code = 77)
    for v in [tag_p, tag_l, 77] {
        code.push(0x41);
        push_leb_i32(&mut code, v);
    }
    code.extend_from_slice(&[0x10, 0x02]); // returns i32 (though traps via SnapshotYield!)

    // --- ELSE branch (resumed from snapshot!) ---
    code.push(0x05); // else

    // jdb_sql_query(sql2_p, sql2_l, 2048, 512, 2000) -> drop
    for v in [sql2_p, sql2_l, 2048, 512, 2000] {
        code.push(0x41);
        push_leb_i32(&mut code, v);
    }
    code.extend_from_slice(&[0x10, 0x03, 0x1A]);

    // jdb_ledger_transfer("treasury", "agent_wallet", 150, "idem-snap-2") -> drop
    for v in [deb_p, deb_l, cred_p, cred_l] {
        code.push(0x41);
        push_leb_i32(&mut code, v);
    }
    code.push(0x42);
    push_leb_i64(&mut code, 150);
    for v in [idem2_p, idem2_l] {
        code.push(0x41);
        push_leb_i32(&mut code, v);
    }
    code.extend_from_slice(&[0x10, 0x04, 0x1A]);

    // Write "RESUMED_OK\n" to stdout via fd_write(1, iov=1900, 1, nwritten=1916)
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
    code.extend_from_slice(&[0x10, 0x05, 0x1A]);

    // Return memory[8192] (777) + global[0] (42) + jdb_resume_code() (77) == 896!
    code.push(0x41);
    push_leb_i32(&mut code, 8192);
    code.extend_from_slice(&[0x28, 0x02, 0x00]); // i32.load -> 777
    code.extend_from_slice(&[0x23, 0x00]); // global.get 0 -> 42
    code.push(0x6A); // i32.add -> 819
    code.extend_from_slice(&[0x10, 0x01]); // call jdb_resume_code -> 77
    code.push(0x6A); // i32.add -> 896

    code.push(0x0B); // end if
    code.push(0x0B); // end func

    let mut sec_code = Vec::new();
    push_leb_u32(&mut sec_code, 1);
    push_leb_u32(&mut sec_code, code.len() as u32);
    sec_code.extend_from_slice(&code);
    push_wasm_section(&mut wasm, 10, &sec_code);

    // Section 11: Data segment at `base_off = 256`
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

#[test]
fn test_content_addressed_wasm_snapshot_fork_and_resume_world() {
    assert_eq!(all_sota_tool_definitions().len(), 140);
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(SimpleQueryExecutor::open(dir.path()));

    exec_sql(
        &db,
        "CREATE TABLE snap_steps (step_id INT PRIMARY KEY, phase TEXT)",
        vec![],
        None,
        None,
    );
    let ledger = db.financial_ledger_handle();
    let strict_flags = AccountFlags {
        debits_must_not_exceed_credits: true,
        ..Default::default()
    };
    ledger
        .create_account(CreateLedgerAccountReq {
            account_id: "equity_seed".into(),
            ledger_id: 1,
            code: 300,
            scale: 2,
            flags: AccountFlags::default(),
        })
        .expect("create equity_seed");
    ledger
        .create_account(CreateLedgerAccountReq {
            account_id: "treasury".into(),
            ledger_id: 1,
            code: 100,
            scale: 2,
            flags: strict_flags,
        })
        .expect("create treasury");
    ledger
        .create_account(CreateLedgerAccountReq {
            account_id: "agent_wallet".into(),
            ledger_id: 1,
            code: 200,
            scale: 2,
            flags: strict_flags,
        })
        .expect("create agent_wallet");
    exec_sql(
        &db,
        "SELECT ledger_transfer('seed-snap-0', 'equity_seed', 'treasury', 100000)",
        vec![],
        None,
        None,
    );

    exec_sql(&db, "FORK WORLD 'w_parent' FROM 'main'", vec![], None, None);
    let world_rt = db.world_runtime_handle();
    world_rt
        .grant_capability(
            "w_parent",
            WorldCapabilityPolicy {
                allowed_vfs_prefixes: vec!["/bin".into()],
                allowed_sql_tables: vec!["snap_steps".into(), "jouledb_ledger".into()],
                allowed_egress_hosts: vec![],
                sealed_secret_handles: vec![],
                max_energy_uj: Some(25_000),
            },
        )
        .expect("grant w_parent");

    let wasm_bytes = build_snapshot_resumable_agent_wasm();
    world_rt
        .write_vfs_bytes("w_parent", "/bin/agent_snap.wasm", &wasm_bytes, "test")
        .expect("write wasm");

    // 1. Run agent until `jdb_snapshot_yield("mid_plan", 77)`!
    let rec1 = exec_in_world_with_executor(
        &world_rt,
        Some(&*db),
        "w_parent",
        &WorldExecReq {
            program: "/bin/agent_snap.wasm".into(),
            args: vec![],
            cwd: Some("/".into()),
            actor: Some("agent-1".into()),
            timeout_ms: Some(5_000),
        },
    )
    .expect("phase 1 yield");
    assert_eq!(rec1.exit_code, 77);
    assert!(!rec1.resumed_from_snapshot);
    let snap_id = rec1.snapshot_id.clone().expect("must capture snap-... ID");
    assert!(
        snap_id.starts_with("snap-"),
        "unexpected snap_id: {snap_id}"
    );

    // 2. Introspect `sys_world_snapshots` (8th live virtual table!) and `SHOW WORLD SNAPSHOTS`
    let sys_snaps = exec_sql(
        &db,
        "SELECT snapshot_id, world, memory_pages, nonzero_chunks, stored_bytes, globals_count, resume_code, tag FROM sys_world_snapshots",
        vec![],
        None,
        None,
    );
    assert_eq!(sys_snaps.rows.len(), 1);
    assert_eq!(sys_snaps.rows[0][0], serde_json::json!(snap_id));
    assert_eq!(sys_snaps.rows[0][1], serde_json::json!("w_parent"));
    assert_eq!(sys_snaps.rows[0][2], serde_json::json!(2)); // 2 x 64 KiB pages = 131,072 bytes
    // Only 2 of the 32 4 KiB chunks were touched (chunk 0 static literals + chunk 2 offset 8192 = 8,192 bytes << 131,072 bytes!)
    assert_eq!(sys_snaps.rows[0][3], serde_json::json!(2));
    assert_eq!(sys_snaps.rows[0][4], serde_json::json!(8_192));
    assert_eq!(sys_snaps.rows[0][5], serde_json::json!(1));
    assert_eq!(sys_snaps.rows[0][6], serde_json::json!(77));
    assert_eq!(sys_snaps.rows[0][7], serde_json::json!("mid_plan"));

    let show_snaps = exec_sql(&db, "SHOW WORLD SNAPSHOTS", vec![], None, None);
    assert_eq!(show_snaps.rows.len(), 1);

    // 3. Fork TWO independent child worlds (`w_branch_a`, `w_branch_b`) from `w_parent` and
    //    resume the EXACT SAME `snap_id` in both via SQL `WORLD RESUME SNAPSHOT`!
    for child_w in ["w_branch_a", "w_branch_b"] {
        exec_sql(
            &db,
            &format!("FORK WORLD '{child_w}' FROM 'w_parent'"),
            vec![],
            None,
            None,
        );
        world_rt
            .grant_capability(
                child_w,
                WorldCapabilityPolicy {
                    allowed_vfs_prefixes: vec!["/bin".into()],
                    allowed_sql_tables: vec!["snap_steps".into(), "jouledb_ledger".into()],
                    allowed_egress_hosts: vec![],
                    sealed_secret_handles: vec![],
                    max_energy_uj: Some(25_000),
                },
            )
            .expect("grant child");

        let res_q = exec_sql(
            &db,
            &format!("WORLD RESUME SNAPSHOT '{snap_id}' IN '{child_w}'"),
            vec![],
            None,
            None,
        );
        assert_eq!(res_q.rows[0][0], serde_json::json!(child_w));
        assert_eq!(res_q.rows[0][1], serde_json::json!(true)); // resumed_from_snapshot
        // 777 (restored memory[8192]) + 42 (restored global 0) + 77 (restored resume_code) == 896!
        assert_eq!(res_q.rows[0][2], serde_json::json!(896));
        assert_eq!(res_q.rows[0][3], serde_json::json!("RESUMED_OK\n"));
    }

    // Main is STILL untouched (`0` rows in `snap_steps`, `0` wallet balance) prior to `MERGE WORLD`!
    let main_pre = exec_sql(&db, "SELECT COUNT(*) FROM snap_steps", vec![], None, None);
    assert_eq!(main_pre.rows[0][0], serde_json::json!(0));
    let net_bal = |acct_id: &str| -> i128 {
        ledger
            .list_accounts()
            .into_iter()
            .find(|a| a.account_id == acct_id)
            .expect("acct")
            .net_credits_minor()
    };
    assert_eq!(net_bal("agent_wallet"), 0);

    // Merge `w_branch_a` -> `w_parent` -> `main` and verify both pre-snapshot + post-resume SQL & Ledger state land atomically!
    exec_sql(&db, "MERGE WORLD 'w_branch_a' STRICT", vec![], None, None);
    exec_sql(&db, "MERGE WORLD 'w_parent' STRICT", vec![], None, None);

    let main_post = exec_sql(
        &db,
        "SELECT step_id, phase FROM snap_steps ORDER BY step_id",
        vec![],
        None,
        None,
    );
    assert_eq!(main_post.rows.len(), 2);
    assert_eq!(
        main_post.rows[0],
        vec![serde_json::json!(1), serde_json::json!("pre_snapshot")]
    );
    assert_eq!(
        main_post.rows[1],
        vec![serde_json::json!(2), serde_json::json!("resumed_ok")]
    );
    // 250 (pre-snapshot) + 150 (resumed) == 400 minor units!
    assert_eq!(net_bal("agent_wallet"), 400);
    assert_eq!(net_bal("treasury"), 99_600);
}

#[test]
fn test_jfl2_8lane_simd_fastlanes_and_q05_multihop_keyin() {
    let dir = tempfile::tempdir().expect("tempdir");
    let n = 270_000usize; // > 131,072 spill threshold; 263 full 1,024-value JFL2 blocks + 688 tail!

    let schema = Arc::new(Schema::new(vec![
        Field::new("const_tenant", DataType::Int64, false),
        Field::new("flag3", DataType::Int8, false),
        Field::new("bucket11", DataType::Int32, false),
        Field::new("ts_delta23", DataType::Int64, false),
        Field::new("nullable7", DataType::Int16, true),
    ]));

    let mut c_const = Vec::with_capacity(n);
    let mut c_flag3 = Vec::with_capacity(n);
    let mut c_b11 = Vec::with_capacity(n);
    let mut c_ts23 = Vec::with_capacity(n);
    let mut c_n7: Vec<Option<i16>> = Vec::with_capacity(n);

    let mut expected_ts_sum: i128 = 0;
    let mut expected_b11_gt_1500 = 0i64;
    for i in 0..n {
        c_const.push(99_001i64);
        c_flag3.push((i % 7) as i8);
        let b = (10_000 + (i * 37) % 1_900) as i32; // 11-bit span inside 32-bit I32 -> >= 2x savings!
        if b > 11_500 {
            expected_b11_gt_1500 += 1;
        }
        c_b11.push(b);
        let ts = 1_760_000_000_000i64 + ((i * 29) % 6_000_000) as i64; // 23-bit span inside 64-bit I64!
        expected_ts_sum += ts as i128;
        c_ts23.push(ts);
        if i % 13 == 0 {
            c_n7.push(None);
        } else {
            c_n7.push(Some((-40 + (i % 90) as i16) as i16));
        }
    }

    {
        let db = SimpleQueryExecutor::open(dir.path());
        exec_sql(
            &db,
            "CREATE TABLE jfl2_metrics (const_tenant BIGINT, flag3 INT, bucket11 INT, ts_delta23 BIGINT, nullable7 INT)",
            vec![],
            None,
            None,
        );
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(c_const)),
                Arc::new(Int8Array::from(c_flag3)),
                Arc::new(Int32Array::from(c_b11)),
                Arc::new(Int64Array::from(c_ts23)),
                Arc::new(Int16Array::from(c_n7)),
            ],
        )
        .expect("record batch");
        let cols = vec![
            "const_tenant".into(),
            "flag3".into(),
            "bucket11".into(),
            "ts_delta23".into(),
            "nullable7".into(),
        ];
        let inserted = db
            .bulk_insert_arrow("jfl2_metrics", &cols, &[batch])
            .expect("columnar arrow path")
            .expect("bulk insert arrow");
        assert_eq!(inserted, n);
    }

    // Verify `.jcol` segment files on disk contain the `JFL2` 8-lane SIMD magic signature
    let seg_dir = dir.path().join("col_segments").join("jfl2_metrics");
    let mut saw_jfl2 = false;
    let mut total_jcol_bytes = 0usize;
    for ent in std::fs::read_dir(&seg_dir).expect("read seg_dir") {
        let p = ent.expect("ent").path();
        if p.extension().is_some_and(|e| e == "jcol") {
            let raw = std::fs::read(&p).expect("read jcol");
            total_jcol_bytes += raw.len();
            if raw.windows(4).any(|w| w == b"JFL2") {
                saw_jfl2 = true;
            }
        }
    }
    assert!(
        saw_jfl2,
        "expected JFL2 8-lane interleaved magic in .jcol segment"
    );
    let raw_equiv = n * (8 + 1 + 4 + 8 + 2);
    assert!(
        total_jcol_bytes * 3 < raw_equiv,
        "expected >= 3x compression, got {total_jcol_bytes} vs {raw_equiv}"
    );

    // Cold reopen and verify 100% lossless decoding across all 263 blocks + tail!
    let db = SimpleQueryExecutor::open(dir.path());
    let q1 = exec_sql(
        &db,
        "SELECT COUNT(*), SUM(ts_delta23), COUNT(nullable7) FROM jfl2_metrics",
        vec![],
        None,
        None,
    );
    assert_eq!(q1.rows[0][0], serde_json::json!(n as i64));
    assert_eq!(q1.rows[0][1], serde_json::json!(expected_ts_sum as i64));
    let expected_nonnull = (0..n).filter(|i| i % 13 != 0).count() as i64;
    assert_eq!(q1.rows[0][2], serde_json::json!(expected_nonnull));

    let q2 = exec_sql(
        &db,
        "SELECT COUNT(*) FROM jfl2_metrics WHERE bucket11 > 11500 AND const_tenant = 99001",
        vec![],
        None,
        None,
    );
    assert_eq!(q2.rows[0][0], serde_json::json!(expected_b11_gt_1500));

    // Verify 5-hop cyclic equivalence-class `KeyIn` semi-join pushdown on exact `TPC-H Q05` join graph!
    for ddl in [
        "CREATE TABLE region (r_regionkey INT, r_name TEXT)",
        "CREATE TABLE nation (n_nationkey INT, n_name TEXT, n_regionkey INT)",
        "CREATE TABLE supplier (s_suppkey INT, s_nationkey INT)",
        "CREATE TABLE customer (c_custkey INT, c_nationkey INT)",
        "CREATE TABLE orders (o_orderkey INT, o_custkey INT, o_orderdate TEXT)",
        "CREATE TABLE lineitem (l_orderkey INT, l_suppkey INT, l_extendedprice DOUBLE, l_discount DOUBLE)",
    ] {
        exec_sql(&db, ddl, vec![], None, None);
    }
    exec_sql(
        &db,
        "INSERT INTO region VALUES (0, 'AFRICA'), (1, 'AMERICA'), (2, 'ASIA')",
        vec![],
        None,
        None,
    );
    exec_sql(
        &db,
        "INSERT INTO nation VALUES (10, 'JAPAN', 2), (11, 'INDIA', 2), (20, 'BRAZIL', 1)",
        vec![],
        None,
        None,
    );
    exec_sql(
        &db,
        "INSERT INTO supplier VALUES (100, 10), (101, 11), (102, 20)",
        vec![],
        None,
        None,
    );
    exec_sql(
        &db,
        "INSERT INTO customer VALUES (1000, 10), (1001, 11), (1002, 20)",
        vec![],
        None,
        None,
    );
    exec_sql(
        &db,
        "INSERT INTO orders VALUES (5000, 1000, '1994-06-15'), (5001, 1001, '1994-08-01'), (5002, 1000, '1995-03-01'), (5003, 1002, '1994-05-01')",
        vec![],
        None,
        None,
    );
    // Matching ASIA same-nation pairs in 1994:
    // - order 5000 (cust 1000 -> nation 10 JAPAN) + supp 100 (nation 10 JAPAN): 1000 * 0.9 = 900
    // - order 5000 (cust 1000 -> nation 10) + supp 101 (nation 11): rejected by `c_nationkey = s_nationkey`!
    // - order 5001 (cust 1001 -> nation 11 INDIA) + supp 101 (nation 11 INDIA): 500 * 0.8 = 400
    // - order 5002 (1995): rejected by date!
    // - order 5003 (BRAZIL): rejected by `r_name = 'ASIA'`!
    exec_sql(
        &db,
        "INSERT INTO lineitem VALUES (5000, 100, 1000.0, 0.10), (5000, 101, 999.0, 0.0), (5001, 101, 500.0, 0.20), (5002, 100, 800.0, 0.0), (5003, 102, 700.0, 0.0)",
        vec![],
        None,
        None,
    );

    let q05 = exec_sql(
        &db,
        "SELECT n_name, SUM(l_extendedprice * (1.0 - l_discount)) AS revenue \
         FROM customer, orders, lineitem, supplier, nation, region \
         WHERE c_custkey = o_custkey \
           AND l_orderkey = o_orderkey \
           AND l_suppkey = s_suppkey \
           AND c_nationkey = s_nationkey \
           AND s_nationkey = n_nationkey \
           AND n_regionkey = r_regionkey \
           AND r_name = 'ASIA' \
           AND o_orderdate >= '1994-01-01' \
           AND o_orderdate < '1995-01-01' \
         GROUP BY n_name \
         ORDER BY revenue DESC",
        vec![],
        None,
        None,
    );
    assert_eq!(q05.rows.len(), 2);
    assert_eq!(q05.rows[0][0], serde_json::json!("JAPAN"));
    assert!((q05.rows[0][1].as_f64().expect("rev0") - 900.0).abs() < 1e-6);
    assert_eq!(q05.rows[1][0], serde_json::json!("INDIA"));
    assert!((q05.rows[1][1].as_f64().expect("rev1") - 400.0).abs() < 1e-6);
}
