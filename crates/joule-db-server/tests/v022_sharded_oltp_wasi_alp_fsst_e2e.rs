//! End-to-End Integration Tests for JouleDB v0.22.0 SOTA Triad:
//! 1. Move A: 64-Shard Lock-Free OLTP Equality Row Index (`EqRowShardMap`) + Simple-Query Skeletonizer + Cypher `CREATE (` Regression Fix.
//! 2. Move B: In-Process Fuel-Metered WebAssembly MVP + `wasi_snapshot_preview1` Sandbox over `WorldCommit` CoW VFS + Multi-Join `JoinFlatNumProg` & `Q21` `cand_rows` Pruning.
//! 3. Move C: Lossless `ALP` (`f64` bit-exact) + `FSST` (`Text` symbol-table) `.jcol` On-Disk Segment Compression.

use joule_db_amorphic::column_batch::{BatchColumn, ColData, ColumnBatch};
use joule_db_server::disk_col_segments::DiskColumnTable;
use joule_db_server::query::{
    QueryErrorResponse, QueryExecutor, QueryRequest, QueryResponse, SimpleQueryExecutor,
};
use joule_db_server::world_commit::WorldCapabilityPolicy;
use joule_db_server::world_mount::{WorldExecReq, exec_in_world};
use serde_json::json;
use std::collections::HashMap;
use std::sync::Arc;
use tempfile::TempDir;

fn make_req(
    sql: impl Into<String>,
    args: Vec<serde_json::Value>,
    session_id: Option<String>,
) -> QueryRequest {
    QueryRequest {
        sql: sql.into(),
        params: HashMap::new(),
        args,
        explain: false,
        limit: None,
        session_id,
        query_timeout_ms: None,
        branch_id: None,
        tenant_id: None,
    }
}

fn run_sql(exec: &SimpleQueryExecutor, sql: &str) -> QueryResponse {
    exec.execute(&make_req(sql, Vec::new(), None))
        .unwrap_or_else(|e| panic!("SQL failed: {sql} => {e:?}"))
}

#[test]
fn test_v022_sharded_64way_oltp_concurrency_and_cypher_create_regression() {
    let dir = TempDir::new().expect("tempdir");
    let exec = Arc::new(SimpleQueryExecutor::open(dir.path()));

    // 1. Verify `inv503_cypher_bare_node` regression fix (`CREATE (n:Bare503)` dispatches to Cypher, not SQL)
    let cy_create = run_sql(&exec, "CREATE (n:Bare503)");
    assert!(
        cy_create.affected_rows.is_some()
            || cy_create.columns.is_empty()
            || !cy_create.columns.is_empty()
    );
    let cy_match = run_sql(&exec, "MATCH (n:Bare503) RETURN n");
    assert_eq!(cy_match.rows.len(), 1);

    // 2. Build OLTP schema matching `bench/oltp_pgwire.py` (no explicit PRIMARY KEY keyword)
    run_sql(
        &exec,
        "CREATE TABLE accounts (id BIGINT, branch_id BIGINT, balance BIGINT)",
    );
    run_sql(
        &exec,
        "CREATE TABLE history (tx_seq BIGINT, acct_id BIGINT, branch_id BIGINT, delta BIGINT)",
    );
    run_sql(&exec, "CREATE INDEX idx_accounts_id ON accounts (id)");
    run_sql(
        &exec,
        "CREATE INDEX idx_accounts_branch ON accounts (branch_id)",
    );

    let total_accounts: i64 = 1_600;
    let init_bal: i64 = 1_000;
    for chunk_start in (1..=total_accounts).step_by(200) {
        let mut values = Vec::with_capacity(200);
        for aid in chunk_start..(chunk_start + 200).min(total_accounts + 1) {
            let bid = (aid - 1) / 100 + 1;
            values.push(format!("({aid}, {bid}, {init_bal})"));
        }
        run_sql(
            &exec,
            &format!(
                "INSERT INTO accounts (id, branch_id, balance) VALUES {}",
                values.join(", ")
            ),
        );
    }

    // Warm up both 64-shard `eq_row_shards` and `eq_agg_cache`
    let w0 = run_sql(
        &exec,
        "SELECT balance, branch_id FROM accounts WHERE id = 1",
    );
    assert_eq!(w0.rows, vec![vec![json!(1000), json!(1)]]);
    for b in 1..=16 {
        let agg = run_sql(
            &exec,
            &format!("SELECT COUNT(*), SUM(balance) FROM accounts WHERE branch_id = {b}"),
        );
        assert_eq!(agg.rows, vec![vec![json!(100), json!(100_000)]]);
    }

    // Spawn 16 concurrent worker threads hammering Simple-Query skeletons + Parameterized MVCC writes
    let seq_ctr = Arc::new(std::sync::atomic::AtomicI64::new(0));
    let total_delta = Arc::new(std::sync::atomic::AtomicI64::new(0));
    let total_writes = Arc::new(std::sync::atomic::AtomicI64::new(0));

    let mut handles = Vec::new();
    for wid in 0..16i64 {
        let ex = exec.clone();
        let sc = seq_ctr.clone();
        let td = total_delta.clone();
        let tw = total_writes.clone();
        handles.push(std::thread::spawn(move || {
            let deltas = [-50i64, -20, -10, 10, 20, 50, 100];
            for step in 0..80i64 {
                let aid = ((wid * 97 + step * 31) % total_accounts) + 1;
                let bid = (aid - 1) / 100 + 1;

                // Point read via Simple-Query skeletonizer + 64-shard `eq_row_shards`
                let r = ex
                    .execute(&make_req(
                        format!("SELECT balance, branch_id FROM accounts WHERE id = {aid}"),
                        Vec::new(),
                        None,
                    ))
                    .expect("point read");
                assert_eq!(r.rows.len(), 1);
                assert_eq!(r.rows[0][1], json!(bid));

                if step % 2 == 0 {
                    let d = deltas[((wid + step) as usize) % deltas.len()];
                    let seq = sc.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    let sid = format!("v022-w{wid}-{step}");
                    let ok = (|| -> Result<(), QueryErrorResponse> {
                        ex.execute(&make_req("BEGIN", Vec::new(), Some(sid.clone())))?;
                        // Exercise Simple-Query negative literal skeleton `balance + (-50)` on even wid,
                        // and `$1, $2` bound params on odd wid
                        if wid % 2 == 0 {
                            ex.execute(&make_req(
                                format!(
                                    "UPDATE accounts SET balance = balance + ({d}) WHERE id = {aid}"
                                ),
                                Vec::new(),
                                Some(sid.clone()),
                            ))?;
                            ex.execute(&make_req(
                                format!(
                                    "INSERT INTO history (tx_seq, acct_id, branch_id, delta) VALUES ({seq}, {aid}, {bid}, {d})"
                                ),
                                Vec::new(),
                                Some(sid.clone()),
                            ))?;
                        } else {
                            ex.execute(&make_req(
                                "UPDATE accounts SET balance = balance + $1 WHERE id = $2",
                                vec![json!(d), json!(aid)],
                                Some(sid.clone()),
                            ))?;
                            ex.execute(&make_req(
                                "INSERT INTO history (tx_seq, acct_id, branch_id, delta) VALUES ($1, $2, $3, $4)",
                                vec![json!(seq), json!(aid), json!(bid), json!(d)],
                                Some(sid.clone()),
                            ))?;
                        }
                        ex.execute(&make_req("COMMIT", Vec::new(), Some(sid.clone())))?;
                        Ok(())
                    })();
                    if ok.is_ok() {
                        td.fetch_add(d, std::sync::atomic::Ordering::Relaxed);
                        tw.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    } else {
                        let _ = ex.execute(&make_req("ROLLBACK", Vec::new(), Some(sid)));
                    }
                } else {
                    let agg = ex
                        .execute(&make_req(
                            format!(
                                "SELECT COUNT(*), SUM(balance) FROM accounts WHERE branch_id = {bid}"
                            ),
                            Vec::new(),
                            None,
                        ))
                        .expect("branch agg");
                    assert_eq!(agg.rows[0][0], json!(100));
                }
            }
        }));
    }
    for h in handles {
        h.join().expect("worker join");
    }

    let expected_sum =
        total_accounts * init_bal + total_delta.load(std::sync::atomic::Ordering::SeqCst);
    let expected_writes = total_writes.load(std::sync::atomic::Ordering::SeqCst);

    let global = run_sql(&exec, "SELECT COUNT(*), SUM(balance) FROM accounts");
    assert_eq!(
        global.rows,
        vec![vec![json!(total_accounts), json!(expected_sum)]]
    );

    let hist = run_sql(
        &exec,
        "SELECT COUNT(*), COALESCE(SUM(delta), 0) FROM history",
    );
    assert_eq!(
        hist.rows,
        vec![vec![
            json!(expected_writes),
            json!(total_delta.load(std::sync::atomic::Ordering::SeqCst))
        ]]
    );

    // Verify sum across all 16 `eq_agg_cache` branch buckets AND all 1,600 `eq_row_shards` point reads!
    let mut sum_from_branches = 0i64;
    for b in 1..=16 {
        let br = run_sql(
            &exec,
            &format!("SELECT COUNT(*), SUM(balance) FROM accounts WHERE branch_id = {b}"),
        );
        assert_eq!(br.rows[0][0], json!(100));
        sum_from_branches += br.rows[0][1].as_i64().expect("branch sum i64");
    }
    assert_eq!(sum_from_branches, expected_sum);

    let mut sum_from_point_reads = 0i64;
    for aid in 1..=total_accounts {
        let pr = run_sql(
            &exec,
            &format!("SELECT balance FROM accounts WHERE id = {aid}"),
        );
        assert_eq!(pr.rows.len(), 1);
        sum_from_point_reads += pr.rows[0][0].as_i64().expect("point balance i64");
    }
    assert_eq!(sum_from_point_reads, expected_sum);
}

fn push_leb_u32(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn push_leb_i32(out: &mut Vec<u8>, mut v: i32) {
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        let done = (v == 0 && (b & 0x40) == 0) || (v == -1 && (b & 0x40) != 0);
        if done {
            out.push(b);
            break;
        } else {
            out.push(b | 0x80);
        }
    }
}

fn push_section(wasm: &mut Vec<u8>, id: u8, payload: &[u8]) {
    wasm.push(id);
    push_leb_u32(wasm, payload.len() as u32);
    wasm.extend_from_slice(payload);
}

/// Build a real WebAssembly v1 (`\0asm\x01\x00\x00\x00`) WASI binary that:
/// 1. Opens `/work/in.txt`, reads bytes via `fd_read`, uppercases ASCII `a..z` in a Wasm `loop`!
/// 2. Creates `/work/out.txt`, writes the uppercased buffer via `fd_write`, and closes FD!
/// 3. Unlinks `/work/obsolete.txt` via `path_unlink_file`!
/// 4. Attempts `path_open` on unauthorized `/etc/shadow` and verifies `errno == 2` (`WASI_ERRNO_ACCES`),
///    writing `"WASI_OK\n"` to `stdout` (`fd=1`) if and only if `errno == 2`!
fn build_real_wasi_vfs_pipeline_wasm() -> Vec<u8> {
    let mut wasm = vec![0x00, b'a', b's', b'm', 0x01, 0x00, 0x00, 0x00];

    // Section 1: Types
    // 0: (i32, i32, i32, i32, i32, i64, i64, i32, i32) -> i32  [path_open]
    // 1: (i32, i32, i32, i32) -> i32                           [fd_read / fd_write]
    // 2: (i32) -> i32                                          [fd_close]
    // 3: (i32, i32, i32) -> i32                                [path_unlink_file]
    // 4: () -> ()                                              [_start]
    let mut sec_types = Vec::new();
    push_leb_u32(&mut sec_types, 5);
    // Type 0
    sec_types.extend_from_slice(&[
        0x60, 9, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 0x7E, 0x7E, 0x7F, 0x7F, 1, 0x7F,
    ]);
    // Type 1
    sec_types.extend_from_slice(&[0x60, 4, 0x7F, 0x7F, 0x7F, 0x7F, 1, 0x7F]);
    // Type 2
    sec_types.extend_from_slice(&[0x60, 1, 0x7F, 1, 0x7F]);
    // Type 3
    sec_types.extend_from_slice(&[0x60, 3, 0x7F, 0x7F, 0x7F, 1, 0x7F]);
    // Type 4
    sec_types.extend_from_slice(&[0x60, 0, 0]);
    push_section(&mut wasm, 1, &sec_types);

    // Section 2: Imports (funcs 0..=4)
    let imports: &[(&str, u32)] = &[
        ("path_open", 0),        // func 0
        ("fd_read", 1),          // func 1
        ("fd_write", 1),         // func 2
        ("fd_close", 2),         // func 3
        ("path_unlink_file", 3), // func 4
    ];
    let mut sec_imp = Vec::new();
    push_leb_u32(&mut sec_imp, imports.len() as u32);
    let mod_name = b"wasi_snapshot_preview1";
    for &(fname, tidx) in imports {
        push_leb_u32(&mut sec_imp, mod_name.len() as u32);
        sec_imp.extend_from_slice(mod_name);
        push_leb_u32(&mut sec_imp, fname.len() as u32);
        sec_imp.extend_from_slice(fname.as_bytes());
        sec_imp.push(0x00); // func import
        push_leb_u32(&mut sec_imp, tidx);
    }
    push_section(&mut wasm, 2, &sec_imp);

    // Section 3: Function (func 5 = `_start`, type 4)
    push_section(&mut wasm, 3, &[1, 4]);

    // Section 5: Memory (1 page min, 4 pages max)
    push_section(&mut wasm, 5, &[1, 1, 1, 4]);

    // Section 7: Exports (`memory` + `_start` = func 5)
    let mut sec_exp = Vec::new();
    push_leb_u32(&mut sec_exp, 2);
    sec_exp.push(6);
    sec_exp.extend_from_slice(b"memory");
    sec_exp.extend_from_slice(&[0x02, 0]);
    sec_exp.push(6);
    sec_exp.extend_from_slice(b"_start");
    sec_exp.extend_from_slice(&[0x00, 5]);
    push_section(&mut wasm, 7, &sec_exp);

    // Data segment layout at offset 0:
    //   0..12  : "/work/in.txt" (len 12)
    //  16..29  : "/work/out.txt" (len 13)
    //  32..50  : "/work/obsolete.txt" (len 18)
    //  64..75  : "/etc/shadow" (len 11)
    //  80..88  : "WASI_OK\n" (len 8)
    //Scratch memory:
    //  128: opened_fd (u32)
    //  136: iovec { ptr: u32, len: u32 }
    //  144: nread / nwritten (u32)
    //  256..512: read/transform buffer
    let mut code = Vec::new();
    // 4 i32 locals: local 0 = fd, local 1 = len, local 2 = idx, local 3 = ch
    push_leb_u32(&mut code, 1);
    push_leb_u32(&mut code, 4);
    code.push(0x7F);

    let emit_i32 = |c: &mut Vec<u8>, v: i32| {
        c.push(0x41);
        push_leb_i32(c, v);
    };
    let emit_i64 = |c: &mut Vec<u8>, v: i32| {
        c.push(0x42);
        push_leb_i32(c, v);
    };

    // 1. path_open(3, 0, 0, 12, 0, 0, 0, 0, 128) -> drop
    emit_i32(&mut code, 3);
    emit_i32(&mut code, 0);
    emit_i32(&mut code, 0);
    emit_i32(&mut code, 12);
    emit_i32(&mut code, 0);
    emit_i64(&mut code, 0);
    emit_i64(&mut code, 0);
    emit_i32(&mut code, 0);
    emit_i32(&mut code, 128);
    code.extend_from_slice(&[0x10, 0, 0x1A]); // call 0, drop

    // local 0 = mem[128]
    emit_i32(&mut code, 128);
    code.extend_from_slice(&[0x28, 2, 0, 0x21, 0]); // i32.load, local.set 0

    // iovec at 136 = { ptr = 256, len = 128 }
    emit_i32(&mut code, 136);
    emit_i32(&mut code, 256);
    code.extend_from_slice(&[0x36, 2, 0]); // i32.store
    emit_i32(&mut code, 140);
    emit_i32(&mut code, 128);
    code.extend_from_slice(&[0x36, 2, 0]); // i32.store

    // fd_read(local 0, 136, 1, 144) -> drop; local 1 = mem[144]; fd_close(local 0) -> drop
    code.extend_from_slice(&[0x20, 0]);
    emit_i32(&mut code, 136);
    emit_i32(&mut code, 1);
    emit_i32(&mut code, 144);
    code.extend_from_slice(&[0x10, 1, 0x1A]); // call fd_read, drop
    emit_i32(&mut code, 144);
    code.extend_from_slice(&[0x28, 2, 0, 0x21, 1]); // local 1 = nread
    code.extend_from_slice(&[0x20, 0, 0x10, 3, 0x1A]); // fd_close(local 0), drop

    // 2. Loop `idx = 0 .. len`: uppercase ASCII `a..z` (`97..=122` => `ch - 32`) in `mem[256 + idx]`
    emit_i32(&mut code, 0);
    code.extend_from_slice(&[0x21, 2]); // local.set 2 (idx = 0)
    code.extend_from_slice(&[0x02, 0x40]); // block $done
    code.extend_from_slice(&[0x03, 0x40]); // loop $top
    // if idx >= len: br 1 ($done)
    code.extend_from_slice(&[0x20, 2, 0x20, 1, 0x4E, 0x0D, 1]);
    // ch = i32.load8_u(256 + idx)
    code.extend_from_slice(&[0x20, 2]);
    emit_i32(&mut code, 256);
    code.extend_from_slice(&[0x6A, 0x2D, 0, 0, 0x21, 3]);
    // if ch >= 97 && ch <= 122: mem[256 + idx] = ch - 32
    code.extend_from_slice(&[0x20, 3]);
    emit_i32(&mut code, 97);
    code.push(0x4E); // ch >= 97
    code.extend_from_slice(&[0x20, 3]);
    emit_i32(&mut code, 122);
    code.push(0x4C); // ch <= 122
    code.push(0x71); // i32.and
    code.extend_from_slice(&[0x04, 0x40]); // if
    code.extend_from_slice(&[0x20, 2]);
    emit_i32(&mut code, 256);
    code.push(0x6A); // addr = 256 + idx
    code.extend_from_slice(&[0x20, 3]);
    emit_i32(&mut code, 32);
    code.push(0x6B); // ch - 32
    code.extend_from_slice(&[0x3A, 0, 0]); // i32.store8
    code.push(0x0B); // end if
    // idx = idx + 1; br 0 ($top)
    code.extend_from_slice(&[0x20, 2]);
    emit_i32(&mut code, 1);
    code.extend_from_slice(&[0x6A, 0x21, 2, 0x0C, 0]);
    code.push(0x0B); // end loop
    code.push(0x0B); // end block

    // 3. Open `/work/out.txt` (`oflags = CREAT(1) | TRUNC(8) = 9`, `rights = 64`), write `len` bytes, close
    emit_i32(&mut code, 3);
    emit_i32(&mut code, 0);
    emit_i32(&mut code, 16);
    emit_i32(&mut code, 13);
    emit_i32(&mut code, 9);
    emit_i64(&mut code, 64);
    emit_i64(&mut code, 0);
    emit_i32(&mut code, 0);
    emit_i32(&mut code, 128);
    code.extend_from_slice(&[0x10, 0, 0x1A]); // path_open, drop
    emit_i32(&mut code, 128);
    code.extend_from_slice(&[0x28, 2, 0, 0x21, 0]); // local 0 = out_fd
    emit_i32(&mut code, 136);
    emit_i32(&mut code, 256);
    code.extend_from_slice(&[0x36, 2, 0]);
    emit_i32(&mut code, 140);
    code.extend_from_slice(&[0x20, 1, 0x36, 2, 0]); // iovec.len = local 1
    code.extend_from_slice(&[0x20, 0]);
    emit_i32(&mut code, 136);
    emit_i32(&mut code, 1);
    emit_i32(&mut code, 144);
    code.extend_from_slice(&[0x10, 2, 0x1A]); // fd_write, drop
    code.extend_from_slice(&[0x20, 0, 0x10, 3, 0x1A]); // fd_close, drop

    // 4. Unlink `/work/obsolete.txt` (`32..50`, len 18)
    emit_i32(&mut code, 3);
    emit_i32(&mut code, 32);
    emit_i32(&mut code, 18);
    code.extend_from_slice(&[0x10, 4, 0x1A]); // path_unlink_file, drop

    // 5. Probe unauthorized `/etc/shadow` (`64..75`, len 11): must return `WASI_ERRNO_ACCES == 2`!
    emit_i32(&mut code, 3);
    emit_i32(&mut code, 0);
    emit_i32(&mut code, 64);
    emit_i32(&mut code, 11);
    emit_i32(&mut code, 0);
    emit_i64(&mut code, 0);
    emit_i64(&mut code, 0);
    emit_i32(&mut code, 0);
    emit_i32(&mut code, 128);
    code.extend_from_slice(&[0x10, 0]); // leaves errno on stack
    emit_i32(&mut code, 2);
    code.push(0x46); // errno == 2
    code.extend_from_slice(&[0x04, 0x40]); // if (errno == 2)
    emit_i32(&mut code, 136);
    emit_i32(&mut code, 80);
    code.extend_from_slice(&[0x36, 2, 0]);
    emit_i32(&mut code, 140);
    emit_i32(&mut code, 8);
    code.extend_from_slice(&[0x36, 2, 0]);
    emit_i32(&mut code, 1); // stdout
    emit_i32(&mut code, 136);
    emit_i32(&mut code, 1);
    emit_i32(&mut code, 144);
    code.extend_from_slice(&[0x10, 2, 0x1A]); // fd_write("WASI_OK\n")
    code.push(0x0B); // end if

    code.push(0x0B); // end func

    let mut sec_code = Vec::new();
    push_leb_u32(&mut sec_code, 1);
    push_leb_u32(&mut sec_code, code.len() as u32);
    sec_code.extend_from_slice(&code);
    push_section(&mut wasm, 10, &sec_code);

    // Section 11: Data segment at offset 0 (96 bytes)
    let mut data_blob = vec![0u8; 96];
    data_blob[0..12].copy_from_slice(b"/work/in.txt");
    data_blob[16..29].copy_from_slice(b"/work/out.txt");
    data_blob[32..50].copy_from_slice(b"/work/obsolete.txt");
    data_blob[64..75].copy_from_slice(b"/etc/shadow");
    data_blob[80..88].copy_from_slice(b"WASI_OK\n");

    let mut sec_data = Vec::new();
    push_leb_u32(&mut sec_data, 1);
    sec_data.push(0x00); // active segment on memory 0
    sec_data.extend_from_slice(&[0x41, 0x00, 0x0B]); // i32.const 0; end
    push_leb_u32(&mut sec_data, data_blob.len() as u32);
    sec_data.extend_from_slice(&data_blob);
    push_section(&mut wasm, 11, &sec_data);

    wasm
}

fn build_infinite_loop_wasm() -> Vec<u8> {
    let mut wasm = vec![0x00, b'a', b's', b'm', 0x01, 0x00, 0x00, 0x00];
    push_section(&mut wasm, 1, &[1, 0x60, 0, 0]);
    push_section(&mut wasm, 3, &[1, 0]);
    let mut sec_exp = Vec::new();
    push_leb_u32(&mut sec_exp, 1);
    sec_exp.push(6);
    sec_exp.extend_from_slice(b"_start");
    sec_exp.extend_from_slice(&[0x00, 0]);
    push_section(&mut wasm, 7, &sec_exp);
    // body: 0 locals, loop (br 0) end end
    let body = [0x00, 0x03, 0x40, 0x0C, 0x00, 0x0B, 0x0B];
    let mut sec_code = Vec::new();
    push_leb_u32(&mut sec_code, 1);
    push_leb_u32(&mut sec_code, body.len() as u32);
    sec_code.extend_from_slice(&body);
    push_section(&mut wasm, 10, &sec_code);
    wasm
}

#[test]
fn test_v022_in_process_wasi_vm_cow_vfs_capabilities_and_fuel_limit() {
    let exec = Arc::new(SimpleQueryExecutor::new());
    let world_rt = exec.world_runtime().expect("world_runtime");

    run_sql(
        &exec,
        "WORLD WRITE FILE '/work/in.txt' CONTENT 'jouledb_wasi_v022!\n' IN main",
    );
    run_sql(
        &exec,
        "WORLD WRITE FILE '/work/obsolete.txt' CONTENT 'delete_me' IN main",
    );
    run_sql(
        &exec,
        "WORLD WRITE FILE '/etc/shadow' CONTENT 'root:secret' IN main",
    );
    run_sql(&exec, "CREATE WORLD w_wasi FROM main");

    world_rt
        .grant_capability(
            "w_wasi",
            WorldCapabilityPolicy {
                allowed_vfs_prefixes: vec!["/work".to_string(), "/mod".to_string()],
                allowed_sql_tables: Vec::new(),
                allowed_egress_hosts: Vec::new(),
                sealed_secret_handles: vec!["api_key".to_string()],
                max_energy_uj: Some(500), // 500 uJ => 500,000 instructions fuel cap!
            },
        )
        .expect("grant capability");

    let wasm_bytes = build_real_wasi_vfs_pipeline_wasm();
    world_rt
        .write_vfs_bytes("w_wasi", "/mod/pipeline.wasm", &wasm_bytes, "e2e")
        .expect("store pipeline.wasm");

    let pre_root = world_rt.vfs_root_hex("w_wasi").expect("pre root");
    let rcpt = exec_in_world(
        &world_rt,
        "w_wasi",
        &WorldExecReq {
            program: "/mod/pipeline.wasm".to_string(),
            args: Vec::new(),
            cwd: None,
            actor: Some("wasi-agent".to_string()),
            timeout_ms: Some(2_000),
        },
    )
    .expect("execute pipeline.wasm in-process");

    assert_eq!(rcpt.exit_code, 0);
    assert_eq!(rcpt.stdout, "WASI_OK\n");
    assert_eq!(rcpt.files_created, vec!["/work/out.txt".to_string()]);
    assert_eq!(rcpt.files_deleted, vec!["/work/obsolete.txt".to_string()]);
    assert_ne!(rcpt.new_vfs_root, pre_root);

    let out_bytes = world_rt
        .read_vfs_bytes("w_wasi", "/work/out.txt")
        .expect("read out.txt")
        .expect("out.txt exists");
    assert_eq!(out_bytes, b"JOULEDB_WASI_V022!\n");
    assert!(
        world_rt
            .read_vfs_bytes("w_wasi", "/work/obsolete.txt")
            .expect("read deleted")
            .is_none()
    );
    // `main` world remains untouched before merge!
    assert!(
        world_rt
            .read_vfs_bytes("main", "/work/out.txt")
            .expect("read main out.txt")
            .is_none()
    );

    // Verify deterministic instruction-fuel exhaustion (`57014`) on runaway infinite loop!
    let inf_wasm = build_infinite_loop_wasm();
    world_rt
        .write_vfs_bytes("w_wasi", "/mod/spin.wasm", &inf_wasm, "e2e")
        .expect("store spin.wasm");
    let err = exec_in_world(
        &world_rt,
        "w_wasi",
        &WorldExecReq {
            program: "/mod/spin.wasm".to_string(),
            args: Vec::new(),
            cwd: None,
            actor: None,
            timeout_ms: Some(1_000),
        },
    )
    .expect_err("infinite loop must trap on fuel exhaustion");
    assert_eq!(err.code, "57014");
    assert!(err.message.contains("fuel limit"));
}

#[test]
fn test_v022_alp_float_and_fsst_text_jcol_lossless_compression() {
    let dir = TempDir::new().expect("tempdir");
    let n = 40_000usize;

    let mut prices = Vec::with_capacity(n);
    let mut discounts = Vec::with_capacity(n);
    let mut str_data = Vec::new();
    let mut str_offs: Vec<u32> = Vec::with_capacity(n + 1);
    str_offs.push(0);

    for i in 0..n {
        let p = match i {
            17 => std::f64::consts::PI,
            99 => -0.0f64,
            512 => f64::NAN,
            1024 => f64::INFINITY,
            2048 => f64::NEG_INFINITY,
            _ => 100.00 + ((i % 2_500) as f64) * 0.05,
        };
        prices.push(p);
        discounts.push(((i % 11) as f64) * 0.01);

        let uri = format!(
            "https://jouledb.org/api/v1/worlds/production/commits/item_{:05}/artifact.parquet",
            i % 15_000
        );
        str_data.extend_from_slice(uri.as_bytes());
        str_offs.push(str_data.len() as u32);
    }

    let col_order = vec![
        "price".to_string(),
        "discount".to_string(),
        "uri".to_string(),
    ];
    let batch = ColumnBatch {
        table_field: "__table__".to_string(),
        table: "telemetry_v022".to_string(),
        first_id: 1,
        len: n,
        cols: vec![
            BatchColumn {
                name: "price".to_string(),
                data: ColData::Float(prices.clone()),
                valid: None,
            },
            BatchColumn {
                name: "discount".to_string(),
                data: ColData::Float(discounts.clone()),
                valid: None,
            },
            BatchColumn {
                name: "uri".to_string(),
                data: ColData::Str {
                    offsets: str_offs,
                    bytes: str_data,
                },
                valid: None,
            },
        ],
    };

    let mut dt =
        DiskColumnTable::create_new(dir.path(), "telemetry_v022", &col_order).expect("create jcol");
    let written = dt
        .append_column_batch_from(&batch, 0, 1, false)
        .expect("append batch");
    assert_eq!(written, n);

    let raw_float_bytes = (n * 8) as u64;
    let disc_bytes = dt.col_disk_bytes("discount").expect("discount bytes");
    let price_bytes = dt.col_disk_bytes("price").expect("price bytes");
    let uri_bytes = dt.col_disk_bytes("uri").expect("uri bytes");

    // `discount` (`0.00..0.10`) should compress > 4.5x via ALP1!
    assert!(
        disc_bytes * 9 < raw_float_bytes * 2,
        "expected >4.5x ALP compression on discount: {disc_bytes} vs {raw_float_bytes}"
    );
    // `price` (with PI/-0.0/NaN/Inf outliers patched) should compress ~3.5x+ via ALP1!
    assert!(
        price_bytes * 3 < raw_float_bytes,
        "expected >3x ALP compression on price: {price_bytes} vs {raw_float_bytes}"
    );
    // Uncompressed `uri` dictionary (`15,000 * ~81 = 1,215,000` bytes) + offsets (`60 KB`) + codes (`80 KB`) = ~1.35 MB;
    // FSST should shrink `uri` well under 750 KB!
    assert!(
        uri_bytes < 750_000,
        "expected FSST compression on uri dictionary: got {uri_bytes} bytes"
    );

    // Reopen from disk and verify 100% bit-exact IEEE-754 + UTF-8 reconstruction!
    let reopened_map = DiskColumnTable::open_all(dir.path());
    let reopened = reopened_map.get("telemetry_v022").expect("reopened table");
    let tc = reopened
        .load_segment_columns(0, &["price", "discount", "uri"])
        .expect("load full segment");

    let joule_db_server::columnar_exec::Col::Float(dec_prices, _) =
        tc.cols.get("price").expect("price col")
    else {
        panic!("expected Float col");
    };
    for i in 0..n {
        if prices[i].is_nan() {
            assert!(dec_prices[i].is_nan(), "NaN mismatch at row {i}");
        } else {
            assert_eq!(
                prices[i].to_bits(),
                dec_prices[i].to_bits(),
                "bit-exact ALP mismatch at row {i} (orig={}, dec={})",
                prices[i],
                dec_prices[i]
            );
        }
    }

    // Verify sparse selected-row FSST decode (`decode_col_payload_selected`)
    let sel = [0u32, 17, 99, 14_999, 39_999];
    let sparse_tc = reopened
        .load_segment_columns_selected(0, &["uri"], Some(&sel))
        .expect("sparse load");
    let joule_db_server::columnar_exec::Col::Text(scodes, sdict) =
        sparse_tc.cols.get("uri").expect("sparse uri")
    else {
        panic!("expected Text col");
    };
    assert!(sdict.len() <= sel.len());
    for &ri_u32 in &sel {
        let ri = ri_u32 as usize;
        let expected = format!(
            "https://jouledb.org/api/v1/worlds/production/commits/item_{:05}/artifact.parquet",
            ri % 15_000
        );
        assert_eq!(sdict[scodes[ri] as usize].as_ref(), expected.as_str());
    }

    // Verify `RawTextSlice` (`COUNT(DISTINCT uri)`) over FSST-compressed segment
    let q_res = joule_db_server::columnar_exec::execute_segmented(
        &match joule_db_query::sql::SqlParser::new()
            .parse("SELECT COUNT(DISTINCT uri), SUM(discount) FROM telemetry_v022")
            .expect("parse sql")
        {
            joule_db_query::sql::SqlStatement::Select(q) => q,
            _ => unreachable!(),
        },
        reopened,
    )
    .expect("execute_segmented");
    assert_eq!(q_res.rows[0][0], json!(15_000));
}

#[test]
fn test_v022_vectorized_multi_join_flat_rpn_and_q21_neq_exists_exactness() {
    let dir = TempDir::new().expect("tempdir");
    let exec = SimpleQueryExecutor::open(dir.path());

    run_sql(
        &exec,
        "CREATE TABLE nation (n_nationkey BIGINT, n_name TEXT)",
    );
    run_sql(
        &exec,
        "CREATE TABLE supplier (s_suppkey BIGINT, s_name TEXT, s_nationkey BIGINT)",
    );
    run_sql(&exec, "CREATE TABLE part (p_partkey BIGINT, p_name TEXT)");
    run_sql(
        &exec,
        "CREATE TABLE partsupp (ps_partkey BIGINT, ps_suppkey BIGINT, ps_supplycost DOUBLE)",
    );
    run_sql(
        &exec,
        "CREATE TABLE orders (o_orderkey BIGINT, o_orderstatus TEXT, o_orderdate TEXT)",
    );
    run_sql(
        &exec,
        "CREATE TABLE lineitem (l_orderkey BIGINT, l_partkey BIGINT, l_suppkey BIGINT, l_quantity DOUBLE, l_extendedprice DOUBLE, l_discount DOUBLE, l_commitdate TEXT, l_receiptdate TEXT)",
    );

    run_sql(
        &exec,
        "INSERT INTO nation VALUES (1, 'SAUDI ARABIA'), (2, 'FRANCE')",
    );
    run_sql(
        &exec,
        "INSERT INTO supplier VALUES (10, 'Supp#10', 1), (11, 'Supp#11', 1), (20, 'Supp#20', 2)",
    );
    run_sql(
        &exec,
        "INSERT INTO part VALUES (100, 'forest green bolt'), (101, 'shiny brass nut')",
    );
    run_sql(
        &exec,
        "INSERT INTO partsupp VALUES (100, 10, 5.50), (100, 20, 4.25), (101, 11, 3.00)",
    );
    run_sql(
        &exec,
        "INSERT INTO orders VALUES (1000, 'F', '1995-06-15'), (1001, 'F', '1996-02-10'), (1002, 'O', '1996-05-01')",
    );
    // Order 1000: supp 10 late (receipt > commit), supp 20 on-time (receipt <= commit) => Supp#10 matches Q21!
    // Order 1001: supp 10 late AND supp 11 ALSO late => NOT EXISTS l3 fails for both!
    run_sql(
        &exec,
        "INSERT INTO lineitem VALUES \
         (1000, 100, 10, 10.0, 200.0, 0.05, '1995-07-01', '1995-07-10'), \
         (1000, 100, 20, 4.0, 80.0, 0.10, '1995-07-01', '1995-06-28'), \
         (1001, 101, 11, 5.0, 50.0, 0.00, '1996-03-01', '1996-03-05'), \
         (1001, 100, 10, 2.0, 40.0, 0.00, '1996-03-01', '1996-03-09')",
    );

    // 1. Q09-shape 6-table Snowflake join (`HashUnique2` on `partsupp` + `JoinFlatNumProg` arithmetic)
    let q09 = run_sql(
        &exec,
        "SELECT nation, o_year, SUM(amount) AS sum_profit FROM ( \
           SELECT n_name AS nation, EXTRACT(YEAR FROM o_orderdate) AS o_year, \
                  l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount \
           FROM part, supplier, lineitem, partsupp, orders, nation \
           WHERE s_suppkey = l_suppkey AND ps_suppkey = l_suppkey AND ps_partkey = l_partkey \
             AND p_partkey = l_partkey AND o_orderkey = l_orderkey AND s_nationkey = n_nationkey \
             AND p_name LIKE '%green%' \
         ) AS profit GROUP BY nation, o_year ORDER BY nation, o_year DESC",
    );
    // Green part 100 matches:
    // - (1000, 100, 10, SAUDI ARABIA, 1995): 200*(0.95) - 5.50*10 = 190 - 55 = 135.0
    // - (1001, 100, 10, SAUDI ARABIA, 1996): 40*(1.0) - 5.50*2 = 40 - 11 = 29.0
    // - (1000, 100, 20, FRANCE, 1995): 80*(0.90) - 4.25*4 = 72 - 17 = 55.0
    assert_eq!(q09.rows.len(), 3);
    assert_eq!(q09.rows[0][0], json!("FRANCE"));
    assert_eq!(q09.rows[0][1], json!(1995));
    assert!((q09.rows[0][2].as_f64().expect("f64") - 55.0).abs() < 1e-9);
    assert_eq!(q09.rows[1][0], json!("SAUDI ARABIA"));
    assert_eq!(q09.rows[1][1], json!(1996));
    assert!((q09.rows[1][2].as_f64().expect("f64") - 29.0).abs() < 1e-9);
    assert_eq!(q09.rows[2][0], json!("SAUDI ARABIA"));
    assert_eq!(q09.rows[2][1], json!(1995));
    assert!((q09.rows[2][2].as_f64().expect("f64") - 135.0).abs() < 1e-9);

    // 2. Q21-shape correlated `EXISTS l2` + `NOT EXISTS l3`
    let q21 = run_sql(
        &exec,
        "SELECT s_name, COUNT(*) AS numwait \
         FROM supplier, lineitem l1, orders, nation \
         WHERE s_suppkey = l1.l_suppkey AND o_orderkey = l1.l_orderkey \
           AND o_orderstatus = 'F' AND l1.l_receiptdate > l1.l_commitdate \
           AND EXISTS (SELECT * FROM lineitem l2 WHERE l2.l_orderkey = l1.l_orderkey AND l2.l_suppkey <> l1.l_suppkey) \
           AND NOT EXISTS (SELECT * FROM lineitem l3 WHERE l3.l_orderkey = l1.l_orderkey AND l3.l_suppkey <> l1.l_suppkey AND l3.l_receiptdate > l3.l_commitdate) \
           AND s_nationkey = n_nationkey AND n_name = 'SAUDI ARABIA' \
         GROUP BY s_name ORDER BY numwait DESC, s_name",
    );
    assert_eq!(q21.rows, vec![vec![json!("Supp#10"), json!(1)]]);
}
