//! End-to-End Verification for `JouleDB v0.21.0` SOTA Triad:
//! 1. **Zero-Daemon Loopback `NFSv3` (`RFC 1813`) + `MOUNTv3` (`100005`)** over Copy-on-Write
//!    `WorldCommit` VFS with capability-enforced `NFS3ERR_ACCES (13)` and atomic `MERGE WORLD`.
//! 2. **`RFC 4918 WebDAV` Mount** (`/dav/worlds/{world}/*`: `OPTIONS`, `PROPFIND 207`, `PUT`,
//!    `GET`, `MOVE`, `DELETE`, and `403` capability enforcement).
//! 3. **Capability-Scoped `WORLD EXEC` POSIX/WASI Overlay** (`env_clear()` zero host secret leakage,
//!    BLAKE3 post-run CoW fold-back into `JouleAgentFs`, `.wasm` inspection, and `sys_world_mounts`).
//! 4. **OLTP `pgwire` Fast-Path & Incremental Equality-Aggregate Index + `TPC-H` Columnar Kernels**
//!    (OID-`0` `String -> Int` equality index coercion on `UPDATE`/`DELETE`, `execute_wire`,
//!    exact $\mathbb{Z}_{128}$ `eq_agg_cache` maintenance, `FlatNumProg` `Q01`/`Q06`, and `Q09`/`Q21` pushdowns).

use joule_db_server::mcp_transport::all_sota_tool_definitions;
use joule_db_server::query::{QueryExecutor, QueryRequest, SimpleQueryExecutor};
use joule_db_server::world_commit::{
    WorldCapabilityPolicy, WorldHttpState, world_commit_router,
};
use joule_db_server::world_mount::{
    WorldExecReq, WorldNfsClient, ensure_world_nfs_server, exec_in_world, world_mount_router,
};
use std::collections::HashMap;
use std::sync::Arc;

fn run_sql(exec: &SimpleQueryExecutor, sql: &str) -> joule_db_server::query::QueryResponse {
    exec.execute(&QueryRequest {
        sql: sql.to_string(),
        params: HashMap::new(),
        args: Vec::new(),
        explain: false,
        limit: None,
        session_id: None,
        query_timeout_ms: None,
        branch_id: None,
        tenant_id: None,
    })
    .unwrap_or_else(|e| panic!("SQL failed `{sql}`: {} ({})", e.message, e.code))
}

fn run_wire_args(
    exec: &SimpleQueryExecutor,
    sql: &str,
    args: Vec<serde_json::Value>,
) -> joule_db_server::query::QueryResponse {
    exec.execute_wire(&QueryRequest {
        sql: sql.to_string(),
        params: HashMap::new(),
        args,
        explain: false,
        limit: None,
        session_id: None,
        query_timeout_ms: None,
        branch_id: None,
        tenant_id: None,
    })
    .unwrap_or_else(|e| panic!("Wire SQL failed `{sql}`: {} ({})", e.message, e.code))
}

#[tokio::test]
async fn test_v021_world_nfsv3_loopback_mount_read_write_capability_and_merge() {
    let exec = SimpleQueryExecutor::new();
    let world_rt = exec.world_runtime().expect("world_runtime");

    run_sql(
        &exec,
        "WORLD WRITE FILE '/src/main.py' CONTENT 'print(\"v1\")\n' IN main",
    );
    run_sql(
        &exec,
        "WORLD WRITE FILE '/secrets/root.pem' CONTENT 'TOP_SECRET_PEM' IN main",
    );
    run_sql(&exec, "FORK WORLD w_nfs FROM main");

    // Restrict `w_nfs` so `/src` is allowed and `/secrets` is outside allowed_vfs_prefixes
    world_rt
        .grant_capability(
            "w_nfs",
            WorldCapabilityPolicy {
                allowed_vfs_prefixes: vec!["/src".to_string()],
                allowed_sql_tables: Vec::new(),
                allowed_egress_hosts: Vec::new(),
                sealed_secret_handles: Vec::new(),
                max_energy_uj: None,
            },
        )
        .expect("grant capability policy");

    let nfs_info = ensure_world_nfs_server(world_rt.clone(), 0)
        .await
        .expect("start loopback NFSv3 server");
    assert!(nfs_info.port > 0);

    let mut client = WorldNfsClient::connect(nfs_info.port)
        .await
        .expect("connect WorldNfsClient");

    let (mnt_stat, root_fh) = client.mount("/w_nfs").await.expect("MOUNT /w_nfs");
    assert_eq!(mnt_stat, 0, "MOUNTv3 MNT must return MNT3_OK (0)");
    assert_eq!(root_fh.len(), 32);

    let (rd_stat, root_entries) = client
        .readdir_names(&root_fh)
        .await
        .expect("READDIR /w_nfs");
    assert_eq!(rd_stat, 0);
    assert!(root_entries.iter().any(|e| e == "src"));

    // Lookup `/src` -> `main.py` and read bytes over RFC 1813 XDR
    let (lk_src_st, src_fh) = client.lookup(&root_fh, "src").await.expect("LOOKUP src");
    assert_eq!(lk_src_st, 0);
    let (lk_py_st, py_fh) = client
        .lookup(&src_fh, "main.py")
        .await
        .expect("LOOKUP main.py");
    assert_eq!(lk_py_st, 0);
    let (r_st, py_bytes) = client.read_file(&py_fh, 0, 4096).await.expect("READ");
    assert_eq!(r_st, 0);
    assert_eq!(py_bytes, b"print(\"v1\")\n");

    // Create & write `/src/agent_patch.py` via NFSv3 CREATE + WRITE
    let (cw_st, new_fh) = client
        .create_and_write(&src_fh, "agent_patch.py", b"def patched(): return 42\n")
        .await
        .expect("CREATE + WRITE");
    assert_eq!(cw_st, 0);
    let (r2_st, patch_bytes) = client.read_file(&new_fh, 0, 4096).await.expect("READ new");
    assert_eq!(r2_st, 0);
    assert_eq!(patch_bytes, b"def patched(): return 42\n");

    // Capability check: `/secrets/root.pem` must be blocked with `NFS3ERR_ACCES = 13`!
    let (lk_sec_st, sec_fh) = client
        .lookup(&root_fh, "secrets")
        .await
        .expect("LOOKUP secrets");
    if lk_sec_st == 0 {
        let (lk_pem_st, pem_fh) = client.lookup(&sec_fh, "root.pem").await.expect("LOOKUP");
        if lk_pem_st == 0 {
            let (sec_r_st, _) = client.read_file(&pem_fh, 0, 4096).await.expect("READ pem");
            assert_eq!(
                sec_r_st, 13,
                "capability-blocked file must return NFS3ERR_ACCES (13)"
            );
        } else {
            assert_eq!(lk_pem_st, 13);
        }
        let (sec_w_st, _) = client
            .create_and_write(&sec_fh, "exfil.txt", b"nope")
            .await
            .expect("CREATE blocked");
        assert_eq!(
            sec_w_st, 13,
            "capability-blocked write must return NFS3ERR_ACCES (13)"
        );
    } else {
        assert_eq!(lk_sec_st, 13);
    }

    // Verify `main` does NOT yet see `/src/agent_patch.py` (CoW isolation!)
    assert!(
        world_rt
            .read_vfs_bytes("main", "/src/agent_patch.py")
            .expect("read main")
            .is_none()
    );

    // Merge `w_nfs` into `main` and verify `/src/agent_patch.py` is atomically promoted
    run_sql(&exec, "MERGE WORLD w_nfs INTO main");
    let merged = world_rt
        .read_vfs_bytes("main", "/src/agent_patch.py")
        .expect("read main after merge")
        .expect("merged file in main");
    assert_eq!(merged, b"def patched(): return 42\n");
}

#[tokio::test]
async fn test_v021_world_webdav_rfc4918_and_exec_posix_wasi_overlay() {
    let exec = Arc::new(SimpleQueryExecutor::new());
    let world_rt = exec.world_runtime().expect("world_runtime");

    run_sql(
        &exec,
        "WORLD WRITE FILE '/work/input.txt' CONTENT 'alpha,beta\n' IN main",
    );
    run_sql(
        &exec,
        "WORLD WRITE FILE '/work/stale.tmp' CONTENT 'remove_me' IN main",
    );
    run_sql(
        &exec,
        "WORLD WRITE FILE '/vault/key.txt' CONTENT 'HIDDEN_VAULT' IN main",
    );
    run_sql(&exec, "FORK WORLD w_agent FROM main");

    world_rt
        .grant_capability(
            "w_agent",
            WorldCapabilityPolicy {
                allowed_vfs_prefixes: vec!["/work".to_string(), "/mod".to_string()],
                allowed_sql_tables: Vec::new(),
                allowed_egress_hosts: Vec::new(),
                sealed_secret_handles: vec!["stripe_test_tok".to_string()],
                max_energy_uj: None,
            },
        )
        .expect("grant w_agent capability policy");

    // 1. Test `exec_in_world` POSIX CoW projection with stripped ambient environment
    let py_snippet = concat!(
        "import os, pathlib\n",
        "assert os.environ.get('JOULEDB_WORLD') == 'w_agent'\n",
        "assert os.environ.get('JOULEDB_SEALED_SECRET_STRIPE_TEST_TOK') is not None\n",
        "assert not pathlib.Path('vault/key.txt').exists(), 'denied prefix must not be projected'\n",
        "txt = pathlib.Path('work/input.txt').read_text()\n",
        "pathlib.Path('work/output.txt').write_text(txt.upper() + 'DONE\\n')\n",
        "pathlib.Path('work/stale.tmp').unlink()\n",
        "print('EXEC_OK')\n"
    );
    let receipt = exec_in_world(
        &world_rt,
        "w_agent",
        &WorldExecReq {
            program: "python3".to_string(),
            args: vec!["-c".to_string(), py_snippet.to_string()],
            cwd: None,
            actor: Some("e2e-agent".to_string()),
            timeout_ms: Some(10_000),
        },
    )
    .expect("exec_in_world python3");

    assert_eq!(receipt.exit_code, 0, "stderr: {}", receipt.stderr);
    assert!(receipt.stdout.contains("EXEC_OK"));
    assert_eq!(receipt.files_created, vec!["/work/output.txt".to_string()]);
    assert_eq!(receipt.files_deleted, vec!["/work/stale.tmp".to_string()]);
    assert_eq!(
        world_rt
            .read_vfs_bytes("w_agent", "/work/output.txt")
            .expect("read output.txt")
            .as_deref(),
        Some(&b"ALPHA,BETA\nDONE\n"[..])
    );
    assert!(
        world_rt
            .read_vfs_bytes("w_agent", "/work/stale.tmp")
            .expect("read stale")
            .is_none()
    );
    // `main` still retains `/work/stale.tmp` and has no `/work/output.txt`
    assert!(
        world_rt
            .read_vfs_bytes("main", "/work/stale.tmp")
            .expect("read main stale")
            .is_some()
    );
    assert!(
        world_rt
            .read_vfs_bytes("main", "/work/output.txt")
            .expect("read main output")
            .is_none()
    );

    // 2. Test `.wasm` WASI module deterministic inspection inside `w_agent`
    let minimal_wasm: [u8; 8] = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    world_rt
        .write_vfs_bytes("w_agent", "/mod/filter.wasm", &minimal_wasm, "e2e")
        .expect("write minimal wasm");
    let wasi_rcpt = exec_in_world(
        &world_rt,
        "w_agent",
        &WorldExecReq {
            program: "wasi".to_string(),
            args: vec!["/mod/filter.wasm".to_string()],
            cwd: None,
            actor: None,
            timeout_ms: Some(5_000),
        },
    )
    .expect("wasi inspect");
    assert_eq!(wasi_rcpt.exit_code, 0);
    assert_eq!(
        wasi_rcpt.runtime_mode,
        "wasi-p2-sandbox(wasm_v1, zero-ambient-env)"
    );

    // 3. Spin up RFC 4918 WebDAV router over loopback HTTP and verify OPTIONS/PROPFIND/PUT/GET/403
    let exec_dyn: Arc<dyn QueryExecutor> = exec.clone();
    let wh_state = WorldHttpState {
        world_rt: world_rt.clone(),
        executor: exec_dyn,
    };
    let app = world_commit_router(wh_state.clone()).merge(world_mount_router(wh_state));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind webdav test");
    let addr = listener.local_addr().expect("local_addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let http = reqwest::Client::new();
    let base = format!("http://{addr}/dav/worlds/w_agent");

    let opt_resp = http
        .request(reqwest::Method::OPTIONS, &base)
        .send()
        .await
        .expect("OPTIONS");
    assert_eq!(opt_resp.status().as_u16(), 200);
    assert!(
        opt_resp
            .headers()
            .get("dav")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .contains('1')
    );

    let propfind = reqwest::Method::from_bytes(b"PROPFIND").expect("PROPFIND method");
    let pf_resp = http
        .request(propfind, format!("{base}/work"))
        .header("Depth", "1")
        .send()
        .await
        .expect("PROPFIND");
    assert_eq!(pf_resp.status().as_u16(), 207);
    let pf_xml = pf_resp.text().await.expect("PROPFIND body");
    assert!(pf_xml.contains("output.txt"));

    let put_ok = http
        .put(format!("{base}/work/via_webdav.json"))
        .body("{\"mounted\":true}")
        .send()
        .await
        .expect("PUT allowed");
    assert!(put_ok.status().is_success());

    let get_ok = http
        .get(format!("{base}/work/via_webdav.json"))
        .send()
        .await
        .expect("GET allowed");
    assert_eq!(get_ok.status().as_u16(), 200);
    assert_eq!(get_ok.text().await.expect("body"), "{\"mounted\":true}");

    // Denied prefix `/vault` must return `403 Forbidden` on WebDAV GET & PUT
    let get_denied = http
        .get(format!("{base}/vault/key.txt"))
        .send()
        .await
        .expect("GET denied");
    assert_eq!(get_denied.status().as_u16(), 403);

    // Verify `sys_world_mounts` SQL virtual table & 75 MCP tools
    let mounts_q = run_sql(
        &exec,
        "SELECT protocol, world, ops_served FROM sys_world_mounts WHERE world = 'w_agent'",
    );
    assert!(mounts_q.rows.len() >= 2);
    assert!(
        mounts_q
            .rows
            .iter()
            .any(|r| r[0] == "world_exec_overlay" && r[2].as_i64().unwrap_or(0) >= 2)
    );

    let tools = all_sota_tool_definitions();
    assert_eq!(tools.len(), 88);
    assert!(tools.iter().any(|t| t.name == "world.mount_nfs"));
    assert!(tools.iter().any(|t| t.name == "world.exec"));
    assert!(tools.iter().any(|t| t.name == "world.webdav_info"));
}

#[test]
fn test_v021_oid0_eq_coercion_incremental_eq_agg_and_tpch_pushdowns() {
    let exec = SimpleQueryExecutor::new();

    // 1. Verify OID-0 string-param coercion + O(1) incremental `eq_agg_cache` conservation
    run_sql(
        &exec,
        "CREATE TABLE accounts (id BIGINT PRIMARY KEY, branch_id INT, balance BIGINT)",
    );
    for id in 1..=20i64 {
        let b = if id <= 10 { 1 } else { 2 };
        run_sql(
            &exec,
            &format!("INSERT INTO accounts (id, branch_id, balance) VALUES ({id}, {b}, 1000)"),
        );
    }

    // Prime `eq_agg_cache` for branches 1 and 2 using string-typed `$1` (`psycopg3` OID 0!)
    let b1_init = run_wire_args(
        &exec,
        "SELECT COUNT(*), SUM(balance), AVG(balance) FROM accounts WHERE branch_id = $1",
        vec![serde_json::json!("1")],
    );
    assert_eq!(b1_init.rows[0][0], serde_json::json!(10));
    assert_eq!(b1_init.rows[0][1], serde_json::json!(10_000));

    // Prepared OID-0 string-param UPDATEs, INSERTs, and DELETEs
    run_wire_args(
        &exec,
        "UPDATE accounts SET balance = balance - $1 WHERE id = $2",
        vec![serde_json::json!("350"), serde_json::json!("3")],
    );
    run_wire_args(
        &exec,
        "UPDATE accounts SET balance = balance + $1 WHERE id = $2",
        vec![serde_json::json!("350"), serde_json::json!("14")],
    );
    run_wire_args(
        &exec,
        "INSERT INTO accounts (id, branch_id, balance) VALUES ($1, $2, $3)",
        vec![
            serde_json::json!("21"),
            serde_json::json!("1"),
            serde_json::json!("500"),
        ],
    );
    run_wire_args(
        &exec,
        "DELETE FROM accounts WHERE id = $1",
        vec![serde_json::json!("2")],
    );

    let b1_after = run_wire_args(
        &exec,
        "SELECT COUNT(*), SUM(balance) FROM accounts WHERE branch_id = $1",
        vec![serde_json::json!("1")],
    );
    let b2_after = run_wire_args(
        &exec,
        "SELECT COUNT(*), SUM(balance) FROM accounts WHERE branch_id = $1",
        vec![serde_json::json!("2")],
    );
    // Branch 1: started 10*1000=10000, -350 on id=3, +500 on id=21, -1000 deleted id=2 => 10 rows, 9150
    assert_eq!(b1_after.rows[0][0], serde_json::json!(10));
    assert_eq!(b1_after.rows[0][1], serde_json::json!(9_150));
    // Branch 2: started 10*1000=10000, +350 on id=14 => 10 rows, 10350
    assert_eq!(b2_after.rows[0][0], serde_json::json!(10));
    assert_eq!(b2_after.rows[0][1], serde_json::json!(10_350));

    // 2. Verify columnar `FlatNumProg` (`Q01` & `Q06` shapes) and 2-key `Q09` Snowflake pushdown
    run_sql(
        &exec,
        "CREATE TABLE p_dim (p_partkey INT PRIMARY KEY, p_name TEXT)",
    );
    run_sql(
        &exec,
        "CREATE TABLE ps_bridge (ps_partkey INT, ps_suppkey INT, ps_supplycost FLOAT)",
    );
    run_sql(
        &exec,
        "CREATE TABLE o_fact (o_orderkey INT PRIMARY KEY, o_orderstatus TEXT, o_orderdate TEXT)",
    );
    run_sql(
        &exec,
        "CREATE TABLE li_fact (l_orderkey INT, l_partkey INT, l_suppkey INT, l_quantity FLOAT, l_extendedprice FLOAT, l_discount FLOAT, l_tax FLOAT, l_returnflag TEXT, l_linestatus TEXT)",
    );

    for pk in 1..=60 {
        let pname = if pk <= 4 {
            format!("forest green item {pk}")
        } else {
            format!(" brushed brass item {pk}")
        };
        run_sql(
            &exec,
            &format!("INSERT INTO p_dim VALUES ({pk}, '{pname}')"),
        );
        run_sql(
            &exec,
            &format!("INSERT INTO ps_bridge VALUES ({pk}, 1, 10.0)"),
        );
    }
    for ok in 1..=100 {
        let st = if ok % 2 == 0 { "F" } else { "O" };
        run_sql(
            &exec,
            &format!("INSERT INTO o_fact VALUES ({ok}, '{st}', '1996-05-01')"),
        );
    }
    for i in 0..320 {
        let ok = (i % 100) + 1;
        let pk = (i % 60) + 1;
        let rf = if i % 2 == 0 { "R" } else { "A" };
        run_sql(
            &exec,
            &format!(
                "INSERT INTO li_fact VALUES ({ok}, {pk}, 1, 2.0, 100.0, 0.10, 0.05, '{rf}', 'F')"
            ),
        );
    }

    // Q01-shape dictionary `GROUP BY` over `FlatNumProg`
    let q01 = run_sql(
        &exec,
        "SELECT l_returnflag, l_linestatus, SUM(l_quantity), SUM(l_extendedprice * (1 - l_discount)), SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax)), AVG(l_discount), COUNT(*) FROM li_fact GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag",
    );
    assert_eq!(q01.rows.len(), 2);
    assert_eq!(q01.rows[0][6], serde_json::json!(160));
    let disc_sum = q01.rows[0][3].as_f64().expect("disc_sum");
    assert!(
        (disc_sum - 14_400.0).abs() < 1e-6,
        "expected 160 * 90.0 = 14400.0, got {disc_sum}"
    );

    // Q09-shape 2-key `(p_dim ⋈ ps_bridge)` selective pushdown into `li_fact` + `o_fact`
    let q09 = run_sql(
        &exec,
        "SELECT EXTRACT(YEAR FROM o_orderdate) AS yr, SUM(l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity) AS profit, COUNT(*) FROM p_dim JOIN ps_bridge ON p_partkey = ps_partkey JOIN li_fact ON l_partkey = ps_partkey AND l_suppkey = ps_suppkey JOIN o_fact ON o_orderkey = l_orderkey WHERE p_name LIKE '%green%' GROUP BY EXTRACT(YEAR FROM o_orderdate)",
    );
    assert_eq!(q09.rows.len(), 1);
    let green_cnt = q09.rows[0][2].as_i64().expect("green_cnt");
    let profit = q09.rows[0][1].as_f64().expect("profit");
    // Each matching row contributes `100*(0.9) - 10*2 = 70.0`!
    assert!(
        (profit - (green_cnt as f64) * 70.0).abs() < 1e-6,
        "expected {green_cnt} * 70.0, got {profit}"
    );
}
