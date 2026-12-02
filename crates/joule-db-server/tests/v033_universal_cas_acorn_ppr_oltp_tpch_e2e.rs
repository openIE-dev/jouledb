//! End-to-End Verification Suite for JouleDB `v0.33.0`:
//! 1. `104` SOTA MCP Tools (`world.inspect_binary_header`, `world.stat_directory_tree`,
//!    `graph.personalized_pagerank`, `vector.acorn_filtered_search`) & Responsive 5-Device
//!    `JouleDB Studio` (`v0.33.0 · 104 Tools`, `btn-world-dir-stats`).
//! 2. Universal 13-Format Zero-Tag Binary CAS Indexing (`binary_media_cas.rs`): `.gguf` v3
//!    quantized LLM tensors, binary `.stl` CAD meshes (`spatial_xyz` + surface area),
//!    `ISO-10303-21` `.step` assemblies, `ISOBMFF` `.mp4` `ftyp`/`moov`/`mdat` boxes,
//!    `.pdf` scientific page objects, and zero-ETL `.sqlite` Page 1 `sqlite_schema` rootpages,
//!    plus `GET /api/v1/worlds/{world}/media/inspect` and `WebDAV HTTP 206` sub-chunk seeks.
//! 3. $O(\log N + K)$ `FlatDirIndex` (`GET /api/v1/worlds/{world}/fs/stat-tree` + `15th`
//!    `sys_world_*` SQL virtual table `sys_world_dir_stats`).
//! 4. Academic Frontier SQL:
//!    - NeurIPS/ICML `HippoRAG` `SELECT * FROM GRAPH_PPR('edge_table', 'seed', alpha, top_k)`.
//!    - SIGMOD 2024 `ACORN-2` 2-hop predicate-agnostic filtered ANN (`WHERE ... ORDER BY emb <=> q LIMIT k`)
//!      achieving `100%` (`5 / 5`) recall under adversarial `1%` predicate selectivity.
//! 5. `.jcol` raw dictionary-code `DATE`/`TEXT` predicate pushdown & pipelined `pgwire` unnamed
//!    `Parse`/`Bind`/`Describe`/`Execute`/`Sync` roundtrip correctness.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use inv_mcp_core::ToolCallRequest;
use joule_db_server::lore_world::ChunkStrategy;
use joule_db_server::mcp_bridge::DatabaseToolHandler;
use joule_db_server::mcp_transport::all_sota_tool_definitions;
use joule_db_server::query::{QueryExecutor, QueryRequest, SimpleQueryExecutor};
use joule_db_server::scholar_morphic_routes::scholar_morphic_router;
use joule_db_server::world_commit::{WorldHttpState, world_commit_router};
use joule_db_server::world_mount::world_mount_router;
use serde_json::{Value as JsonValue, json};
use std::collections::HashMap;
use std::sync::Arc;
use tower::ServiceExt;

fn exec_sql(db: &SimpleQueryExecutor, sql: &str) -> joule_db_server::query::QueryResponse {
    db.execute(&QueryRequest {
        sql: sql.to_string(),
        ..Default::default()
    })
    .expect(sql)
}

fn build_synthetic_gguf_v3() -> (Vec<u8>, u64, Vec<u8>) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
    buf.extend_from_slice(&2u64.to_le_bytes()); // 2 tensors
    buf.extend_from_slice(&1u64.to_le_bytes()); // 1 KV entry

    // KV 0: `general.architecture` = `"llama"` (type 8 = string)
    let k0 = b"general.architecture";
    buf.extend_from_slice(&(k0.len() as u64).to_le_bytes());
    buf.extend_from_slice(k0);
    buf.extend_from_slice(&8u32.to_le_bytes());
    let v0 = b"llama";
    buf.extend_from_slice(&(v0.len() as u64).to_le_bytes());
    buf.extend_from_slice(v0);

    // Tensor 0: `blk.0.attn_q.weight`, 2D [32, 8] = 256 elems, Q4_K (type 12 => 144 bytes per 256 block), rel_off = 0
    let t0 = b"blk.0.attn_q.weight";
    buf.extend_from_slice(&(t0.len() as u64).to_le_bytes());
    buf.extend_from_slice(t0);
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&32u64.to_le_bytes());
    buf.extend_from_slice(&8u64.to_le_bytes());
    buf.extend_from_slice(&12u32.to_le_bytes()); // Q4_K
    buf.extend_from_slice(&0u64.to_le_bytes());

    // Tensor 1: `output_norm.weight`, 1D [16], F32 (type 0 => 64 bytes), rel_off = 160
    let t1 = b"output_norm.weight";
    buf.extend_from_slice(&(t1.len() as u64).to_le_bytes());
    buf.extend_from_slice(t1);
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&16u64.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // F32
    buf.extend_from_slice(&160u64.to_le_bytes());

    // Pad to 32-byte alignment
    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    let data_base = buf.len() as u64;
    let q4k_payload: Vec<u8> = (0..144u8).map(|i| i.wrapping_mul(7) ^ 0x5A).collect();
    buf.extend_from_slice(&q4k_payload);
    buf.resize((data_base as usize) + 160, 0);
    for i in 0..16u32 {
        buf.extend_from_slice(&((i as f32) * 0.125 + 1.0).to_le_bytes());
    }
    (buf, data_base, q4k_payload)
}

fn build_synthetic_binary_stl() -> Vec<u8> {
    let mut stl = vec![0u8; 80];
    stl[..18].copy_from_slice(b"JouleDB CAD Rotor ");
    stl.extend_from_slice(&2u32.to_le_bytes()); // 2 triangles => 84 + 100 = 184 bytes
    let tris: [[[f32; 3]; 3]; 2] = [
        [[0.0, 0.0, 10.0], [4.0, 0.0, 10.0], [0.0, 3.0, 10.0]],
        [[4.0, 0.0, 10.0], [4.0, 3.0, 10.0], [0.0, 3.0, 10.0]],
    ];
    for tri in tris {
        // Normal (0, 0, 1)
        for n in [0.0f32, 0.0, 1.0] {
            stl.extend_from_slice(&n.to_le_bytes());
        }
        for v in tri {
            for c in v {
                stl.extend_from_slice(&c.to_le_bytes());
            }
        }
        stl.extend_from_slice(&0u16.to_le_bytes());
    }
    stl
}

fn build_synthetic_step_iso10303() -> Vec<u8> {
    b"ISO-10303-21;\n\
HEADER;\n\
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\n\
ENDSEC;\n\
DATA;\n\
#10=CARTESIAN_POINT('p1',(10.0,20.0,30.0));\n\
#11=CARTESIAN_POINT('p2',(30.0,40.0,50.0));\n\
#20=PRODUCT('GRIPPER_JAW','Robotiq Jaw','',(#1));\n\
#21=MANIFOLD_SOLID_BREP('JawSolid',#15);\n\
ENDSEC;\n\
END-ISO-10303-21;\n"
        .to_vec()
}

fn build_synthetic_mp4() -> Vec<u8> {
    let mut mp4 = Vec::new();
    // `ftyp` box (20 bytes)
    mp4.extend_from_slice(&20u32.to_be_bytes());
    mp4.extend_from_slice(b"ftyp");
    mp4.extend_from_slice(b"mp42");
    mp4.extend_from_slice(&0u32.to_be_bytes());
    mp4.extend_from_slice(b"mp42");

    // `moov` box containing `mvhd` (version 0: timescale=1000, duration=4500 => 4500 ms) + `trak` (`vide`)
    let mut mvhd_body = vec![0u8; 24];
    mvhd_body[0] = 0; // version 0
    mvhd_body[12..16].copy_from_slice(&1000u32.to_be_bytes());
    mvhd_body[16..20].copy_from_slice(&4500u32.to_be_bytes());
    let mvhd_sz = (8 + mvhd_body.len()) as u32;

    let trak_body = b"\0\0\0\0hdlr_vide_h264";
    let trak_sz = (8 + trak_body.len()) as u32;

    let moov_sz = 8 + mvhd_sz + trak_sz;
    mp4.extend_from_slice(&moov_sz.to_be_bytes());
    mp4.extend_from_slice(b"moov");
    mp4.extend_from_slice(&mvhd_sz.to_be_bytes());
    mp4.extend_from_slice(b"mvhd");
    mp4.extend_from_slice(&mvhd_body);
    mp4.extend_from_slice(&trak_sz.to_be_bytes());
    mp4.extend_from_slice(b"trak");
    mp4.extend_from_slice(trak_body);

    // `mdat` box (40 bytes)
    let mdat_payload = [0xABu8; 32];
    mp4.extend_from_slice(&40u32.to_be_bytes());
    mp4.extend_from_slice(b"mdat");
    mp4.extend_from_slice(&mdat_payload);
    mp4
}

fn build_synthetic_pdf() -> Vec<u8> {
    b"%PDF-1.7\n\
1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\
2 0 obj\n<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>\nendobj\n\
3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>\nendobj\n\
4 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>\nendobj\n\
%%EOF\n"
        .to_vec()
}

fn build_synthetic_sqlite3() -> Vec<u8> {
    // Minimal 2-page (2 * 4096 = 8192 bytes) SQLite 3 database with 1 `sqlite_schema` cell (`table` `sensors` rootpage=2)
    let mut db = vec![0u8; 8192];
    db[0..16].copy_from_slice(b"SQLite format 3\0");
    db[16..18].copy_from_slice(&4096u16.to_be_bytes()); // page_size = 4096
    db[18] = 2; // WAL mode
    db[19] = 2;
    db[28..32].copy_from_slice(&2u32.to_be_bytes()); // 2 pages
    db[56..60].copy_from_slice(&1u32.to_be_bytes()); // UTF-8

    // Page 1 B-tree leaf table header at offset 100
    db[100] = 0x0D; // leaf table B-tree
    db[103..105].copy_from_slice(&1u16.to_be_bytes()); // 1 cell
    let cell_off: u16 = 200;
    db[108..110].copy_from_slice(&cell_off.to_be_bytes());

    // Build cell record at offset 200:
    // Columns of sqlite_schema: (type='table', name='sensors', tbl_name='sensors', rootpage=2, sql='CREATE TABLE sensors(id INT)')
    // Serial types for strings: 2*len + 13 => 'table' (5 => 23), 'sensors' (7 => 27), 'sensors' (7 => 27), rootpage int8 (serial 1 => 1 byte), sql (28 => 69)
    let sql_txt = b"CREATE TABLE sensors(id INT)";
    let rec_hdr = [6u8, 23, 27, 27, 1, 69]; // hdr_sz = 6
    let mut rec = Vec::new();
    rec.extend_from_slice(&rec_hdr);
    rec.extend_from_slice(b"table");
    rec.extend_from_slice(b"sensors");
    rec.extend_from_slice(b"sensors");
    rec.push(2u8); // rootpage = 2
    rec.extend_from_slice(sql_txt);

    let mut cell = Vec::new();
    cell.push(rec.len() as u8); // payload_sz varint (< 128)
    cell.push(1u8); // rowid = 1
    cell.extend_from_slice(&rec);
    db[200..200 + cell.len()].copy_from_slice(&cell);

    // Put recognizable marker at rootpage 2 (offset 4096)
    db[4096..4112].copy_from_slice(b"\x0D\x00\x00\x00\x02SENSORS_PG2");
    db
}

#[tokio::test]
async fn test_v033_universal_13_format_cas_flat_dir_index_acorn2_and_graph_ppr_e2e() {
    // 1. Verify `104` SOTA MCP tools & `v0.33.0 · 104 Tools` Studio UI
    let tools = all_sota_tool_definitions();
    assert_eq!(tools.len(), 120);
    for expected in [
        "world.inspect_binary_header",
        "world.stat_directory_tree",
        "graph.personalized_pagerank",
        "vector.acorn_filtered_search",
    ] {
        assert!(
            tools.iter().any(|t| t.name == expected),
            "missing v0.33.0 MCP tool {expected}"
        );
    }
    let studio_html = joule_db_server::mcp_app_ui::studio_app_html();
    assert!(studio_html.contains("v0.37.0"));
    assert!(studio_html.contains("120 Tools"));
    assert!(studio_html.contains("btn-world-dir-stats"));

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(SimpleQueryExecutor::open(dir.path()));
    let world_rt = db.world_runtime_handle();
    let scholar_rt = db.scholar_morphic_handle();

    // 2. Ingest all 6 new `v0.33.0` universal binary software formats into `WorldCommit` CAS!
    let (gguf_bytes, gguf_data_base, gguf_q4k_expected) = build_synthetic_gguf_v3();
    let stl_bytes = build_synthetic_binary_stl();
    let step_bytes = build_synthetic_step_iso10303();
    let mp4_bytes = build_synthetic_mp4();
    let pdf_bytes = build_synthetic_pdf();
    let sqlite_bytes = build_synthetic_sqlite3();

    for (path, payload) in [
        ("/models/llama_edge.gguf", gguf_bytes.as_slice()),
        ("/cad/rotor.stl", stl_bytes.as_slice()),
        ("/cad/gripper_jaw.step", step_bytes.as_slice()),
        ("/video/robot_demo.mp4", mp4_bytes.as_slice()),
        ("/docs/spec_sheet.pdf", pdf_bytes.as_slice()),
        ("/embedded/telemetry.sqlite", sqlite_bytes.as_slice()),
    ] {
        world_rt
            .put_chunked_blob(
                "main",
                path,
                payload,
                ChunkStrategy::FastCdc,
                "v033-e2e",
                None,
            )
            .expect(path);
    }

    // 3. Zero-tag index all 6 files via `WORLD INDEX MEDIA`!
    let idx_resp = exec_sql(
        &db,
        "WORLD INDEX MEDIA PREFIX '/' WINDOW_MS 1000 MAX_SPANS 64 IN 'main'",
    );
    let files_indexed = idx_resp.rows[0][3].as_i64().unwrap_or(0);
    let spans_extracted = idx_resp.rows[0][4].as_i64().unwrap_or(0);
    assert_eq!(files_indexed, 6);
    // 2 GGUF tensors + 1 binary STL + 2 STEP entities + 2 MP4 boxes (moov+mdat) + 2 PDF pages + 1 SQLite rootpage = 10 spans!
    assert_eq!(spans_extracted, 10);

    let spans_sql = exec_sql(
        &db,
        "SELECT format, label, byte_start, byte_end, citation_uri FROM sys_world_media_spans ORDER BY path, byte_start",
    );
    assert_eq!(spans_sql.rows.len(), 10);

    // 4. Verify `FlatDirIndex` (`sys_world_dir_stats` 15th `sys_world_*` SQL virtual table + REST `stat-tree` + `media/inspect` + `HTTP 206`)!
    let dir_stats = exec_sql(
        &db,
        "SELECT dir_path, file_count, logical_bytes FROM sys_world_dir_stats WHERE world = 'main' ORDER BY dir_path",
    );
    assert!(
        dir_stats
            .rows
            .iter()
            .any(|r| r[0] == json!("/cad") && r[1] == json!(2)),
        "expected '/cad' with file_count=2 in sys_world_dir_stats, got {:?}",
        dir_stats.rows
    );
    assert!(
        dir_stats
            .rows
            .iter()
            .any(|r| r[0] == json!("/models") && r[1] == json!(1)),
        "expected '/models' with file_count=1 in sys_world_dir_stats, got {:?}",
        dir_stats.rows
    );

    let app = world_commit_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    })
    .merge(world_mount_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    }))
    .merge(scholar_morphic_router(scholar_rt.clone()));

    // Zero-ETL sparse header inspection via REST `GET /api/v1/worlds/main/media/inspect`
    let insp_req = Request::builder()
        .method("GET")
        .uri("/api/v1/worlds/main/media/inspect?path=/models/llama_edge.gguf")
        .body(Body::empty())
        .expect("insp req");
    let insp_resp = app.clone().oneshot(insp_req).await.expect("insp resp");
    assert_eq!(insp_resp.status(), StatusCode::OK);
    let insp_json: JsonValue = serde_json::from_slice(
        &insp_resp
            .into_body()
            .collect()
            .await
            .expect("collect")
            .to_bytes(),
    )
    .expect("json");
    assert_eq!(insp_json["detected_format"], "gguf");
    assert_eq!(insp_json["span_count"], 2);

    // FlatDirIndex REST `GET /api/v1/worlds/main/fs/stat-tree?prefix=/cad`
    let tree_req = Request::builder()
        .method("GET")
        .uri("/api/v1/worlds/main/fs/stat-tree?prefix=/cad")
        .body(Body::empty())
        .expect("tree req");
    let tree_resp = app.clone().oneshot(tree_req).await.expect("tree resp");
    assert_eq!(tree_resp.status(), StatusCode::OK);
    let tree_json: JsonValue = serde_json::from_slice(
        &tree_resp
            .into_body()
            .collect()
            .await
            .expect("collect")
            .to_bytes(),
    )
    .expect("json");
    assert_eq!(tree_json["stat_tree"]["file_count"], 2);

    // WebDAV HTTP 206 seek directly into `.gguf` Q4_K tensor 0 AND `.sqlite` Page 2 (`sensors` rootpage)!
    let dav_gguf_req = Request::builder()
        .method("GET")
        .uri("/dav/worlds/main/models/llama_edge.gguf")
        .header(
            "Range",
            format!("bytes={}-{}", gguf_data_base, gguf_data_base + 144 - 1),
        )
        .body(Body::empty())
        .expect("dav gguf");
    let dav_gguf_resp = app.clone().oneshot(dav_gguf_req).await.expect("dav resp");
    assert_eq!(dav_gguf_resp.status(), StatusCode::PARTIAL_CONTENT);
    let dav_gguf_b = dav_gguf_resp
        .into_body()
        .collect()
        .await
        .expect("collect")
        .to_bytes();
    assert_eq!(dav_gguf_b.as_ref(), gguf_q4k_expected.as_slice());

    let dav_sql_req = Request::builder()
        .method("GET")
        .uri("/dav/worlds/main/embedded/telemetry.sqlite")
        .header("Range", "bytes=4096-4111")
        .body(Body::empty())
        .expect("dav sqlite");
    let dav_sql_resp = app
        .clone()
        .oneshot(dav_sql_req)
        .await
        .expect("dav sqlite resp");
    assert_eq!(dav_sql_resp.status(), StatusCode::PARTIAL_CONTENT);
    let dav_sql_b = dav_sql_resp
        .into_body()
        .collect()
        .await
        .expect("collect")
        .to_bytes();
    assert_eq!(&dav_sql_b[5..16], b"SENSORS_PG2");

    // 5. Verify NeurIPS/ICML `HippoRAG` `GRAPH_PPR` SQL table-valued function & MCP `graph.personalized_pagerank`!
    exec_sql(
        &db,
        "CREATE TABLE kg_edges (src TEXT, dst TEXT, weight DOUBLE)",
    );
    exec_sql(
        &db,
        "INSERT INTO kg_edges VALUES \
         ('hippocampus', 'entorhinal_cortex', 2.0), \
         ('entorhinal_cortex', 'neocortex_memory', 3.0), \
         ('neocortex_memory', 'episodic_recall', 2.5), \
         ('hippocampus', 'noise_leaf', 0.2)",
    );
    let ppr = exec_sql(
        &db,
        "SELECT rank, entity, score FROM GRAPH_PPR('kg_edges', 'hippocampus', 0.85, 5)",
    );
    assert_eq!(ppr.rows.len(), 5);
    assert_eq!(ppr.rows[0][1], json!("hippocampus"));
    let top_entities: Vec<&str> = ppr.rows.iter().filter_map(|r| r[1].as_str()).collect();
    assert!(top_entities.contains(&"neocortex_memory"));
    assert!(top_entities.contains(&"episodic_recall"));

    // 6. Verify SIGMOD 2024 `ACORN-2` 2-hop predicate-agnostic filtered ANN under adversarial `1%` selectivity!
    exec_sql(
        &db,
        "CREATE TABLE acorn_docs (id INT PRIMARY KEY, tenant TEXT, embedding VECTOR(16))",
    );
    exec_sql(
        &db,
        "CREATE INDEX idx_acorn_hnsw ON acorn_docs USING hnsw (embedding) WITH (metric = cosine)",
    );

    // Insert 495 `'common'` distractors very close to `[1, 0, 0, ...]` + 5 `'rare'` target vectors slightly further away:
    // Any naive unfiltered `ef_search = 64` + post-filter would return 0 rows because all top-495 neighbors are `'common'`!
    let mut batch_vals = Vec::with_capacity(500);
    for i in 0..500usize {
        let is_rare = i >= 495;
        let tenant = if is_rare { "rare" } else { "common" };
        let mut v = [0.01f32; 16];
        v[0] = 1.0;
        if is_rare {
            v[1] = 0.35 + (i - 495) as f32 * 0.02;
        } else {
            v[(i % 14) + 2] = 0.02 + (i % 7) as f32 * 0.001;
        }
        let lit = v
            .iter()
            .map(|x| format!("{x:.5}"))
            .collect::<Vec<_>>()
            .join(",");
        batch_vals.push(format!("({i}, '{tenant}', '[{lit}]')"));
    }
    for chunk in batch_vals.chunks(100) {
        exec_sql(
            &db,
            &format!("INSERT INTO acorn_docs VALUES {}", chunk.join(",")),
        );
    }

    let q_vec = "[1.0,0.36,0.01,0.01,0.01,0.01,0.01,0.01,0.01,0.01,0.01,0.01,0.01,0.01,0.01,0.01]";
    let acorn_hits = exec_sql(
        &db,
        &format!(
            "SELECT id, tenant FROM acorn_docs WHERE tenant = 'rare' ORDER BY embedding <=> '{q_vec}' LIMIT 5"
        ),
    );
    assert_eq!(
        acorn_hits.rows.len(),
        5,
        "ACORN-2 filtered HNSW must recover all 5/5 1%-selective 'rare' neighbors, got {:?}",
        acorn_hits.rows
    );
    for r in &acorn_hits.rows {
        assert_eq!(r[1], json!("rare"));
    }

    // 7. Exercise all 4 new `v0.33.0` MCP tools via `DatabaseToolHandler`!
    let mcp = DatabaseToolHandler::new(db.clone());

    let m_insp = mcp.call_tool(ToolCallRequest {
        id: "m1".into(),
        tool: "world.inspect_binary_header".into(),
        arguments: HashMap::from([
            ("world".into(), json!("main")),
            ("path".into(), json!("/embedded/telemetry.sqlite")),
        ]),
    });
    assert!(m_insp.error.is_none(), "{:?}", m_insp.error);
    assert_eq!(m_insp.result.expect("insp")["detected_format"], "sqlite3");

    let m_tree = mcp.call_tool(ToolCallRequest {
        id: "m2".into(),
        tool: "world.stat_directory_tree".into(),
        arguments: HashMap::from([
            ("world".into(), json!("main")),
            ("prefix".into(), json!("/cad")),
        ]),
    });
    assert!(m_tree.error.is_none(), "{:?}", m_tree.error);
    assert_eq!(m_tree.result.expect("tree")["file_count"], 2);

    let m_ppr = mcp.call_tool(ToolCallRequest {
        id: "m3".into(),
        tool: "graph.personalized_pagerank".into(),
        arguments: HashMap::from([
            ("table".into(), json!("kg_edges")),
            ("seed".into(), json!("hippocampus")),
            ("top_k".into(), json!(4)),
        ]),
    });
    assert!(m_ppr.error.is_none(), "{:?}", m_ppr.error);
    assert_eq!(
        m_ppr.result.expect("ppr")["rows"]
            .as_array()
            .expect("rows")
            .len(),
        4
    );

    let m_acorn = mcp.call_tool(ToolCallRequest {
        id: "m4".into(),
        tool: "vector.acorn_filtered_search".into(),
        arguments: HashMap::from([
            ("table".into(), json!("acorn_docs")),
            ("column".into(), json!("embedding")),
            (
                "query".into(),
                json!([
                    1.0, 0.36, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01,
                    0.01, 0.01, 0.01
                ]),
            ),
            ("where_clause".into(), json!("tenant = 'rare'")),
            ("k".into(), json!(5)),
        ]),
    });
    assert!(m_acorn.error.is_none(), "{:?}", m_acorn.error);
    assert_eq!(
        m_acorn.result.expect("acorn")["rows"]
            .as_array()
            .expect("rows")
            .len(),
        5
    );
}
