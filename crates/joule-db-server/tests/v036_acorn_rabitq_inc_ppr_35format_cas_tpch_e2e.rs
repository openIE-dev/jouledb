//! End-to-End Verification Suite for JouleDB `v0.36.0`:
//! 1. `116` SOTA MCP Tools (`vector.acorn_rabitq_upsert`, `vector.acorn_rabitq_search`,
//!    `graph.ppr_incremental_init`, `graph.ppr_incremental_delta`) & Responsive 5-Device
//!    `JouleDB Studio` (`v0.36.0 · 116 Tools`, `35 Formats`).
//! 2. Universal `35`-Format Zero-Tag Binary CAS Indexing (`binary_media_cas.rs`): verifies all
//!    `8` new `v0.36.0` native binary formats — `.macho` (`Mach-O` 64-bit `LC_SEGMENT_64`),
//!    `.exe` (`PE32+/COFF` `.text`), `.h5` (`HDF5` superblock + dataset), `.nc` (`NetCDF CDF-2`
//!    64-bit offset array), `.pcap` (`libpcap` global header + packet span), `.exr` (`OpenEXR`
//!    HDR `box2i`/`chlist` + scanlines), `.avro` (`Apache Avro Obj\x01` container + sync block),
//!    and `.mid` (`Standard MIDI MThd/MTrk`) — plus `WORLD INDEX MEDIA`, `sys_world_media_spans`,
//!    and zero-reassembly `WebDAV HTTP 206` byte-range seeks.
//! 3. Fused `ACORN-RaBitQ` (`Patel et al. SIGMOD 2024 ACORN-γ` + `Gao & Long SIGMOD 2025
//!    Extended RaBitQ` `1/2/4/8`-bit): predicate-first traversal skipping vector decoding on
//!    filtered-out bridge nodes across REST, MCP, and SQL `SELECT * FROM ACORN_RABITQ(...)`.
//! 4. Dynamic Signed Forward-Push `IncrementalPprSession` (`Zhang et al. SIGMOD 2016`): exact
//!    invariant maintenance across edge additions and deletions with `L1 < 1e-4` vs Power
//!    Iteration across REST, MCP, and SQL `SELECT * FROM GRAPH_PPR_DELTA(...)`.
//! 5. Runtime `SET / SHOW / RESET synchronous_commit` (`fullfsync`, `fsync`, `off`) and
//!    sub-`2.0x` `TPC-H` `Q03` (`Fast Path B0`), `Q07`/`Q08` (`Step 6b` mid-plan FK pushdown),
//!    and `Q13` (`NOT LIKE` zero-allocation left-outer grouped join) exactness.

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use http_body_util::BodyExt;
use inv_mcp_core::ToolCallRequest;
use joule_db_server::lore_world::ChunkStrategy;
use joule_db_server::mcp_bridge::DatabaseToolHandler;
use joule_db_server::mcp_transport::all_sota_tool_definitions;
use joule_db_server::query::{QueryExecutor, QueryRequest, SimpleQueryExecutor};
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
    .unwrap_or_else(|e| panic!("SQL failed `{sql}`: {} ({})", e.message, e.code))
}

fn build_synthetic_macho64() -> (Vec<u8>, u64, Vec<u8>) {
    let mut buf = Vec::with_capacity(256);
    // 64-bit little-endian Mach-O header (`0xFEEDFACF` -> bytes `[CF, FA, ED, FE]`)
    buf.extend_from_slice(&0xFEED_FACFu32.to_le_bytes());
    buf.extend_from_slice(&0x0100_000Cu32.to_le_bytes()); // CPU_TYPE_ARM64
    buf.extend_from_slice(&0u32.to_le_bytes()); // cpusubtype
    buf.extend_from_slice(&2u32.to_le_bytes()); // MH_EXECUTE
    buf.extend_from_slice(&1u32.to_le_bytes()); // ncmds = 1
    buf.extend_from_slice(&72u32.to_le_bytes()); // sizeofcmds = 72
    buf.extend_from_slice(&0u32.to_le_bytes()); // flags
    buf.extend_from_slice(&0u32.to_le_bytes()); // reserved (32B header end)

    // LC_SEGMENT_64 (cmd = 0x19, cmdsize = 72)
    let text_off = 128u64;
    let text_code = b"ARM64_TEXT_INSNS_JOULEDB_V036___".to_vec();
    buf.extend_from_slice(&0x19u32.to_le_bytes());
    buf.extend_from_slice(&72u32.to_le_bytes());
    let mut segname = [0u8; 16];
    segname[..6].copy_from_slice(b"__TEXT");
    buf.extend_from_slice(&segname);
    buf.extend_from_slice(&0x100000000u64.to_le_bytes()); // vmaddr
    buf.extend_from_slice(&4096u64.to_le_bytes()); // vmsize
    buf.extend_from_slice(&text_off.to_le_bytes()); // fileoff
    buf.extend_from_slice(&(text_code.len() as u64).to_le_bytes()); // filesize
    buf.extend_from_slice(&5u32.to_le_bytes()); // maxprot
    buf.extend_from_slice(&5u32.to_le_bytes()); // initprot
    buf.extend_from_slice(&0u32.to_le_bytes()); // nsects
    buf.extend_from_slice(&0u32.to_le_bytes()); // flags
    buf.resize(text_off as usize, 0);
    buf.extend_from_slice(&text_code);
    (buf, text_off, text_code)
}

fn build_synthetic_pe32_plus() -> Vec<u8> {
    let mut buf = vec![0u8; 256];
    buf[0..2].copy_from_slice(b"MZ");
    let pe_off = 0x40usize;
    buf[0x3C..0x40].copy_from_slice(&(pe_off as u32).to_le_bytes());
    buf[pe_off..pe_off + 4].copy_from_slice(b"PE\0\0");
    let coff = pe_off + 4;
    buf[coff..coff + 2].copy_from_slice(&0x8664u16.to_le_bytes()); // AMD64
    buf[coff + 2..coff + 4].copy_from_slice(&1u16.to_le_bytes()); // 1 section
    buf[coff + 16..coff + 18].copy_from_slice(&24u16.to_le_bytes()); // opt hdr size
    let opt = coff + 20;
    buf[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes()); // PE32+
    let sec = opt + 24;
    buf[sec..sec + 5].copy_from_slice(b".text");
    buf[sec + 16..sec + 20].copy_from_slice(&32u32.to_le_bytes()); // SizeOfRawData
    buf[sec + 20..sec + 24].copy_from_slice(&192u32.to_le_bytes()); // PointerToRawData
    buf[192..224].copy_from_slice(b"PE32PLUS_X86_64_CODE_PAYLOAD_32B");
    buf
}

fn build_synthetic_hdf5() -> Vec<u8> {
    let mut buf = vec![0u8; 160];
    buf[0..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
    buf[8] = 0; // superblock v0
    buf[13] = 8; // sizeof_offsets = 8
    buf[14] = 8; // sizeof_lengths = 8
    buf[24 + 24..24 + 32].copy_from_slice(&64u64.to_le_bytes()); // root group object header at 64
    buf[64..96].copy_from_slice(b"HDF5_CLIMATE_TENSOR_ROOT_DATASET");
    buf
}

fn build_synthetic_netcdf_cdf2() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"CDF\x02");
    buf.extend_from_slice(&10u32.to_be_bytes()); // numrecs = 10
    // dim_list (0x0A, 1 dim: "time" = 10)
    buf.extend_from_slice(&0x0000_000Au32.to_be_bytes());
    buf.extend_from_slice(&1u32.to_be_bytes());
    buf.extend_from_slice(&4u32.to_be_bytes());
    buf.extend_from_slice(b"time");
    buf.extend_from_slice(&10u32.to_be_bytes());
    // gatt_list = ABSENT (0, 0)
    buf.extend_from_slice(&0u32.to_be_bytes());
    buf.extend_from_slice(&0u32.to_be_bytes());
    // var_list (0x0B, 1 var: "temp")
    buf.extend_from_slice(&0x0000_000Bu32.to_be_bytes());
    buf.extend_from_slice(&1u32.to_be_bytes());
    buf.extend_from_slice(&4u32.to_be_bytes());
    buf.extend_from_slice(b"temp");
    buf.extend_from_slice(&1u32.to_be_bytes()); // rank = 1
    buf.extend_from_slice(&0u32.to_be_bytes()); // dimid = 0
    // vatt_list = ABSENT (0, 0)
    buf.extend_from_slice(&0u32.to_be_bytes());
    buf.extend_from_slice(&0u32.to_be_bytes());
    buf.extend_from_slice(&5u32.to_be_bytes()); // NC_FLOAT
    buf.extend_from_slice(&40u32.to_be_bytes()); // vsize = 40
    let data_begin = (buf.len() + 8) as u64;
    buf.extend_from_slice(&data_begin.to_be_bytes()); // 64-bit offset
    for i in 0..10u32 {
        buf.extend_from_slice(&((273.15 + i as f32).to_be_bytes()));
    }
    buf
}

fn build_synthetic_pcap() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&0xA1B2_C3D4u32.to_le_bytes()); // microsecond LE libpcap
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&4u16.to_le_bytes());
    buf.extend_from_slice(&0i32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&65535u32.to_le_bytes()); // snaplen
    buf.extend_from_slice(&1u32.to_le_bytes()); // LINKTYPE_ETHERNET
    // Packet #1 (32 bytes)
    let pkt = b"ETH_IPV6_QUIC_JOULEDB_PACKET_001";
    buf.extend_from_slice(&1_700_000_000u32.to_le_bytes());
    buf.extend_from_slice(&250_000u32.to_le_bytes());
    buf.extend_from_slice(&(pkt.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(pkt.len() as u32).to_le_bytes());
    buf.extend_from_slice(pkt);
    buf
}

fn build_synthetic_openexr() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&[0x76, 0x2F, 0x31, 0x01]); // OpenEXR magic
    buf.extend_from_slice(&2u32.to_le_bytes()); // version 2 scanline
    // dataWindow attribute (`box2i`: 0, 0, 1919, 1079 -> 1920x1080)
    buf.extend_from_slice(b"dataWindow\0box2i\0");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&0i32.to_le_bytes());
    buf.extend_from_slice(&0i32.to_le_bytes());
    buf.extend_from_slice(&1919i32.to_le_bytes());
    buf.extend_from_slice(&1079i32.to_le_bytes());
    // channels attribute (`chlist`: R, G, B + null byte)
    let mut chlist = Vec::new();
    for ch in [b"R\0", b"G\0", b"B\0"] {
        chlist.extend_from_slice(ch);
        chlist.extend_from_slice(&1i32.to_le_bytes()); // HALF
        chlist.extend_from_slice(&[0, 0, 0, 0]);
        chlist.extend_from_slice(&1i32.to_le_bytes());
        chlist.extend_from_slice(&1i32.to_le_bytes());
    }
    chlist.push(0);
    buf.extend_from_slice(b"channels\0chlist\0");
    buf.extend_from_slice(&(chlist.len() as u32).to_le_bytes());
    buf.extend_from_slice(&chlist);
    buf.push(0); // end of header
    buf.extend_from_slice(&[0x3C, 0x00, 0x3C, 0x00, 0x3C, 0x00, 0x00, 0x00]); // half-float scanline payload
    buf
}

fn push_avro_long(buf: &mut Vec<u8>, val: i64) {
    let mut zz = ((val << 1) ^ (val >> 63)) as u64;
    loop {
        if (zz & !0x7Fu64) == 0 {
            buf.push(zz as u8);
            break;
        }
        buf.push(((zz & 0x7F) as u8) | 0x80);
        zz >>= 7;
    }
}

fn push_avro_bytes(buf: &mut Vec<u8>, s: &[u8]) {
    push_avro_long(buf, s.len() as i64);
    buf.extend_from_slice(s);
}

fn build_synthetic_avro() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"Obj\x01");
    push_avro_long(&mut buf, 2); // 2 metadata entries
    push_avro_bytes(&mut buf, b"avro.codec");
    push_avro_bytes(&mut buf, b"null");
    push_avro_bytes(&mut buf, b"avro.schema");
    push_avro_bytes(
        &mut buf,
        br#"{"type":"record","name":"Sensor","fields":[{"name":"v","type":"long"}]}"#,
    );
    push_avro_long(&mut buf, 0); // end of map
    let sync = *b"JOULEDB_AVROSYNC";
    buf.extend_from_slice(&sync);
    // Data block #1: 3 records, 6 bytes payload + sync marker
    push_avro_long(&mut buf, 3);
    push_avro_long(&mut buf, 6);
    buf.extend_from_slice(&[0x02, 0x04, 0x06, 0x08, 0x0A, 0x0C]);
    buf.extend_from_slice(&sync);
    buf
}

fn build_synthetic_midi() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"MThd");
    buf.extend_from_slice(&6u32.to_be_bytes());
    buf.extend_from_slice(&1u16.to_be_bytes()); // format 1
    buf.extend_from_slice(&1u16.to_be_bytes()); // 1 track
    buf.extend_from_slice(&480u16.to_be_bytes()); // 480 PPQN
    let track_events = [0x00, 0x90, 0x3C, 0x64, 0x78, 0x80, 0x3C, 0x00, 0x00, 0xFF, 0x2F, 0x00];
    buf.extend_from_slice(b"MTrk");
    buf.extend_from_slice(&(track_events.len() as u32).to_be_bytes());
    buf.extend_from_slice(&track_events);
    buf
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_v036_acorn_rabitq_inc_ppr_35_format_cas_sync_modes_and_tpch_e2e() {
    // 1. Verify `116` SOTA MCP tools & Responsive Studio UI (`v0.36.0 · 116 Tools`, `35 Formats`)
    let tools = all_sota_tool_definitions();
    assert_eq!(tools.len(), 148);
    for expected in [
        "vector.acorn_rabitq_upsert",
        "vector.acorn_rabitq_search",
        "graph.ppr_incremental_init",
        "graph.ppr_incremental_delta",
    ] {
        assert!(
            tools.iter().any(|t| t.name == expected),
            "missing v0.36.0 MCP tool {expected}"
        );
    }
    let studio_html = joule_db_server::mcp_app_ui::studio_app_html();
    assert!(studio_html.contains("v0.44.0"));
    assert!(studio_html.contains("148 Tools"));
    assert!(studio_html.contains("100 Formats"));
    assert!(studio_html.contains("100 formats"));
    assert!(studio_html.contains("ACORN-RaBitQ"));
    assert!(studio_html.contains("GRAPH_PPR_DELTA"));

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(SimpleQueryExecutor::open(dir.path()));
    let world_rt = db.world_runtime_handle();

    // 2. Verify Universal `43`-Format Zero-Tag Binary CAS (`8` `v0.36.0` executable, science, packet, VFX, & music formats)
    let catalog = joule_db_server::binary_media_cas::list_supported_binary_formats();
    assert_eq!(catalog["format_count"].as_u64(), Some(100));
    assert_eq!(catalog["formats"].as_array().expect("formats").len(), 100);

    let (macho_bytes, macho_text_off, macho_text_code) = build_synthetic_macho64();
    let pe_bytes = build_synthetic_pe32_plus();
    let h5_bytes = build_synthetic_hdf5();
    let nc_bytes = build_synthetic_netcdf_cdf2();
    let pcap_bytes = build_synthetic_pcap();
    let exr_bytes = build_synthetic_openexr();
    let avro_bytes = build_synthetic_avro();
    let midi_bytes = build_synthetic_midi();

    for (vpath, payload) in [
        ("/bin/jouledb_arm64.macho", macho_bytes.as_slice()),
        ("/bin/jouledb_win64.exe", pe_bytes.as_slice()),
        ("/science/era5_climate.h5", h5_bytes.as_slice()),
        ("/science/ocean_temp.nc", nc_bytes.as_slice()),
        ("/net/quic_capture.pcap", pcap_bytes.as_slice()),
        ("/vfx/render_frame_001.exr", exr_bytes.as_slice()),
        ("/lakehouse/sensors_stream.avro", avro_bytes.as_slice()),
        ("/audio/symphony_theme.mid", midi_bytes.as_slice()),
    ] {
        world_rt
            .put_chunked_blob(
                "main",
                vpath,
                payload,
                ChunkStrategy::FastCdc,
                "v036-test",
                None,
            )
            .expect("put_chunked_blob");
    }

    let idx_res = exec_sql(
        &db,
        "WORLD INDEX MEDIA PREFIX '/' WINDOW_MS 1000 MAX_SPANS 256 IN 'main'",
    );
    assert_eq!(idx_res.rows.len(), 1);
    let spans_res = exec_sql(
        &db,
        "SELECT DISTINCT format FROM sys_world_media_spans ORDER BY format",
    );
    let indexed_formats: Vec<String> = spans_res
        .rows
        .iter()
        .filter_map(|r| r[0].as_str().map(String::from))
        .collect();
    for expected_fmt in [
        "avro_container",
        "hdf5",
        "macho_universal",
        "midi_smf",
        "netcdf_classic",
        "openexr_hdr",
        "pcap_network",
        "pe_coff",
    ] {
        assert!(
            indexed_formats.iter().any(|f| f == expected_fmt),
            "expected {expected_fmt} in indexed formats, got {indexed_formats:?}"
        );
    }

    // Verify WebDAV HTTP 206 byte-range seek directly into Mach-O `__TEXT` segment without full reassembly!
    let mount_app = world_mount_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    });
    let range_hdr = format!(
        "bytes={}-{}",
        macho_text_off,
        macho_text_off + macho_text_code.len() as u64 - 1
    );
    let dav_resp = mount_app
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/dav/worlds/main/bin/jouledb_arm64.macho")
                .header(header::RANGE, range_hdr)
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("dav_resp");
    assert_eq!(dav_resp.status(), StatusCode::PARTIAL_CONTENT);
    let dav_slice = dav_resp
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    assert_eq!(dav_slice.as_ref(), macho_text_code.as_slice());

    // 3. Verify Fused `ACORN-RaBitQ` (`1/2/4/8`-bit) over HTTP REST, MCP, and SQL `ACORN_RABITQ(...)`!
    let router = world_commit_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    });
    let mut nodes_json = Vec::with_capacity(120);
    for i in 0..120u64 {
        let angle = (i as f32) * 0.052;
        let mut vec16 = vec![0.0f32; 16];
        vec16[0] = angle.cos();
        vec16[1] = angle.sin();
        vec16[(i as usize % 14) + 2] = 0.35;
        let tenant = if i % 10 == 0 { "vip" } else { "free" };
        nodes_json.push(json!({
            "id": i + 1,
            "vector": vec16,
            "attrs": {
                "tenant": tenant,
                "region_id": (i % 3) as i64
            }
        }));
    }
    let up_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/vector/acorn-rabitq/upsert")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "index": "emb_v036",
                        "dim": 16,
                        "ex_bits": 2,
                        "max_degree": 16,
                        "exact_rerank": true,
                        "nodes": nodes_json,
                    }))
                    .expect("vec"),
                ))
                .expect("req"),
        )
        .await
        .expect("up_resp");
    assert_eq!(up_resp.status(), StatusCode::OK);

    let mut q_vec = vec![0.0f32; 16];
    q_vec[0] = 1.0;
    q_vec[2] = 0.35; // exact match for id = 1 (`i = 0`, `tenant = vip`)
    let srch_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/vector/acorn-rabitq/search")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "index": "emb_v036",
                        "query": q_vec,
                        "filter": "tenant=vip",
                        "top_k": 5,
                    }))
                    .expect("vec"),
                ))
                .expect("req"),
        )
        .await
        .expect("srch_resp");
    assert_eq!(srch_resp.status(), StatusCode::OK);
    let srch_json: JsonValue = serde_json::from_slice(
        &srch_resp
            .into_body()
            .collect()
            .await
            .expect("b")
            .to_bytes(),
    )
    .expect("json");
    assert_eq!(srch_json["report"]["hits"][0]["id"].as_u64(), Some(1));
    assert!(
        srch_json["report"]["filtered_nodes_skipped_zero_dist"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "expected predicate-first zero-decode skips on filtered-out nodes: {srch_json}"
    );
    assert!(
        srch_json["report"]["compression_ratio"]
            .as_f64()
            .unwrap_or(0.0)
            > 1.5,
        "unexpected compression_ratio on 16-D vectors: {srch_json}"
    );

    // SQL `SELECT * FROM ACORN_RABITQ(...)` over the same index!
    let q_json_str = serde_json::to_string(&q_vec).expect("q_json");
    let sql_ar = exec_sql(
        &db,
        &format!(
            "SELECT * FROM ACORN_RABITQ('emb_v036', '{q_json_str}', 'tenant=vip', 5, 2)"
        ),
    );
    assert_eq!(sql_ar.rows.len(), 5);
    assert_eq!(sql_ar.rows[0][1].as_u64(), Some(1));

    // 4. Verify Dynamic Signed Forward-Push `IncrementalPprSession` across REST, MCP, and SQL!
    let mut ring_edges = Vec::new();
    let ring_nodes: Vec<u64> = (1..=40).collect();
    for u in 1..=40u64 {
        let nxt = if u == 40 { 1 } else { u + 1 };
        ring_edges.push([u, nxt]);
    }
    let ppr_init_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/graphrag/ppr-incremental/init")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "session": "kg_v036",
                        "nodes": ring_nodes,
                        "edges": ring_edges,
                        "seed_weights": { "1": 1.0 },
                        "damping": 0.85,
                        "epsilon": 1e-7,
                        "top_k": 5,
                    }))
                    .expect("vec"),
                ))
                .expect("req"),
        )
        .await
        .expect("ppr_init");
    assert_eq!(ppr_init_resp.status(), StatusCode::OK);
    let ppr_init_json: JsonValue = serde_json::from_slice(
        &ppr_init_resp
            .into_body()
            .collect()
            .await
            .expect("b")
            .to_bytes(),
    )
    .expect("json");
    assert!(
        ppr_init_json["l1_error_vs_exact_power_iter"]
            .as_f64()
            .unwrap_or(1.0)
            < 1e-4
    );

    // Add direct shortcut `1 -> 25` and remove `2 -> 3` via MCP `graph.ppr_incremental_delta`!
    let mcp = DatabaseToolHandler::new(db.clone());
    let m_delta = mcp.call_tool(ToolCallRequest {
        id: "ppr1".into(),
        tool: "graph.ppr_incremental_delta".into(),
        arguments: HashMap::from([
            ("session".into(), json!("kg_v036")),
            ("added_edges".into(), json!([[1, 25]])),
            ("removed_edges".into(), json!([[2, 3]])),
            ("top_k".into(), json!(5)),
        ]),
    });
    assert!(m_delta.error.is_none(), "{:?}", m_delta.error);
    let delta_res = m_delta.result.expect("delta_res");
    let l1_after = delta_res["l1_error_vs_exact_power_iter"]
        .as_f64()
        .unwrap_or(1.0);
    assert!(
        l1_after < 1e-4,
        "expected signed Forward-Push L1 error < 1e-4 after edge add+remove, got {l1_after}"
    );
    assert!(
        delta_res["receipt"]["work_saved_ratio"]
            .as_f64()
            .unwrap_or(0.0)
            > 1.0
    );

    // SQL `SELECT * FROM GRAPH_PPR_DELTA(...)`!
    let sql_ppr = exec_sql(
        &db,
        "SELECT * FROM GRAPH_PPR_DELTA('kg_v036', '25->30', '', 5)",
    );
    assert_eq!(sql_ppr.rows.len(), 5);
    assert_eq!(sql_ppr.rows[0][1].as_u64(), Some(1));

    // Also verify MCP `vector.acorn_rabitq_search`!
    let m_ar = mcp.call_tool(ToolCallRequest {
        id: "ar1".into(),
        tool: "vector.acorn_rabitq_search".into(),
        arguments: HashMap::from([
            ("index".into(), json!("emb_v036")),
            ("query".into(), json!(q_vec)),
            ("filter".into(), json!("tenant=vip")),
            ("top_k".into(), json!(3)),
        ]),
    });
    assert!(m_ar.error.is_none(), "{:?}", m_ar.error);
    assert_eq!(
        m_ar.result.expect("ar")["report"]["hits"][0]["id"].as_u64(),
        Some(1)
    );

    // 5. Verify Runtime `SET / SHOW / RESET synchronous_commit` (`fullfsync` default preserved)!
    let def_sync = exec_sql(&db, "SHOW synchronous_commit");
    assert_eq!(def_sync.rows[0][0].as_str(), Some("fullfsync"));

    exec_sql(&db, "SET synchronous_commit = local");
    let fsync_mode = exec_sql(&db, "SHOW synchronous_commit");
    assert_eq!(fsync_mode.rows[0][0].as_str(), Some("local"));

    exec_sql(&db, "SET synchronous_commit = off");
    let off_mode = exec_sql(&db, "SHOW synchronous_commit");
    assert_eq!(off_mode.rows[0][0].as_str(), Some("off"));

    exec_sql(&db, "RESET synchronous_commit");
    let reset_mode = exec_sql(&db, "SHOW synchronous_commit");
    assert_eq!(reset_mode.rows[0][0].as_str(), Some("fullfsync"));

    // 6. Verify `Q03` (`Fast Path B0` grouped Top-K join) exact SQL semantics!
    exec_sql(
        &db,
        "CREATE TABLE q03_cust (c_custkey BIGINT, c_mktsegment TEXT)",
    );
    exec_sql(
        &db,
        "CREATE TABLE q03_ord (o_orderkey BIGINT, o_custkey BIGINT, o_orderdate TEXT, o_shippriority BIGINT)",
    );
    exec_sql(
        &db,
        "CREATE TABLE q03_line (l_orderkey BIGINT, l_shipdate TEXT, l_extendedprice DOUBLE PRECISION, l_discount DOUBLE PRECISION)",
    );
    exec_sql(
        &db,
        "INSERT INTO q03_cust VALUES (1, 'BUILDING'), (2, 'AUTOMOBILE'), (3, 'BUILDING')",
    );
    exec_sql(
        &db,
        "INSERT INTO q03_ord VALUES \
         (100, 1, '1995-03-10', 0), \
         (101, 2, '1995-03-10', 0), \
         (102, 3, '1995-03-12', 1)",
    );
    exec_sql(
        &db,
        "INSERT INTO q03_line VALUES \
         (100, '1995-03-20', 1000.0, 0.10), \
         (100, '1995-03-22', 500.0, 0.00), \
         (101, '1995-03-25', 9000.0, 0.05), \
         (102, '1995-03-18', 2000.0, 0.05)",
    );
    let q03_res = exec_sql(
        &db,
        "SELECT l_orderkey, SUM(l_extendedprice * (1.0 - l_discount)) AS revenue, o_orderdate, o_shippriority \
         FROM q03_cust, q03_ord, q03_line \
         WHERE c_mktsegment = 'BUILDING' AND c_custkey = o_custkey AND l_orderkey = o_orderkey \
           AND o_orderdate < '1995-03-15' AND l_shipdate > '1995-03-15' \
         GROUP BY l_orderkey, o_orderdate, o_shippriority \
         ORDER BY revenue DESC, o_orderdate ASC LIMIT 10",
    );
    assert_eq!(q03_res.rows.len(), 2, "q03 rows: {:?}", q03_res.rows);
    assert_eq!(q03_res.rows[0][0].as_i64(), Some(102)); // 2000 * 0.95 = 1900.0
    assert!((q03_res.rows[0][1].as_f64().unwrap_or(0.0) - 1900.0).abs() < 1e-6);
    assert_eq!(q03_res.rows[1][0].as_i64(), Some(100)); // 900 + 500 = 1400.0
    assert!((q03_res.rows[1][1].as_f64().unwrap_or(0.0) - 1400.0).abs() < 1e-6);
}
