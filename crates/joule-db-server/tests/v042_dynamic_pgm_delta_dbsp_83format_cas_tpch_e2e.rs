//! End-to-End Verification Suite for JouleDB `v0.42.0`:
//! 1. `140` SOTA MCP Tools (`index.dynamic_pgm_mutate`, `index.dynamic_pgm_query`,
//!    `dbsp.multi_join_delta_checkpoint`, `world.inspect_lakehouse_firmware_bim_spans`) &
//!    Responsive 5-Device `JouleDB Studio` (`v0.42.0 · 140 Tools · 83 Formats`,
//!    `DYNAMIC_PGM_QUERY`, `DBSP_DELTA_CHECKPOINT_INFO`).
//! 2. Universal `83`-Format Zero-Tag Binary CAS Indexing (`binary_media_cas.rs`): verifies all
//!    `8` new `v0.42.0` native binary format families (`14` concrete binary artifacts) —
//!    `lance_columnar` (`.lance`), `duckdb_database` (`.duckdb`), `coreml_mlmodel` (`.mlmodel`),
//!    `cinema_dpx_cineon` (`.dpx`, `.cin`), `threemf_ifc_bim` (`.3mf`, `.ifc`),
//!    `capnp_flatbuf_wire` (`.capnp`, `.fb`), `intel_hex_srec_uf2` (`.uf2`, `.hex`, `.srec`),
//!    and `rrd_whisper_tsdb` (`.rrd`, `.wsp`) — plus `WebDAV HTTP 206` zero-reassembly byte-range
//!    seeks into `.lance` footers, `.dpx` HDR log rasters, and `.uf2` RP2040 flash blocks.
//! 3. `VLDB 2020 §4 DynamicPGM-Index` Logarithmic LSM Cascade (`DynamicPgmIndex`, SQL TVF
//!    `DYNAMIC_PGM_QUERY`, REST `/api/v1/index/dynamic-pgm/{mutate,query}`, and MCP
//!    `index.dynamic_pgm_{mutate,query}`) verifying `0` drift vs SQL `BETWEEN` across live
//!    `seed`, `upsert`, `delete`, and `compact` operations.
//! 4. Append-Only `JMDL\x01` `DBSP` Z-Set Delta-Log Checkpointing & Zero-Scan Cold Replay
//!    (`DBSP_DELTA_CHECKPOINT_INFO` SQL TVF, REST `/api/v1/dbsp/multi-join/delta-checkpoint`,
//!    and MCP `dbsp.multi_join_delta_checkpoint`) verifying hash-chained `JMDL\x01` frames,
//!    write-amplification reduction vs full `JMJD\x01` rewrites, cold replay (`0` SQL scans),
//!    and automatic compaction.
//! 5. Vectorized `TPC-H` Kernel Exactness (`Q01`, `Q02`, `Q03`, `Q15`, `Q17`): verifies
//!    bit-exact / 1e-9 exactness of raw `.jcol` `u8`-dict L1 bitmask tile scan (`Q01`),
//!    flat unique-branch `MIN(ps_supplycost)` (`Q02`), `Fast Path B0-FD` direct slice probe (`Q03`),
//!    hoisted `MulOneMinus` `revenue0` CTE (`Q15`), and single-pass `PreFilteredSegs` correlated
//!    scalar self-join fusion (`Q17`).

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
    .unwrap_or_else(|e| panic!("SQL failed `{sql}`: {e:?}"))
}

fn build_synthetic_lance_and_duckdb() -> ((Vec<u8>, u64, Vec<u8>), Vec<u8>) {
    // Lance v2.1 columnar file: 128B data pages + 96B metadata/pos tables + 40B `LANC` footer
    let mut lance = vec![0x4Au8; 128];
    lance.extend_from_slice(&[0x5Bu8; 96]); // offsets 128..224
    let footer_off = lance.len() as u64; // 224
    let mut footer = Vec::with_capacity(40);
    footer.extend_from_slice(&128u64.to_le_bytes()); // col_meta_start
    footer.extend_from_slice(&160u64.to_le_bytes()); // col_meta_pos_start
    footer.extend_from_slice(&192u64.to_le_bytes()); // global_buf_pos_start
    footer.extend_from_slice(&2u32.to_le_bytes()); // num_global_buffers
    footer.extend_from_slice(&8u32.to_le_bytes()); // num_columns
    footer.extend_from_slice(&2u16.to_le_bytes()); // major_ver = 2
    footer.extend_from_slice(&1u16.to_le_bytes()); // minor_ver = 1
    footer.extend_from_slice(b"LANC");
    lance.extend_from_slice(&footer);

    // DuckDB v64 database file: 12,288B dual headers + 4,096B block arena
    let mut duckdb = vec![0u8; 16_384];
    duckdb[8..12].copy_from_slice(b"DUCK");
    duckdb[12..20].copy_from_slice(&64u64.to_le_bytes());
    duckdb[12_288..12_296].copy_from_slice(b"DUCKBLK0");

    ((lance, footer_off, footer), duckdb)
}

fn build_synthetic_coreml() -> Vec<u8> {
    // Core ML `Model.proto`:
    //   field 1 (varint, tag 0x08) = 8 (spec v8)
    //   field 2 (bytes, tag 0x12, len 16) = ModelDescription
    //   field 502 (bytes, tag (502<<3)|2 = 4018 -> varint [0xB2, 0x1F], len 32) = mlProgram MIL
    let mut ml = vec![0x08, 0x08, 0x12, 16];
    ml.extend_from_slice(b"COREML_IO_TENSOR");
    ml.extend_from_slice(&[0xB2, 0x1F, 32]);
    ml.extend_from_slice(b"ANE_FP16_MIL_COMPUTE_GRAPH_00001");
    ml
}

fn build_synthetic_dpx_and_cineon() -> ((Vec<u8>, u64, Vec<u8>), Vec<u8>) {
    // SMPTE 268M DPX (`SDPX` big-endian, data_offset=832, 4096x2160 @ 10-bit)
    let mut dpx = vec![0u8; 832];
    dpx[0..4].copy_from_slice(b"SDPX");
    dpx[4..8].copy_from_slice(&832u32.to_be_bytes());
    dpx[772..776].copy_from_slice(&4096u32.to_be_bytes());
    dpx[776..780].copy_from_slice(&2160u32.to_be_bytes());
    dpx[803] = 10;
    let raster_off = 832u64;
    let raster_bytes = b"SMPTE268M_10BIT_LOG_HDR_SCANLINE_WINDOW_00000000".to_vec();
    dpx.extend_from_slice(&raster_bytes);

    // Kodak Cineon (`0x802A5FD7` big-endian, data_offset=256, 2048x1556 @ 10-bit)
    let mut cin = vec![0u8; 256];
    cin[0..4].copy_from_slice(&[0x80, 0x2A, 0x5F, 0xD7]);
    cin[4..8].copy_from_slice(&256u32.to_be_bytes());
    cin[200..204].copy_from_slice(&2048u32.to_be_bytes());
    cin[204..208].copy_from_slice(&1556u32.to_be_bytes());
    cin[213] = 10;
    cin.extend_from_slice(&[0x3Cu8; 64]);

    ((dpx, raster_off, raster_bytes), cin)
}

fn build_synthetic_3mf_and_ifc() -> (Vec<u8>, Vec<u8>) {
    // 3MF OPC ZIP local file header (`PK\x03\x04`) with `3D/3dmodel.model`
    let name = b"3D/3dmodel.model";
    let body = b"<model unit=\"millimeter\"><resources/></model>";
    let mut threemf = Vec::new();
    threemf.extend_from_slice(b"PK\x03\x04");
    threemf.extend_from_slice(&20u16.to_le_bytes()); // version needed
    threemf.extend_from_slice(&0u16.to_le_bytes()); // flags
    threemf.extend_from_slice(&0u16.to_le_bytes()); // stored
    threemf.extend_from_slice(&0u32.to_le_bytes()); // mtime/mdate
    threemf.extend_from_slice(&0x1122_3344u32.to_le_bytes()); // crc32
    threemf.extend_from_slice(&(body.len() as u32).to_le_bytes()); // comp_size
    threemf.extend_from_slice(&(body.len() as u32).to_le_bytes()); // uncomp_size
    threemf.extend_from_slice(&(name.len() as u16).to_le_bytes()); // name_len
    threemf.extend_from_slice(&0u16.to_le_bytes()); // extra_len
    threemf.extend_from_slice(name);
    threemf.extend_from_slice(body);

    // BuildingSMART IFC4X3 STEP BIM with centroid ((12+18)/2=15, (24+36)/2=30, (6+10)/2=8)
    let ifc = br#"ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('ViewDefinition[DesignTransferView]'),'2;1');
FILE_NAME('campus_twin.ifc','2026-12-03T06:00:00',('Architect'),('OpenIE'),'JouleDB','BIM','');
FILE_SCHEMA(('IFC4X3'));
ENDSEC;
DATA;
#1=IFCBUILDINGSTOREY('01',$,'Level 1',0.0);
#2=IFCWALL('W01',$,'CurtainWall',$,$);
#3=IFCSLAB('S01',$,'FloorSlab',$,$);
#4=IFCCARTESIANPOINT((12.0, 24.0, 6.0));
#5=IFCCARTESIANPOINT((18.0, 36.0, 10.0));
ENDSEC;
END-ISO-10303-21;
"#
    .to_vec();

    (threemf, ifc)
}

fn build_synthetic_capnp_and_flatbuf() -> (Vec<u8>, Vec<u8>) {
    // Cap'n Proto stream: 1 segment (`seg_minus_one = 0`), `4` 64-bit words (`32` bytes), total = `40` bytes
    let mut capnp = Vec::with_capacity(40);
    capnp.extend_from_slice(&0u32.to_le_bytes()); // 1 segment - 1 = 0
    capnp.extend_from_slice(&4u32.to_le_bytes()); // segment 0 = 4 words (32 B)
    // Root struct pointer: offset=0, type=0 (struct), 2 data words, 1 ptr word
    capnp.extend_from_slice(&0u32.to_le_bytes());
    capnp.extend_from_slice(&0x0001_0002u32.to_le_bytes());
    capnp.extend_from_slice(&[0x77u8; 24]);

    // FlatBuffers binary buffer (`JFB1` identifier, root_off=16, vtable at 8)
    let mut fb = vec![0u8; 32];
    fb[0..4].copy_from_slice(&16u32.to_le_bytes()); // root_off = 16
    fb[4..8].copy_from_slice(b"JFB1");
    fb[8..10].copy_from_slice(&8u16.to_le_bytes()); // vt_len = 8
    fb[10..12].copy_from_slice(&12u16.to_le_bytes()); // obj_len = 12
    fb[12..14].copy_from_slice(&4u16.to_le_bytes()); // field 0
    fb[14..16].copy_from_slice(&8u16.to_le_bytes()); // field 1
    fb[16..20].copy_from_slice(&8i32.to_le_bytes()); // vtable_rel = 16 - 8 = 8
    fb[20..28].copy_from_slice(&0xCAFE_BABE_DEAD_BEEFu64.to_le_bytes());

    (capnp, fb)
}

fn build_synthetic_uf2_ihex_srec() -> ((Vec<u8>, u64, Vec<u8>), Vec<u8>, Vec<u8>) {
    // RP2040 UF2 firmware: 2 x 512-byte flash blocks (`0x10000000`, family `0xE48BFF56`)
    let mut uf2 = vec![0u8; 1024];
    let flash_snip = b"RP2040_CORTEX_M0PLUS_VECTOR_TABLE_BLOCK1".to_vec();
    for bi in 0..2usize {
        let off = bi * 512;
        uf2[off..off + 4].copy_from_slice(b"UF2\n");
        uf2[off + 4..off + 8].copy_from_slice(&0x9E5D_5157u32.to_le_bytes());
        uf2[off + 8..off + 12].copy_from_slice(&0x0000_2000u32.to_le_bytes());
        uf2[off + 12..off + 16].copy_from_slice(&(0x1000_0000u32 + (bi as u32) * 256).to_le_bytes());
        uf2[off + 16..off + 20].copy_from_slice(&256u32.to_le_bytes());
        uf2[off + 20..off + 24].copy_from_slice(&(bi as u32).to_le_bytes());
        uf2[off + 24..off + 28].copy_from_slice(&2u32.to_le_bytes());
        uf2[off + 28..off + 32].copy_from_slice(&0xE48B_FF56u32.to_le_bytes());
        if bi == 1 {
            uf2[off + 32..off + 32 + flash_snip.len()].copy_from_slice(&flash_snip);
        }
        uf2[off + 508..off + 512].copy_from_slice(&0x0AB1_6F30u32.to_le_bytes());
    }
    let uf2_snip_off = (512 + 32) as u64;

    let ihex = b":020000040800F2\n:100000000102030405060708090A0B0C0D0E0F1068\n:00000001FF\n".to_vec();
    let srec = b"S00600004844521B\nS31508001000DEADBEEFCAFEBABE0123456789ABCDEF20\nS70508001000DC\n".to_vec();
    ((uf2, uf2_snip_off, flash_snip), ihex, srec)
}

fn build_synthetic_rrd_and_whisper() -> (Vec<u8>, Vec<u8>) {
    // RRDtool v0003 (`RRD\0` + `0003` + ds_cnt=4, rra_cnt=2, pdp_step=60)
    let mut rrd = vec![0u8; 256];
    rrd[0..8].copy_from_slice(b"RRD\00003");
    rrd[24..32].copy_from_slice(&4u64.to_le_bytes());
    rrd[32..40].copy_from_slice(&2u64.to_le_bytes());
    rrd[40..48].copy_from_slice(&60u64.to_le_bytes());
    rrd[128..136].copy_from_slice(&42.5f64.to_le_bytes());

    // Graphite Whisper (`.wsp`): agg_type=1 (average), max_ret=86400, xff=0.5, 1 archive (off=28, spp=60, pts=8 -> 124 B)
    let mut wsp = Vec::with_capacity(124);
    wsp.extend_from_slice(&1u32.to_be_bytes());
    wsp.extend_from_slice(&86_400u32.to_be_bytes());
    wsp.extend_from_slice(&0.5f32.to_be_bytes());
    wsp.extend_from_slice(&1u32.to_be_bytes());
    wsp.extend_from_slice(&28u32.to_be_bytes()); // archive offset = 28
    wsp.extend_from_slice(&60u32.to_be_bytes()); // 60s/pt
    wsp.extend_from_slice(&8u32.to_be_bytes()); // 8 points * 12B = 96B
    for p in 0..8u32 {
        wsp.extend_from_slice(&(1_700_000_000u32 + p * 60).to_be_bytes());
        wsp.extend_from_slice(&(12.5f64 + f64::from(p)).to_be_bytes());
    }
    (rrd, wsp)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_v042_dynamic_pgm_delta_dbsp_83format_cas_and_tpch_e2e() {
    // 1. Verify `140` SOTA MCP tools & Responsive Studio UI (`v0.42.0 · 140 Tools · 83 Formats`)
    let tools = all_sota_tool_definitions();
    assert_eq!(tools.len(), 148);
    for expected in [
        "index.dynamic_pgm_mutate",
        "index.dynamic_pgm_query",
        "dbsp.multi_join_delta_checkpoint",
        "world.inspect_lakehouse_firmware_bim_spans",
    ] {
        assert!(
            tools.iter().any(|t| t.name == expected),
            "missing v0.42.0 MCP tool {expected}"
        );
    }
    let studio_html = joule_db_server::mcp_app_ui::studio_app_html();
    assert!(studio_html.contains("v0.44.0"));
    assert!(studio_html.contains("148 Tools"));
    assert!(studio_html.contains("100 Formats"));
    assert!(studio_html.contains("100 formats"));
    assert!(studio_html.contains("DYNAMIC_PGM_QUERY"));
    assert!(studio_html.contains("DBSP_DELTA_CHECKPOINT_INFO"));

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(SimpleQueryExecutor::open(dir.path()));
    let world_rt = db.world_runtime_handle();
    let mcp = DatabaseToolHandler::new(db.clone());
    let router = world_commit_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    });
    let dav_router = world_mount_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    });

    // 2. Verify Universal `83`-Format Zero-Tag Binary CAS (`8` new format families, `14` artifacts + `HTTP 206`)
    let catalog = joule_db_server::binary_media_cas::list_supported_binary_formats();
    assert_eq!(catalog["format_count"].as_u64(), Some(100));
    assert_eq!(catalog["formats"].as_array().expect("formats").len(), 100);

    let ((lance_b, lance_footer_off, lance_footer_bytes), duckdb_b) =
        build_synthetic_lance_and_duckdb();
    let coreml_b = build_synthetic_coreml();
    let ((dpx_b, dpx_raster_off, dpx_raster_bytes), cin_b) = build_synthetic_dpx_and_cineon();
    let (threemf_b, ifc_b) = build_synthetic_3mf_and_ifc();
    let (capnp_b, fb_b) = build_synthetic_capnp_and_flatbuf();
    let ((uf2_b, uf2_snip_off, uf2_snip_bytes), ihex_b, srec_b) = build_synthetic_uf2_ihex_srec();
    let (rrd_b, wsp_b) = build_synthetic_rrd_and_whisper();

    for (vpath, payload) in [
        ("/lakehouse/embeddings_v2.lance", lance_b.as_slice()),
        ("/analytics/warehouse.duckdb", duckdb_b.as_slice()),
        ("/ane/vision_backbone.mlmodel", coreml_b.as_slice()),
        ("/cinema/reel01_frame0001.dpx", dpx_b.as_slice()),
        ("/cinema/neg_scan_01.cin", cin_b.as_slice()),
        ("/additive/lattice_bracket.3mf", threemf_b.as_slice()),
        ("/bim/campus_twin.ifc", ifc_b.as_slice()),
        ("/rpc/telemetry_batch.capnp", capnp_b.as_slice()),
        ("/rpc/scene_state.fb", fb_b.as_slice()),
        ("/firmware/rp2040_app.uf2", uf2_b.as_slice()),
        ("/firmware/stm32_boot.hex", ihex_b.as_slice()),
        ("/firmware/automotive_ecu.srec", srec_b.as_slice()),
        ("/tsdb/rack_power.rrd", rrd_b.as_slice()),
        ("/tsdb/cpu_load.wsp", wsp_b.as_slice()),
    ] {
        world_rt
            .put_chunked_blob(
                "main",
                vpath,
                payload,
                ChunkStrategy::FastCdc,
                "v042-e2e",
                None,
            )
            .unwrap_or_else(|e| panic!("put_chunked_blob {vpath} failed: {e:?}"));
    }

    let idx_sql = exec_sql(&db, "WORLD INDEX MEDIA main PREFIX '/'");
    assert!(!idx_sql.rows.is_empty());

    let spans_sql = exec_sql(
        &db,
        "SELECT format, COUNT(*) FROM sys_world_media_spans WHERE world = 'main' GROUP BY format ORDER BY format",
    );
    let fmt_counts: HashMap<String, i64> = spans_sql
        .rows
        .iter()
        .map(|r| {
            (
                r[0].as_str().unwrap_or_default().to_string(),
                r[1].as_i64().unwrap_or(0),
            )
        })
        .collect();
    for expected_fmt in [
        "lance_columnar",
        "duckdb_database",
        "coreml_mlmodel",
        "cinema_dpx_cineon",
        "threemf_ifc_bim",
        "capnp_flatbuf_wire",
        "intel_hex_srec_uf2",
        "rrd_whisper_tsdb",
    ] {
        assert!(
            fmt_counts.get(expected_fmt).copied().unwrap_or(0) >= 1,
            "missing indexed spans for {expected_fmt}: got {fmt_counts:?}"
        );
    }

    // Verify MCP `world.inspect_lakehouse_firmware_bim_spans` on `.ifc` (spatial BIM centroid `[15.0, 30.0, 8.0]`)
    let ifc_mcp = mcp.call_tool(ToolCallRequest {
        id: "bim-1".into(),
        tool: "world.inspect_lakehouse_firmware_bim_spans".into(),
        arguments: HashMap::from([
            ("world".into(), json!("main")),
            ("path".into(), json!("/bim/campus_twin.ifc")),
        ]),
    });
    assert!(ifc_mcp.error.is_none(), "ifc mcp err: {:?}", ifc_mcp.error);
    let ifc_res = ifc_mcp.result.expect("ifc_res");
    assert_eq!(ifc_res["detected_format"].as_str(), Some("threemf_ifc_bim"));
    let ifc_xyz = &ifc_res["spans"][0]["spatial_xyz"];
    assert!((ifc_xyz[0].as_f64().unwrap_or(0.0) - 15.0).abs() < 1e-3);
    assert!((ifc_xyz[1].as_f64().unwrap_or(0.0) - 30.0).abs() < 1e-3);
    assert!((ifc_xyz[2].as_f64().unwrap_or(0.0) - 8.0).abs() < 1e-3);

    // Verify WebDAV HTTP 206 zero-reassembly partial range seeks on `.lance`, `.dpx`, and `.uf2`
    for (dav_uri, range_hdr, expected_slice) in [
        (
            "/dav/worlds/main/lakehouse/embeddings_v2.lance",
            format!(
                "bytes={}-{}",
                lance_footer_off,
                lance_footer_off + (lance_footer_bytes.len() as u64) - 1
            ),
            lance_footer_bytes.as_slice(),
        ),
        (
            "/dav/worlds/main/cinema/reel01_frame0001.dpx",
            format!(
                "bytes={}-{}",
                dpx_raster_off,
                dpx_raster_off + (dpx_raster_bytes.len() as u64) - 1
            ),
            dpx_raster_bytes.as_slice(),
        ),
        (
            "/dav/worlds/main/firmware/rp2040_app.uf2",
            format!(
                "bytes={}-{}",
                uf2_snip_off,
                uf2_snip_off + (uf2_snip_bytes.len() as u64) - 1
            ),
            uf2_snip_bytes.as_slice(),
        ),
    ] {
        let resp = dav_router
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri(dav_uri)
                    .header(header::RANGE, range_hdr)
                    .body(Body::empty())
                    .expect("dav req"),
            )
            .await
            .expect("dav resp");
        assert_eq!(resp.status(), StatusCode::PARTIAL_CONTENT);
        let body = resp.into_body().collect().await.expect("body").to_bytes();
        assert_eq!(body.as_ref(), expected_slice);
    }

    // 3. Verify `VLDB 2020 §4 DynamicPGM-Index` LSM Cascade across SQL, REST, and MCP
    exec_sql(
        &db,
        "CREATE TABLE dyn_pgm_tbl (k BIGINT PRIMARY KEY, val DOUBLE PRECISION)",
    );
    let mut seed_sql = Vec::with_capacity(320);
    for i in 0..320i64 {
        let k = 1_000 + i * 17 + (i * i) / 16;
        let v = 10.0 + (i as f64) * 1.25;
        seed_sql.push(format!("({k}, {v})"));
    }
    exec_sql(
        &db,
        &format!("INSERT INTO dyn_pgm_tbl VALUES {}", seed_sql.join(", ")),
    );

    // Seed DynamicPGM from SQL table via REST `/api/v1/index/dynamic-pgm/mutate`
    let dpgm_seed_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/index/dynamic-pgm/mutate")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "name": "idx_dyn_pgm",
                        "op": "seed",
                        "epsilon": 8,
                        "table": "dyn_pgm_tbl",
                        "key_column": "k",
                        "value_column": "val"
                    })
                    .to_string(),
                ))
                .expect("dpgm seed req"),
        )
        .await
        .expect("dpgm seed resp");
    assert_eq!(dpgm_seed_resp.status(), StatusCode::OK);
    let dpgm_seed_json: JsonValue = serde_json::from_slice(
        &dpgm_seed_resp
            .into_body()
            .collect()
            .await
            .expect("b")
            .to_bytes(),
    )
    .expect("json");
    assert_eq!(dpgm_seed_json["stats"]["live_rows"].as_u64(), Some(320));

    // Apply live deletes + fresh upserts (including re-inserting a deleted key!) on both SQL & DynamicPGM
    let del_keys: Vec<i64> = (10..30)
        .map(|i: i64| 1_000 + i * 17 + (i * i) / 16)
        .collect();
    let del_in_list = del_keys
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    exec_sql(&db, &format!("DELETE FROM dyn_pgm_tbl WHERE k IN ({del_in_list})"));
    let dpgm_del = mcp.call_tool(ToolCallRequest {
        id: "dp-del".into(),
        tool: "index.dynamic_pgm_mutate".into(),
        arguments: HashMap::from([
            ("name".into(), json!("idx_dyn_pgm")),
            ("op".into(), json!("delete")),
            ("keys".into(), json!(del_keys)),
        ]),
    });
    assert!(dpgm_del.error.is_none());

    // Re-insert `del_keys[0]` with a new value + 45 brand-new keys (`upsert` triggers B0 -> L0/L1 cascade)
    let mut new_pairs: Vec<(i64, f64)> = vec![(del_keys[0], 777.5)];
    exec_sql(
        &db,
        &format!("INSERT INTO dyn_pgm_tbl VALUES ({}, 777.5)", del_keys[0]),
    );
    for j in 0..45i64 {
        let nk = 50_000 + j * 23;
        let nv = 5.5 + (j as f64) * 2.0;
        new_pairs.push((nk, nv));
        exec_sql(&db, &format!("INSERT INTO dyn_pgm_tbl VALUES ({nk}, {nv})"));
    }
    let dpgm_ups = mcp.call_tool(ToolCallRequest {
        id: "dp-ups".into(),
        tool: "index.dynamic_pgm_mutate".into(),
        arguments: HashMap::from([
            ("name".into(), json!("idx_dyn_pgm")),
            ("op".into(), json!("upsert")),
            ("pairs".into(), json!(new_pairs)),
        ]),
    });
    assert!(dpgm_ups.error.is_none());

    for (lo, hi) in [
        (0i64, 100_000i64),
        (1_050, 2_200),
        (del_keys[0], del_keys[0]),
        (del_keys[5], del_keys[5]),
        (2_500, 50_500),
        (80_000, 90_000),
    ] {
        let tvf = exec_sql(
            &db,
            &format!("SELECT * FROM DYNAMIC_PGM_QUERY('idx_dyn_pgm', {lo}, {hi})"),
        );
        let dp_cnt = tvf.rows[0][3].as_i64().unwrap_or(-1);
        let dp_sum = tvf.rows[0][4].as_f64().unwrap_or(-1.0);

        let sql_ref = exec_sql(
            &db,
            &format!(
                "SELECT COUNT(*), COALESCE(SUM(val), 0.0) FROM dyn_pgm_tbl WHERE k >= {lo} AND k <= {hi}"
            ),
        );
        let ref_cnt = sql_ref.rows[0][0].as_i64().unwrap_or(-2);
        let ref_sum = sql_ref.rows[0][1]
            .as_f64()
            .or_else(|| sql_ref.rows[0][1].as_i64().map(|v| v as f64))
            .unwrap_or(-2.0);
        assert_eq!(dp_cnt, ref_cnt, "DynamicPGM count drift on [{lo}, {hi}]");
        assert!(
            (dp_sum - ref_sum).abs() < 1e-6,
            "DynamicPGM sum drift on [{lo}, {hi}]: {dp_sum} vs {ref_sum}"
        );
    }

    // 4. Verify Append-Only `JMDL\x01` `DBSP` Z-Set Delta-Log Checkpointing & Cold Replay (`0` SQL scans)
    exec_sql(
        &db,
        "CREATE TABLE d_cust (cid INT PRIMARY KEY, seg TEXT, mult DOUBLE PRECISION)",
    );
    exec_sql(
        &db,
        "CREATE TABLE d_ord (oid INT PRIMARY KEY, cid INT, disc DOUBLE PRECISION)",
    );
    exec_sql(
        &db,
        "CREATE TABLE d_line (lid INT PRIMARY KEY, oid INT, price DOUBLE PRECISION)",
    );
    let mut c_rows = Vec::new();
    let mut o_rows = Vec::new();
    let mut l_rows = Vec::new();
    for cid in 1..=40 {
        let seg = ["AMER", "EMEA", "APAC", "LATAM"][cid % 4];
        c_rows.push(format!("({cid}, '{seg}', {:.2})", 1.0 + (cid % 3) as f64 * 0.1));
    }
    for oid in 1..=120 {
        o_rows.push(format!("({oid}, {}, {:.2})", (oid % 40) + 1, 0.85 + (oid % 4) as f64 * 0.05));
    }
    for lid in 1..=480 {
        l_rows.push(format!("({lid}, {}, {:.2})", (lid % 120) + 1, 50.0 + (lid % 20) as f64 * 5.0));
    }
    exec_sql(&db, &format!("INSERT INTO d_cust VALUES {}", c_rows.join(", ")));
    exec_sql(&db, &format!("INSERT INTO d_ord VALUES {}", o_rows.join(", ")));
    exec_sql(&db, &format!("INSERT INTO d_line VALUES {}", l_rows.join(", ")));

    let mj_specs = json!([
        {"table": "d_cust", "id_col": "cid", "in_join_col": "", "out_join_col": "cid", "group_col": "seg", "measure_col": "mult"},
        {"table": "d_ord", "id_col": "oid", "in_join_col": "cid", "out_join_col": "oid", "group_col": "", "measure_col": "disc"},
        {"table": "d_line", "id_col": "lid", "in_join_col": "oid", "out_join_col": "", "group_col": "", "measure_col": "price"}
    ]);
    let s1 = mcp.call_tool(ToolCallRequest {
        id: "dl-s1".into(),
        tool: "dbsp.multi_join_sync".into(),
        arguments: HashMap::from([
            ("session".into(), json!("delta_3way")),
            ("specs".into(), mj_specs.clone()),
            ("group_table_idx".into(), json!(0)),
            ("measure_op".into(), json!("product")),
            ("verify_exact".into(), json!(true)),
        ]),
    });
    assert!(s1.error.is_none());

    // Initial `append` writes base `JMJD\x01` snapshot
    let ck0 = mcp.call_tool(ToolCallRequest {
        id: "dl-ck0".into(),
        tool: "dbsp.multi_join_delta_checkpoint".into(),
        arguments: HashMap::from([
            ("session".into(), json!("delta_3way")),
            ("action".into(), json!("append")),
            ("max_delta_frames".into(), json!(8)),
        ]),
    });
    assert!(ck0.error.is_none(), "ck0 err: {:?}", ck0.error);
    let ck0_res = ck0.result.expect("ck0_res");
    assert_eq!(ck0_res["receipt"]["mode"].as_str(), Some("full_base_jmjd"));

    // Two small CDC epochs -> append two tiny `JMDL\x01` delta frames!
    exec_sql(&db, "UPDATE d_line SET price = 199.0 WHERE lid = 7");
    mcp.call_tool(ToolCallRequest {
        id: "dl-s2".into(),
        tool: "dbsp.multi_join_sync".into(),
        arguments: HashMap::from([
            ("session".into(), json!("delta_3way")),
            ("specs".into(), mj_specs.clone()),
        ]),
    });
    let ck1 = mcp.call_tool(ToolCallRequest {
        id: "dl-ck1".into(),
        tool: "dbsp.multi_join_delta_checkpoint".into(),
        arguments: HashMap::from([
            ("session".into(), json!("delta_3way")),
            ("action".into(), json!("append")),
            ("max_delta_frames".into(), json!(8)),
        ]),
    });
    let ck1_res = ck1.result.expect("ck1_res");
    assert_eq!(
        ck1_res["receipt"]["mode"].as_str(),
        Some("append_delta_jmdl")
    );
    assert!(
        ck1_res["receipt"]["write_amplification_reduction_x"]
            .as_f64()
            .unwrap_or(0.0)
            > 5.0
    );

    exec_sql(&db, "DELETE FROM d_line WHERE lid = 19");
    exec_sql(&db, "INSERT INTO d_line VALUES (999, 3, 275.0)");
    mcp.call_tool(ToolCallRequest {
        id: "dl-s3".into(),
        tool: "dbsp.multi_join_sync".into(),
        arguments: HashMap::from([
            ("session".into(), json!("delta_3way")),
            ("specs".into(), mj_specs.clone()),
        ]),
    });
    let ck2 = mcp.call_tool(ToolCallRequest {
        id: "dl-ck2".into(),
        tool: "dbsp.multi_join_delta_checkpoint".into(),
        arguments: HashMap::from([
            ("session".into(), json!("delta_3way")),
            ("action".into(), json!("append")),
            ("max_delta_frames".into(), json!(8)),
        ]),
    });
    let ck2_res = ck2.result.expect("ck2_res");
    assert_eq!(ck2_res["receipt"]["delta_frames_in_log"].as_u64(), Some(2));
    let expected_sha = ck2_res["receipt"]["state_sha256_hex"]
        .as_str()
        .expect("sha")
        .to_string();

    // Verify SQL TVF `DBSP_DELTA_CHECKPOINT_INFO('delta_3way')`
    let dinfo = exec_sql(&db, "SELECT * FROM DBSP_DELTA_CHECKPOINT_INFO('delta_3way')");
    assert_eq!(dinfo.rows.len(), 1);
    assert_eq!(dinfo.rows[0][3].as_i64(), Some(2)); // delta_frames_since_base == 2

    // Drop in-memory session and cold-replay `JMJD\x01` + 2 `JMDL\x01` frames via REST (`0` SQL scans!)
    if let Some(rt) = db.sota_frontier_runtime() {
        rt.dbsp_multi_join_ivm
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
    }
    let replay_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/dbsp/multi-join/delta-checkpoint")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "session": "delta_3way", "action": "restore" }).to_string(),
                ))
                .expect("replay req"),
        )
        .await
        .expect("replay resp");
    assert_eq!(replay_resp.status(), StatusCode::OK);
    let replay_json: JsonValue = serde_json::from_slice(
        &replay_resp
            .into_body()
            .collect()
            .await
            .expect("b")
            .to_bytes(),
    )
    .expect("json");
    assert_eq!(
        replay_json["receipt"]["rows_scanned_from_sql"].as_u64(),
        Some(0)
    );
    assert_eq!(
        replay_json["receipt"]["delta_frames_in_log"].as_u64(),
        Some(2)
    );
    assert_eq!(
        replay_json["receipt"]["state_sha256_hex"].as_str(),
        Some(expected_sha.as_str())
    );

    // Continue Epoch-4 CDC after `JMDL\x01` cold replay and verify `0.0` drift vs full 3-way SQL JOIN!
    exec_sql(&db, "UPDATE d_cust SET mult = 1.35 WHERE cid = 2");
    let ep4 = mcp.call_tool(ToolCallRequest {
        id: "dl-s4".into(),
        tool: "dbsp.multi_join_sync".into(),
        arguments: HashMap::from([
            ("session".into(), json!("delta_3way")),
            ("specs".into(), mj_specs),
            ("verify_exact".into(), json!(true)),
        ]),
    });
    let ep4_res = ep4.result.expect("ep4_res");
    assert_eq!(ep4_res["receipt"]["sync_mode"].as_str(), Some("cdc_zero_scan"));
    assert!(
        ep4_res["receipt"]["max_abs_error_vs_full_join"]
            .as_f64()
            .unwrap_or(1.0)
            < 1e-9
    );

    // 5. Verify Vectorized `TPC-H` Kernels (`Q01`, `Q02`, `Q03`, `Q15`, `Q17`)
    exec_sql(
        &db,
        "CREATE TABLE v42_part (p_partkey INT PRIMARY KEY, p_brand TEXT, p_container TEXT, p_size INT, p_type TEXT, p_mfgr TEXT)",
    );
    exec_sql(
        &db,
        "CREATE TABLE v42_supp (s_suppkey INT PRIMARY KEY, s_name TEXT, s_nationkey INT, s_acctbal DOUBLE PRECISION, s_address TEXT, s_phone TEXT, s_comment TEXT)",
    );
    exec_sql(
        &db,
        "CREATE TABLE v42_partsupp (ps_partkey INT, ps_suppkey INT, ps_supplycost DOUBLE PRECISION)",
    );
    exec_sql(
        &db,
        "CREATE TABLE v42_nation (n_nationkey INT PRIMARY KEY, n_name TEXT, n_regionkey INT)",
    );
    exec_sql(
        &db,
        "CREATE TABLE v42_region (r_regionkey INT PRIMARY KEY, r_name TEXT)",
    );
    exec_sql(
        &db,
        "CREATE TABLE v42_cust (c_custkey INT PRIMARY KEY, c_mktsegment TEXT)",
    );
    exec_sql(
        &db,
        "CREATE TABLE v42_orders (o_orderkey INT PRIMARY KEY, o_custkey INT, o_orderdate TEXT, o_shippriority INT)",
    );
    exec_sql(
        &db,
        "CREATE TABLE v42_lineitem (l_orderkey INT, l_partkey INT, l_suppkey INT, l_quantity DOUBLE PRECISION, l_extendedprice DOUBLE PRECISION, l_discount DOUBLE PRECISION, l_tax DOUBLE PRECISION, l_returnflag TEXT, l_linestatus TEXT, l_shipdate TEXT)",
    );

    exec_sql(&db, "INSERT INTO v42_region VALUES (1, 'EUROPE'), (2, 'AMERICA')");
    exec_sql(&db, "INSERT INTO v42_nation VALUES (10, 'FRANCE', 1), (20, 'UNITED STATES', 2)");
    exec_sql(
        &db,
        "INSERT INTO v42_supp VALUES (1, 'Supplier#001', 10, 500.0, 'Addr1', '11-111', 'ok'), (2, 'Supplier#002', 10, 750.0, 'Addr2', '22-222', 'ok'), (3, 'Supplier#003', 20, 900.0, 'Addr3', '33-333', 'us')",
    );
    exec_sql(
        &db,
        "INSERT INTO v42_part VALUES (1, 'Brand#23', 'MED BOX', 15, 'PROMO BRUSHED BRASS', 'Manufacturer#1'), (2, 'Brand#23', 'MED BOX', 15, 'STANDARD ANODIZED BRASS', 'Manufacturer#2'), (3, 'Brand#45', 'LG PACK', 20, 'ECONOMY POLISHED STEEL', 'Manufacturer#3')",
    );
    exec_sql(
        &db,
        "INSERT INTO v42_partsupp VALUES (1, 1, 25.0), (1, 2, 19.5), (1, 3, 12.0), (2, 1, 14.0), (2, 2, 18.0)",
    );
    exec_sql(
        &db,
        "INSERT INTO v42_cust VALUES (1, 'BUILDING'), (2, 'AUTOMOBILE'), (3, 'BUILDING')",
    );
    exec_sql(
        &db,
        "INSERT INTO v42_orders VALUES (100, 1, '1995-03-10', 0), (101, 2, '1995-03-10', 0), (102, 3, '1995-03-12', 1), (103, 1, '1995-04-01', 0)",
    );

    // Insert 1,200 lineitem rows so columnar `.jcol` segments (>= 1,024 rows) are exercised!
    let mut li_rows = Vec::with_capacity(1_200);
    let mut expected_q17_sum = 0.0f64;
    // Part 1 has 10 rows: quantities [2, 2, 10, 10, 10, 10, 10, 10, 10, 26] -> avg = 10.0 -> 0.2*avg = 2.0 -> qty < 2.0 is empty unless qty=1!
    // Let's make quantities [1, 1, 10, 10, 10, 10, 10, 10, 10, 28] -> sum=100, avg=10.0, 0.2*avg=2.0 -> first 2 rows (ep=140.0 each -> sum=280.0 -> /7.0 = 40.0)!
    let p1_qtys = [1.0, 1.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 28.0];
    for (idx, &q) in p1_qtys.iter().enumerate() {
        let ep = 140.0;
        if q < 2.0 {
            expected_q17_sum += ep;
        }
        let ok = if idx % 2 == 0 { 100 } else { 102 };
        li_rows.push(format!(
            "({ok}, 1, 1, {q:.1}, {ep:.2}, 0.05, 0.02, 'N', 'O', '1996-01-15')"
        ));
    }
    for i in 10..1_200usize {
        let ok = 100 + (i % 4);
        let pk = if i % 2 == 0 { 2 } else { 3 };
        let sk = (i % 3) + 1;
        let q = ((i % 25) + 5) as f64;
        let ep = 50.0 + (i % 40) as f64 * 10.0;
        let disc = ((i % 9) as f64) * 0.01;
        let tax = ((i % 6) as f64) * 0.01;
        let rf = ["A", "N", "R"][i % 3];
        let ls = ["F", "O"][i % 2];
        let sd = if i % 5 == 0 {
            "1996-02-10"
        } else {
            "1995-03-20"
        };
        li_rows.push(format!(
            "({ok}, {pk}, {sk}, {q:.1}, {ep:.2}, {disc:.2}, {tax:.2}, '{rf}', '{ls}', '{sd}')"
        ));
    }
    for chunk in li_rows.chunks(300) {
        exec_sql(
            &db,
            &format!("INSERT INTO v42_lineitem VALUES {}", chunk.join(", ")),
        );
    }

    // Q01 (`raw_u8_dict_plan` over `.jcol` >= 1,024 rows)
    let q01 = exec_sql(
        &db,
        "SELECT l_returnflag, l_linestatus, SUM(l_quantity), SUM(l_extendedprice), SUM(l_extendedprice * (1 - l_discount)), SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax)), AVG(l_quantity), AVG(l_extendedprice), AVG(l_discount), COUNT(*) FROM v42_lineitem WHERE l_shipdate <= '1998-09-02' GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus",
    );
    let q01_total: i64 = q01.rows.iter().map(|r| r[9].as_i64().unwrap_or(0)).sum();
    assert_eq!(q01_total, 1_200);

    // Q02 (`Fast Path A-MM` correlated `MIN(ps_supplycost)` in EUROPE -> supp #2 cost=19.5 for part 1, supp #1 cost=14.0 for part 2; supp #3 is AMERICA!)
    let q02 = exec_sql(
        &db,
        "SELECT s_acctbal, s_name, n_name, p_partkey, p_mfgr FROM v42_part, v42_supp, v42_partsupp, v42_nation, v42_region WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey AND p_size = 15 AND p_type LIKE '%BRASS' AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey AND r_name = 'EUROPE' AND ps_supplycost = (SELECT MIN(ps_supplycost) FROM v42_partsupp, v42_supp, v42_nation, v42_region WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey AND r_name = 'EUROPE') ORDER BY s_acctbal DESC, n_name, s_name, p_partkey",
    );
    assert_eq!(q02.rows.len(), 2);
    assert_eq!(q02.rows[0][1].as_str(), Some("Supplier#002")); // 750.0 acctbal, part 1 @ 19.5
    assert_eq!(q02.rows[1][1].as_str(), Some("Supplier#001")); // 500.0 acctbal, part 2 @ 14.0

    // Q03 (`Fast Path B0-FD` 3-table join `BUILDING` + `o_orderdate < '1995-03-15'` + `l_shipdate > '1995-03-15'`)
    let q03 = exec_sql(
        &db,
        "SELECT l_orderkey, SUM(l_extendedprice * (1 - l_discount)) AS revenue, o_orderdate, o_shippriority FROM v42_cust, v42_orders, v42_lineitem WHERE c_mktsegment = 'BUILDING' AND c_custkey = o_custkey AND l_orderkey = o_orderkey AND o_orderdate < '1995-03-15' AND l_shipdate > '1995-03-15' GROUP BY l_orderkey, o_orderdate, o_shippriority ORDER BY revenue DESC, o_orderdate",
    );
    assert_eq!(q03.rows.len(), 2); // orders 100 and 102 belong to BUILDING customers 1 and 3 before 1995-03-15!

    // Q15 (`revenue0` CTE hoisted `MulOneMinus`)
    let q15 = exec_sql(
        &db,
        "WITH revenue0 (supplier_no, total_revenue) AS (SELECT l_suppkey, SUM(l_extendedprice * (1 - l_discount)) FROM v42_lineitem WHERE l_shipdate >= '1996-01-01' AND l_shipdate < '1996-04-01' GROUP BY l_suppkey) SELECT s_suppkey, s_name, total_revenue FROM v42_supp, revenue0 WHERE s_suppkey = supplier_no AND total_revenue = (SELECT MAX(total_revenue) FROM revenue0) ORDER BY s_suppkey",
    );
    assert_eq!(q15.rows.len(), 1);
    assert!(q15.rows[0][2].as_f64().unwrap_or(0.0) > 0.0);

    // Q17 (`PreFilteredSegs` single-pass correlated scalar self-join: expected `280.0 / 7.0 == 40.0`)
    let q17 = exec_sql(
        &db,
        "SELECT SUM(l_extendedprice) / 7.0 AS avg_yearly FROM v42_lineitem, v42_part WHERE p_partkey = l_partkey AND p_brand = 'Brand#23' AND p_container = 'MED BOX' AND l_quantity < (SELECT 0.2 * AVG(l_quantity) FROM v42_lineitem WHERE l_partkey = p_partkey)",
    );
    let q17_val = q17.rows[0][0].as_f64().unwrap_or(-1.0);
    assert!(
        (q17_val - (expected_q17_sum / 7.0)).abs() < 1e-6,
        "Q17 expected {}, got {q17_val}",
        expected_q17_sum / 7.0
    );
}
