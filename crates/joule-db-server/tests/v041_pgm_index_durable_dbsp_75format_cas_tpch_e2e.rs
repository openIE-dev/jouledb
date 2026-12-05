//! End-to-End Verification Suite for JouleDB `v0.41.0`:
//! 1. `136` SOTA MCP Tools (`index.pgm_build`, `index.pgm_query`, `dbsp.multi_join_checkpoint`,
//!    `world.inspect_gis_ml_vortex_spans`) & Responsive 5-Device `JouleDB Studio`
//!    (`v0.41.0 · 136 Tools · 75 Formats`, `PGM_INDEX_QUERY`, `DBSP_CHECKPOINT_INFO`).
//! 2. Universal `75`-Format Zero-Tag Binary CAS Indexing (`binary_media_cas.rs`): verifies all
//!    `8` new `v0.41.0` native binary format families (`15` concrete binary artifacts) —
//!    `gzip_bzip2_lz4` (`.gz`, `.bz2`, `.lz4`), `jxl_djvu_doc` (`.jxl`, `.djvu`),
//!    `alembic_draco_3d` (`.abc`, `.drc`), `aiff_avi_media` (`.aiff`, `.avi`),
//!    `lmdb_boltdb_kv` (`.mdb`, `.bolt`), `tflite_edge_ml` (`.tflite`),
//!    `shapefile_fgb_gis` (`.shp`, `.fgb`), and `vortex_file` (`.vortex`) —
//!    plus `WebDAV HTTP 206` zero-reassembly byte-range seeks into `.vortex` postscript footers,
//!    `.shp` spatial GIS records, and `.aiff` `SSND` PCM windows.
//! 3. Durable `JMJD\x01` Multi-Way (`3`-Table `customers ⋈ orders ⋈ lineitems`) `DBSP` Z-Set
//!    Checkpointing & Cold-Restart Zero-Scan Recovery (`rows_scanned_from_sql == 0` on cold
//!    reopen, `DBSP_CHECKPOINT_INFO` SQL TVF, REST `/api/v1/dbsp/multi-join/{checkpoint,restore}`,
//!    MCP `dbsp.multi_join_checkpoint`, and `0.0` drift across subsequent Epoch-3 CDC deltas).
//! 4. `VLDB 2020` Optimal Piecewise Geometric Model Learned Index (`PGM-Index` shrinking-cone PLA,
//!    `PGM_INDEX_QUERY` SQL TVF, REST `/api/v1/index/pgm/{build,query}`, and MCP
//!    `index.pgm_{build,query}`) verifying exact `COUNT` + `SUM` (`0` false positives/negatives)
//!    against SQL `WHERE k BETWEEN lo AND hi`.
//! 5. Vectorized `TPC-H` Kernels: sparse `JFL2` selected-row decode (`<= 25%` selectivity),
//!    single-pass `[u8; 512]` stack-tile `FastDictAgg` + shared `ep * (1 - disc)` CSE (`Q01`),
//!    selectivity-sorted `non_raw_where_cols` (`Q06`), and SWAR + pre-compiled `%` chain +
//!    fused outer-histogram `LEFT OUTER JOIN` (`Q13`).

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

fn build_synthetic_gzip_bz2_lz4() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    // RFC 1952 gzip with FNAME (`0x08`) + deflate payload + CRC32 + ISIZE(4096)
    let mut gz = vec![0x1F, 0x8B, 0x08, 0x08, 0x10, 0x20, 0x30, 0x40, 0x00, 0x03];
    gz.extend_from_slice(b"sensor_log.jsonl\0");
    gz.extend_from_slice(&[0xCB, 0x48, 0xCD, 0xC9, 0xC9, 0x07, 0x00, 0xAA, 0xBB, 0xCC]);
    gz.extend_from_slice(&0x1234_5678u32.to_le_bytes());
    gz.extend_from_slice(&4096u32.to_le_bytes());

    // bzip2 `BZh9` + `0x314159265359` pi magic + compressed block bytes
    let mut bz2 = b"BZh9\x31\x41\x59\x26\x53\x59".to_vec();
    bz2.extend_from_slice(&[0x99; 48]);

    // LZ4 frame `0x04 0x22 0x4D 0x18`, FLG `0x68` (ver=01, B.Indep=1, C.Size=1), BD `0x40` (64KB), content_size=8192
    let mut lz4 = vec![0x04, 0x22, 0x4D, 0x18, 0x68, 0x40];
    lz4.extend_from_slice(&8192u64.to_le_bytes());
    lz4.push(0x00); // HC
    lz4.extend_from_slice(&[0x55; 32]);
    (gz, bz2, lz4)
}

fn build_synthetic_jxl_and_djvu() -> (Vec<u8>, Vec<u8>) {
    // ISOBMFF JPEG XL container (`JXL ` 12B + `jxlc` codestream box)
    let mut jxl = vec![
        0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
    ];
    let codestream = [0xFF, 0x0A, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60];
    jxl.extend_from_slice(&((8 + codestream.len()) as u32).to_be_bytes());
    jxl.extend_from_slice(b"jxlc");
    jxl.extend_from_slice(&codestream);

    // AT&T DjVu single-page document (`AT&TFORM` + size + `DJVU` + `INFO` + `Sjbz`)
    let mut djvu_body = b"DJVU".to_vec();
    djvu_body.extend_from_slice(b"INFO");
    djvu_body.extend_from_slice(&10u32.to_be_bytes());
    djvu_body.extend_from_slice(&2550u16.to_be_bytes()); // width
    djvu_body.extend_from_slice(&3300u16.to_be_bytes()); // height
    djvu_body.extend_from_slice(&[24, 0]); // minor/major
    djvu_body.extend_from_slice(&300u16.to_le_bytes()); // 300 DPI
    djvu_body.extend_from_slice(&[22, 1]); // gamma + flags
    djvu_body.extend_from_slice(b"Sjbz");
    djvu_body.extend_from_slice(&16u32.to_be_bytes());
    djvu_body.extend_from_slice(&[0x7A; 16]);
    let mut djvu = b"AT&TFORM".to_vec();
    djvu.extend_from_slice(&(djvu_body.len() as u32).to_be_bytes());
    djvu.extend_from_slice(&djvu_body);
    (jxl, djvu)
}

fn build_synthetic_alembic_and_draco() -> (Vec<u8>, Vec<u8>) {
    // Alembic Ogawa: `Ogawa\x00\xff` + version `[0x00, 0x01]`? Wait: bytes 0..5="Ogawa", 5=0x00, 6=0xFF, 7=0x01, 8..16=root_off(64)
    let mut abc = b"Ogawa".to_vec();
    abc.extend_from_slice(&[0x00, 0xFF, 0x01]);
    abc.extend_from_slice(&64u64.to_le_bytes());
    abc.resize(64, 0x22);
    abc.extend_from_slice(&3u64.to_le_bytes()); // 3 child objects in root group
    abc.extend_from_slice(&[0x33; 24]);

    // Google Draco 2.2 triangular mesh (`encoder_type = 1`)
    let mut drc = b"DRACO".to_vec();
    drc.extend_from_slice(&[2, 2, 1, 1]);
    drc.extend_from_slice(&0x0001u16.to_le_bytes());
    drc.extend_from_slice(&[0xAB; 40]);
    (abc, drc)
}

fn build_synthetic_aiff_and_avi() -> ((Vec<u8>, u64, Vec<u8>), Vec<u8>) {
    // AIFF: `FORM` + size + `AIFF` + `COMM` (2ch, 64 frames, 16-bit, 44100 Hz IEEE ext80) + `SSND`
    let mut comm = Vec::new();
    comm.extend_from_slice(&2u16.to_be_bytes());
    comm.extend_from_slice(&64u32.to_be_bytes());
    comm.extend_from_slice(&16u16.to_be_bytes());
    // 44100.0 in 80-bit IEEE 754 extended = 0x400E AC44 0000 0000 0000
    comm.extend_from_slice(&[0x40, 0x0E, 0xAC, 0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);

    let pcm_snip = vec![0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0];
    let mut ssnd = vec![0u8; 8]; // offset=0, blockSize=0
    for _ in 0..32 {
        ssnd.extend_from_slice(&pcm_snip); // 256 bytes = 64 stereo 16-bit frames
    }

    let mut form_body = b"AIFF".to_vec();
    form_body.extend_from_slice(b"COMM");
    form_body.extend_from_slice(&(comm.len() as u32).to_be_bytes());
    form_body.extend_from_slice(&comm);
    let ssnd_chunk_pos = 8 + form_body.len();
    form_body.extend_from_slice(b"SSND");
    form_body.extend_from_slice(&(ssnd.len() as u32).to_be_bytes());
    let pcm_file_off = (ssnd_chunk_pos + 16) as u64;
    form_body.extend_from_slice(&ssnd);

    let mut aiff = b"FORM".to_vec();
    aiff.extend_from_slice(&(form_body.len() as u32).to_be_bytes());
    aiff.extend_from_slice(&form_body);

    // RIFF AVI: `RIFF` + size + `AVI ` + `LIST..hdrl`(`avih`) + `LIST..movi`
    let mut avih = vec![0u8; 56];
    avih[0..4].copy_from_slice(&33_333u32.to_le_bytes()); // ~30 fps
    avih[16..20].copy_from_slice(&120u32.to_le_bytes()); // 120 frames
    avih[24..28].copy_from_slice(&2u32.to_le_bytes()); // 2 streams
    avih[32..36].copy_from_slice(&1920u32.to_le_bytes());
    avih[36..40].copy_from_slice(&1080u32.to_le_bytes());

    let mut hdrl = b"hdrlavih".to_vec();
    hdrl.extend_from_slice(&(avih.len() as u32).to_le_bytes());
    hdrl.extend_from_slice(&avih);

    let mut movi = b"movi00dc".to_vec();
    movi.extend_from_slice(&32u32.to_le_bytes());
    movi.extend_from_slice(&[0xEE; 32]);

    let mut avi_body = b"AVI ".to_vec();
    avi_body.extend_from_slice(b"LIST");
    avi_body.extend_from_slice(&(hdrl.len() as u32).to_le_bytes());
    avi_body.extend_from_slice(&hdrl);
    avi_body.extend_from_slice(b"LIST");
    avi_body.extend_from_slice(&(movi.len() as u32).to_le_bytes());
    avi_body.extend_from_slice(&movi);

    let mut avi = b"RIFF".to_vec();
    avi.extend_from_slice(&(avi_body.len() as u32).to_le_bytes());
    avi.extend_from_slice(&avi_body);

    ((aiff, pcm_file_off, pcm_snip), avi)
}

fn build_synthetic_lmdb_and_boltdb() -> (Vec<u8>, Vec<u8>) {
    let mut lmdb = vec![0u8; 4096 * 3];
    lmdb[16..20].copy_from_slice(&0xBEEF_C0DEu32.to_le_bytes());
    lmdb[24..28].copy_from_slice(&4096u32.to_le_bytes());
    lmdb[8192..8200].copy_from_slice(b"LMDBLEAF");

    let mut bolt = vec![0u8; 4096 * 3];
    bolt[16..20].copy_from_slice(&0xED0C_DAEDu32.to_le_bytes());
    bolt[24..28].copy_from_slice(&4096u32.to_le_bytes());
    bolt[8192..8200].copy_from_slice(b"BOLTLEAF");
    (lmdb, bolt)
}

fn build_synthetic_tflite() -> Vec<u8> {
    let mut tfl = Vec::new();
    tfl.extend_from_slice(&32u32.to_le_bytes()); // root_table_offset = 32
    tfl.extend_from_slice(b"TFL3");
    tfl.resize(32, 0x00);
    tfl.extend_from_slice(&[0x7F; 96]); // quantized NPU buffers
    tfl
}

fn build_synthetic_shp_and_fgb() -> ((Vec<u8>, u64, Vec<u8>), Vec<u8>) {
    // ESRI Shapefile: 100-byte header (`0x0000270A` BE, version=1000 LE, shape_type=1 Point, MBR [-74.1, 40.6]..[-73.9, 40.8])
    let mut shp = vec![0u8; 100];
    shp[0..4].copy_from_slice(&9994u32.to_be_bytes());
    shp[28..32].copy_from_slice(&1000u32.to_le_bytes());
    shp[32..36].copy_from_slice(&1i32.to_le_bytes()); // Point
    shp[36..44].copy_from_slice(&(-74.1f64).to_le_bytes());
    shp[44..52].copy_from_slice(&(40.6f64).to_le_bytes());
    shp[52..60].copy_from_slice(&(-73.9f64).to_le_bytes());
    shp[60..68].copy_from_slice(&(40.8f64).to_le_bytes());

    let feat_off = 100u64;
    let mut feat_rec = Vec::new();
    feat_rec.extend_from_slice(&1u32.to_be_bytes()); // record #1
    feat_rec.extend_from_slice(&10u32.to_be_bytes()); // 10 words = 20 bytes (i32 type + f64 x + f64 y)
    feat_rec.extend_from_slice(&1i32.to_le_bytes());
    feat_rec.extend_from_slice(&(-74.0f64).to_le_bytes());
    feat_rec.extend_from_slice(&(40.7f64).to_le_bytes());
    shp.extend_from_slice(&feat_rec);
    let shp_words = (shp.len() / 2) as u32;
    shp[24..28].copy_from_slice(&shp_words.to_be_bytes());

    // FlatGeobuf `fgb\x03fgb\x01` + u32_le header_len(24) + header + Hilbert R-tree & features
    let mut fgb = b"fgb\x03fgb\x01".to_vec();
    fgb.extend_from_slice(&24u32.to_le_bytes());
    fgb.extend_from_slice(&[0x11; 24]);
    fgb.extend_from_slice(&[0x22; 64]);
    ((shp, feat_off, feat_rec), fgb)
}

fn build_synthetic_vortex() -> (Vec<u8>, u64, Vec<u8>) {
    // Vortex file: `VTXF` + 128B cascaded array segments + 32B DType/Layout + 32B postscript + u16 ver(1) + u16 ps_len(32) + `VTXF`
    let mut buf = b"VTXF".to_vec();
    buf.extend_from_slice(&[0xA5; 124]); // bytes 0..128
    let footer_off = buf.len() as u64; // 128
    let mut footer_and_eof = Vec::new();
    footer_and_eof.extend_from_slice(b"VORTEX_DTYPE_AND_LAYOUT_FLATBUF!"); // 32B @ 128..160
    let mut postscript = vec![0u8; 32];
    postscript[0..8].copy_from_slice(&footer_off.to_le_bytes());
    footer_and_eof.extend_from_slice(&postscript);
    footer_and_eof.extend_from_slice(&1u16.to_le_bytes()); // version = 1
    footer_and_eof.extend_from_slice(&32u16.to_le_bytes()); // postscript_len = 32
    footer_and_eof.extend_from_slice(b"VTXF");
    buf.extend_from_slice(&footer_and_eof);
    (buf, footer_off, footer_and_eof)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_v041_pgm_index_durable_dbsp_75format_cas_and_tpch_e2e() {
    // 1. Verify `136` SOTA MCP tools & Responsive Studio UI (`v0.41.0 · 136 Tools`, `75 Formats`)
    let tools = all_sota_tool_definitions();
    assert_eq!(tools.len(), 148);
    for expected in [
        "index.pgm_build",
        "index.pgm_query",
        "dbsp.multi_join_checkpoint",
        "world.inspect_gis_ml_vortex_spans",
    ] {
        assert!(
            tools.iter().any(|t| t.name == expected),
            "missing v0.41.0 MCP tool {expected}"
        );
    }
    let studio_html = joule_db_server::mcp_app_ui::studio_app_html();
    assert!(studio_html.contains("v0.44.0"));
    assert!(studio_html.contains("148 Tools"));
    assert!(studio_html.contains("100 Formats"));
    assert!(studio_html.contains("100 formats"));
    assert!(studio_html.contains("PGM_INDEX_QUERY"));
    assert!(studio_html.contains("DBSP_CHECKPOINT_INFO"));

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

    // 2. Verify Universal `75`-Format Zero-Tag Binary CAS (`8` new format families, `15` artifacts + `HTTP 206`)
    let catalog = joule_db_server::binary_media_cas::list_supported_binary_formats();
    assert_eq!(catalog["format_count"].as_u64(), Some(100));
    assert_eq!(catalog["formats"].as_array().expect("formats").len(), 100);

    let (gz_b, bz2_b, lz4_b) = build_synthetic_gzip_bz2_lz4();
    let (jxl_b, djvu_b) = build_synthetic_jxl_and_djvu();
    let (abc_b, drc_b) = build_synthetic_alembic_and_draco();
    let ((aiff_b, aiff_pcm_off, aiff_pcm_snip), avi_b) = build_synthetic_aiff_and_avi();
    let (lmdb_b, bolt_b) = build_synthetic_lmdb_and_boltdb();
    let tflite_b = build_synthetic_tflite();
    let ((shp_b, shp_feat_off, shp_feat_bytes), fgb_b) = build_synthetic_shp_and_fgb();
    let (vtx_b, vtx_footer_off, vtx_footer_bytes) = build_synthetic_vortex();

    for (vpath, payload) in [
        ("/archives/telemetry.gz", gz_b.as_slice()),
        ("/archives/archive.bz2", bz2_b.as_slice()),
        ("/archives/wal_frame.lz4", lz4_b.as_slice()),
        ("/docs/hdr_scan.jxl", jxl_b.as_slice()),
        ("/docs/treatise_1905.djvu", djvu_b.as_slice()),
        ("/vfx/cloth_cache.abc", abc_b.as_slice()),
        ("/xr/avatar_lod0.drc", drc_b.as_slice()),
        ("/audio/master_take.aiff", aiff_b.as_slice()),
        ("/video/broadcast_feed.avi", avi_b.as_slice()),
        ("/kv/state_data.mdb", lmdb_b.as_slice()),
        ("/kv/etcd_raft.bolt", bolt_b.as_slice()),
        ("/edge_ml/keyword_spotter.tflite", tflite_b.as_slice()),
        ("/gis/manhattan_sensors.shp", shp_b.as_slice()),
        ("/gis/watersheds.fgb", fgb_b.as_slice()),
        ("/lakehouse/events_cascaded.vortex", vtx_b.as_slice()),
    ] {
        world_rt
            .put_chunked_blob(
                "main",
                vpath,
                payload,
                ChunkStrategy::FastCdc,
                "v041-e2e",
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
        "gzip_bzip2_lz4",
        "jxl_djvu_doc",
        "alembic_draco_3d",
        "aiff_avi_media",
        "lmdb_boltdb_kv",
        "tflite_edge_ml",
        "shapefile_fgb_gis",
        "vortex_file",
    ] {
        assert!(
            fmt_counts.get(expected_fmt).copied().unwrap_or(0) >= 1,
            "missing indexed spans for {expected_fmt}: got {fmt_counts:?}"
        );
    }

    // Verify MCP `world.inspect_gis_ml_vortex_spans` on `.shp` (spatial MBR centroid `[-74.0, 40.7, 0.0]`) and directory scan
    let shp_mcp = mcp.call_tool(ToolCallRequest {
        id: "gis-1".into(),
        tool: "world.inspect_gis_ml_vortex_spans".into(),
        arguments: HashMap::from([
            ("world".into(), json!("main")),
            ("path".into(), json!("/gis/manhattan_sensors.shp")),
        ]),
    });
    assert!(shp_mcp.error.is_none(), "shp mcp err: {:?}", shp_mcp.error);
    let shp_res = shp_mcp.result.expect("shp_res");
    assert_eq!(shp_res["detected_format"].as_str(), Some("shapefile_fgb_gis"));
    let shp_xyz = &shp_res["spans"][0]["spatial_xyz"];
    assert!((shp_xyz[0].as_f64().unwrap_or(0.0) - (-74.0)).abs() < 1e-3);
    assert!((shp_xyz[1].as_f64().unwrap_or(0.0) - 40.7).abs() < 1e-3);

    // Verify WebDAV HTTP 206 zero-reassembly partial range seeks on `.vortex`, `.shp`, and `.aiff`
    for (dav_uri, range_hdr, expected_slice) in [
        (
            "/dav/worlds/main/lakehouse/events_cascaded.vortex",
            format!(
                "bytes={}-{}",
                vtx_footer_off,
                vtx_footer_off + (vtx_footer_bytes.len() as u64) - 1
            ),
            vtx_footer_bytes.as_slice(),
        ),
        (
            "/dav/worlds/main/gis/manhattan_sensors.shp",
            format!(
                "bytes={}-{}",
                shp_feat_off,
                shp_feat_off + (shp_feat_bytes.len() as u64) - 1
            ),
            shp_feat_bytes.as_slice(),
        ),
        (
            "/dav/worlds/main/audio/master_take.aiff",
            format!(
                "bytes={}-{}",
                aiff_pcm_off,
                aiff_pcm_off + (aiff_pcm_snip.len() as u64) - 1
            ),
            aiff_pcm_snip.as_slice(),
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

    // 3. Verify `VLDB 2020 PGM-Index` Learned Range Index across SQL, REST, and MCP
    exec_sql(&db, "CREATE TABLE sensor_ts (id INT PRIMARY KEY, ts BIGINT)");
    let mut raw_ts = Vec::with_capacity(512);
    let mut vals_sql = Vec::with_capacity(512);
    for i in 0..512i64 {
        // Non-linear piecewise distribution: quadratic + step jump + linear
        let ts = if i < 200 {
            1_000 + i * 7 + (i * i) / 8
        } else if i < 360 {
            50_000 + (i - 200) * 31
        } else {
            250_000 + (i - 360) * 113
        };
        raw_ts.push(ts);
        vals_sql.push(format!("({i}, {ts})"));
    }
    exec_sql(
        &db,
        &format!("INSERT INTO sensor_ts VALUES {}", vals_sql.join(", ")),
    );

    let pgm_build_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/index/pgm/build")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "name": "idx_sensor_ts",
                        "epsilon": 8,
                        "table": "sensor_ts",
                        "column": "ts"
                    })
                    .to_string(),
                ))
                .expect("pgm build req"),
        )
        .await
        .expect("pgm build resp");
    assert_eq!(pgm_build_resp.status(), StatusCode::OK);
    let pgm_build_json: JsonValue = serde_json::from_slice(
        &pgm_build_resp
            .into_body()
            .collect()
            .await
            .expect("b")
            .to_bytes(),
    )
    .expect("json");
    assert_eq!(pgm_build_json["stats"]["total_rows"].as_u64(), Some(512));
    assert!(pgm_build_json["stats"]["leaf_segments"].as_u64().unwrap_or(999) <= 32);

    for (lo, hi) in [
        (0i64, 1_000_000i64),
        (1_200, 4_500),
        (49_999, 52_500),
        (51_000, 255_000),
        (900_000, 999_999),
        (raw_ts[77], raw_ts[77]),
    ] {
        let tvf = exec_sql(
            &db,
            &format!("SELECT * FROM PGM_INDEX_QUERY('idx_sensor_ts', {lo}, {hi})"),
        );
        let pgm_cnt = tvf.rows[0][3].as_i64().unwrap_or(-1);
        let pgm_sum = tvf.rows[0][4].as_i64().unwrap_or(-1);

        let sql_ref = exec_sql(
            &db,
            &format!(
                "SELECT COUNT(*), COALESCE(SUM(ts), 0) FROM sensor_ts WHERE ts >= {lo} AND ts <= {hi}"
            ),
        );
        let ref_cnt = sql_ref.rows[0][0].as_i64().unwrap_or(-2);
        let ref_sum = sql_ref.rows[0][1]
            .as_i64()
            .or_else(|| sql_ref.rows[0][1].as_f64().map(|f| f as i64))
            .unwrap_or(-2);
        assert_eq!(pgm_cnt, ref_cnt, "PGM count mismatch for [{lo}, {hi}]");
        assert_eq!(pgm_sum, ref_sum, "PGM sum mismatch for [{lo}, {hi}]");
    }

    // 4. Verify Durable `JMJD\x01` Multi-Way (`3`-Table) `DBSP` Checkpointing + Cold-Restart Zero-Scan Restore
    exec_sql(
        &db,
        "CREATE TABLE c_tier (cid INT PRIMARY KEY, region TEXT, mult DOUBLE PRECISION)",
    );
    exec_sql(
        &db,
        "CREATE TABLE o_head (oid INT PRIMARY KEY, cid INT, disc DOUBLE PRECISION)",
    );
    exec_sql(
        &db,
        "CREATE TABLE l_item (lid INT PRIMARY KEY, oid INT, price DOUBLE PRECISION)",
    );
    exec_sql(
        &db,
        "INSERT INTO c_tier VALUES (1, 'AMER', 1.1), (2, 'EMEA', 1.2), (3, 'APAC', 1.0)",
    );
    exec_sql(
        &db,
        "INSERT INTO o_head VALUES (10, 1, 0.9), (11, 2, 0.95), (12, 3, 0.85)",
    );
    exec_sql(
        &db,
        "INSERT INTO l_item VALUES (100, 10, 200.0), (101, 11, 300.0), (102, 12, 400.0)",
    );

    let specs_json = json!([
        {"table": "c_tier", "id_col": "cid", "in_join_col": "", "out_join_col": "cid", "group_col": "region", "measure_col": "mult"},
        {"table": "o_head", "id_col": "oid", "in_join_col": "cid", "out_join_col": "oid", "group_col": "", "measure_col": "disc"},
        {"table": "l_item", "id_col": "lid", "in_join_col": "oid", "out_join_col": "", "group_col": "", "measure_col": "price"}
    ]);

    let ep1 = mcp.call_tool(ToolCallRequest {
        id: "mj-1".into(),
        tool: "dbsp.multi_join_sync".into(),
        arguments: HashMap::from([
            ("session".into(), json!("durable_3way")),
            ("specs".into(), specs_json.clone()),
            ("group_table_idx".into(), json!(0)),
            ("measure_op".into(), json!("product")),
            ("verify_exact".into(), json!(true)),
        ]),
    });
    assert!(ep1.error.is_none());

    // Epoch 2 CDC mutation before checkpointing
    exec_sql(&db, "INSERT INTO l_item VALUES (103, 10, 150.0)");
    let ep2 = mcp.call_tool(ToolCallRequest {
        id: "mj-2".into(),
        tool: "dbsp.multi_join_sync".into(),
        arguments: HashMap::from([
            ("session".into(), json!("durable_3way")),
            ("specs".into(), specs_json.clone()),
            ("group_table_idx".into(), json!(0)),
            ("measure_op".into(), json!("product")),
            ("verify_exact".into(), json!(true)),
        ]),
    });
    assert_eq!(
        ep2.result.as_ref().expect("ep2")["receipt"]["sync_mode"].as_str(),
        Some("cdc_zero_scan")
    );

    // Save durable `JMJD\x01` checkpoint to NVMe via MCP `dbsp.multi_join_checkpoint` (`action = "save"`)
    let ckpt_save = mcp.call_tool(ToolCallRequest {
        id: "mj-save".into(),
        tool: "dbsp.multi_join_checkpoint".into(),
        arguments: HashMap::from([
            ("session".into(), json!("durable_3way")),
            ("action".into(), json!("save")),
        ]),
    });
    assert!(ckpt_save.error.is_none(), "ckpt_save err: {:?}", ckpt_save.error);
    let save_res = ckpt_save.result.expect("save_res");
    assert_eq!(save_res["receipt"]["rows_scanned_from_sql"].as_u64(), Some(0));
    let saved_path = save_res["path"].as_str().expect("path").to_string();

    let tvf_ckpt = exec_sql(
        &db,
        "SELECT * FROM DBSP_CHECKPOINT_INFO('durable_3way')",
    );
    assert_eq!(tvf_ckpt.rows.len(), 1);
    assert_eq!(tvf_ckpt.rows[0][9].as_i64(), Some(0)); // rows_scanned_from_sql = 0

    // Simulate cold process restart: drop in-memory `dbsp_multi_join_ivm` map, cold-restore from `JMJD\x01`,
    // then apply live Epoch-3 CDC INSERT + UPDATE + DELETE across all 3 tables with ZERO SQL re-scan!
    {
        if let Some(rt) = db.sota_frontier_runtime() {
            rt.dbsp_multi_join_ivm
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .clear();
        }
    }
    let ckpt_restore = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/dbsp/multi-join/restore")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "session": "durable_3way", "path": saved_path }).to_string(),
                ))
                .expect("restore req"),
        )
        .await
        .expect("restore resp");
    assert_eq!(ckpt_restore.status(), StatusCode::OK);
    let restore_json: JsonValue = serde_json::from_slice(
        &ckpt_restore
            .into_body()
            .collect()
            .await
            .expect("b")
            .to_bytes(),
    )
    .expect("json");
    assert_eq!(
        restore_json["receipt"]["rows_scanned_from_sql"].as_u64(),
        Some(0)
    );

    // Post-restore live Epoch-3 CDC mutations
    exec_sql(&db, "UPDATE c_tier SET mult = 1.25 WHERE cid = 1");
    exec_sql(&db, "DELETE FROM l_item WHERE lid = 101");
    exec_sql(&db, "INSERT INTO l_item VALUES (104, 12, 250.0)");

    let ep3 = mcp.call_tool(ToolCallRequest {
        id: "mj-3".into(),
        tool: "dbsp.multi_join_sync".into(),
        arguments: HashMap::from([
            ("session".into(), json!("durable_3way")),
            ("specs".into(), specs_json),
            ("group_table_idx".into(), json!(0)),
            ("measure_op".into(), json!("product")),
            ("verify_exact".into(), json!(true)),
        ]),
    });
    let ep3_res = ep3.result.expect("ep3_res");
    assert_eq!(ep3_res["receipt"]["sync_mode"].as_str(), Some("cdc_zero_scan"));
    assert_eq!(ep3_res["receipt"]["epoch"].as_u64(), Some(3));
    assert!(
        ep3_res["receipt"]["max_abs_error_vs_full_join"]
            .as_f64()
            .unwrap_or(1.0)
            < 1e-9
    );

    // Cross-check against full 3-table SQL JOIN
    let sql_3way = exec_sql(
        &db,
        "SELECT c.region, SUM(c.mult * o.disc * l.price) FROM c_tier c JOIN o_head o ON c.cid = o.cid JOIN l_item l ON o.oid = l.oid GROUP BY c.region ORDER BY c.region",
    );
    let ivm_groups = ep3_res["receipt"]["groups"].as_array().expect("groups");
    assert_eq!(ivm_groups.len(), sql_3way.rows.len());
    for (ig, sr) in ivm_groups.iter().zip(sql_3way.rows.iter()) {
        assert_eq!(ig["group_key"].as_str(), sr[0].as_str());
        let ivm_sum = ig["weighted_sum"].as_f64().unwrap_or(0.0);
        let ref_sum = sr[1].as_f64().unwrap_or(-999.0);
        assert!((ivm_sum - ref_sum).abs() < 1e-7);
    }

    // 5. Verify Vectorized `TPC-H` `Q01` (Single-Pass Stack-Tile `FastDictAgg` + CSE),
    //    `Q06` (Selectivity-Sorted `WHERE` + Sparse `JFL2`), and `Q13` (Fused Outer-Histogram `LEFT OUTER JOIN` + SWAR `LIKE`)
    exec_sql(
        &db,
        "CREATE TABLE tpch_li (l_returnflag TEXT, l_linestatus TEXT, l_quantity INT, l_extendedprice DOUBLE PRECISION, l_discount DOUBLE PRECISION, l_tax DOUBLE PRECISION, l_shipdate TEXT)",
    );
    let mut li_vals = Vec::with_capacity(200);
    for i in 0..200 {
        let rf = if i % 3 == 0 { "R" } else { "A" };
        let ls = if i % 2 == 0 { "F" } else { "O" };
        let qty = (i % 40) + 1;
        let ep = 100.0 + (i as f64) * 12.5;
        let disc = ((i % 10) as f64) * 0.01;
        let tax = ((i % 8) as f64) * 0.01;
        let sd = if i < 140 { "1994-06-15" } else { "1996-02-10" };
        li_vals.push(format!(
            "('{rf}', '{ls}', {qty}, {ep:.2}, {disc:.2}, {tax:.2}, '{sd}')"
        ));
    }
    exec_sql(
        &db,
        &format!("INSERT INTO tpch_li VALUES {}", li_vals.join(", ")),
    );

    let q01 = exec_sql(
        &db,
        "SELECT l_returnflag, l_linestatus, SUM(l_quantity), SUM(l_extendedprice), SUM(l_extendedprice * (1 - l_discount)), SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax)), AVG(l_quantity), AVG(l_extendedprice), AVG(l_discount), COUNT(*) FROM tpch_li WHERE l_shipdate <= '1998-09-02' GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus",
    );
    assert_eq!(q01.rows.len(), 4);
    let total_q01_cnt: i64 = q01.rows.iter().map(|r| r[9].as_i64().unwrap_or(0)).sum();
    assert_eq!(total_q01_cnt, 200);

    let q06 = exec_sql(
        &db,
        "SELECT SUM(l_extendedprice * l_discount) FROM tpch_li WHERE l_shipdate >= '1994-01-01' AND l_shipdate < '1995-01-01' AND l_discount >= 0.05 AND l_discount <= 0.07 AND l_quantity < 24",
    );
    assert_eq!(q06.rows.len(), 1);
    assert!(q06.rows[0][0].as_f64().unwrap_or(0.0) > 0.0);

    // Q13 Fused Outer-Histogram `LEFT OUTER JOIN` + SWAR `%special%requests%`
    exec_sql(&db, "CREATE TABLE tpch_cust (c_custkey INT PRIMARY KEY)");
    exec_sql(
        &db,
        "CREATE TABLE tpch_ord (o_orderkey INT PRIMARY KEY, o_custkey INT, o_comment TEXT)",
    );
    let cust_vals: Vec<String> = (1..=30).map(|k| format!("({k})")).collect();
    exec_sql(
        &db,
        &format!("INSERT INTO tpch_cust VALUES {}", cust_vals.join(", ")),
    );
    let mut ord_vals = Vec::new();
    for oid in 1..=90 {
        let ck = (oid % 20) + 1; // customers 21..=30 have 0 orders!
        let cmt = if oid % 7 == 0 {
            "urgent special pending requests package"
        } else {
            "furiously regular packages sleep quietly"
        };
        ord_vals.push(format!("({oid}, {ck}, '{cmt}')"));
    }
    exec_sql(
        &db,
        &format!("INSERT INTO tpch_ord VALUES {}", ord_vals.join(", ")),
    );

    let q13 = exec_sql(
        &db,
        "SELECT c_count, COUNT(*) AS custdist FROM (SELECT c_custkey, COUNT(o_orderkey) FROM tpch_cust LEFT OUTER JOIN tpch_ord ON c_custkey = o_custkey AND o_comment NOT LIKE '%special%requests%' GROUP BY c_custkey) AS c_orders (c_custkey, c_count) GROUP BY c_count ORDER BY custdist DESC, c_count DESC",
    );
    let total_custs: i64 = q13.rows.iter().map(|r| r[1].as_i64().unwrap_or(0)).sum();
    assert_eq!(total_custs, 30);
    // Customers 21..=30 (at least 10 customers) must appear in the `c_count == 0` bucket!
    let zero_bucket = q13
        .rows
        .iter()
        .find(|r| r[0].as_i64() == Some(0))
        .map(|r| r[1].as_i64().unwrap_or(0))
        .unwrap_or(0);
    assert!(zero_bucket >= 10, "expected >= 10 zero-order customers, got {zero_bucket}");
}
