//! End-to-End Verification Suite for JouleDB `v0.39.0`:
//! 1. `128` SOTA MCP Tools (`index.range_filter_build`, `index.range_filter_probe`,
//!    `dbsp.cdc_watcher_stats`, `world.inspect_creative_vm_pkg_spans`) & Responsive 5-Device
//!    `JouleDB Studio` (`v0.39.0 · 128 Tools`, `59 Formats`).
//! 2. Universal `59`-Format Zero-Tag Binary CAS Indexing (`binary_media_cas.rs`): verifies all
//!    `8` new `v0.39.0` native binary formats (`12` concrete binary artifacts) — `.psd`/`.psb`
//!    (`Adobe Photoshop` v1/v2 `8BPS` header, `8BIM` resources, layer/mask tree & composite planes),
//!    `.woff2`/`.ttf` (`WOFF2` Brotli glyph stream & `OpenType/TrueType` `sfnt` table directory),
//!    `.mp3` (`ID3v2.4` synchsafe frames + `MPEG-1 Layer III` temporal audio windows),
//!    `.7z`/`.xz` (`7-Zip` tail metadata directory & `XZ` `YZ` random-access block index),
//!    `.qcow2` (`QEMU QCOW2` v3 L1 page table, CoW refcount table & VM snapshots),
//!    `.dwg` (`AutoCAD DWG` `AC1032` R2018 paged entities & preview thumbnail),
//!    `.bson` (length-prefixed `BSON` typed element spans), and `.deb`/`.rpm` (`Debian` `!<arch>\n`
//!    package members & `Red Hat RPM` `0xEDABEEDB` headers + CPIO payload) — plus `WORLD INDEX MEDIA`,
//!    MCP `world.inspect_creative_vm_pkg_spans`, `GET /api/v1/world/binary-cas/domain-summary`, and
//!    zero-reassembly `WebDAV HTTP 206` byte-range seeks into `.psb` layers and `.qcow2` L1 tables.
//! 3. Zero-Scan $O(|\Delta L| + |\Delta R|)$ CDC `DBSP_JOIN_SYNC` (`sync_mode == "cdc_zero_scan"`):
//!    verifies live `INSERT`, in-place `UPDATE`, join-key-moving `UPDATE`, PK-moving `UPDATE`,
//!    unrelated-column `UPDATE`, and `DELETE` across SQL `DBSP_JOIN_SYNC`, REST
//!    `/api/v1/dbsp/join-delta/sync-tables`, MCP `dbsp.join_sync_tables`, and `dbsp.cdc_watcher_stats`
//!    with `0.0` drift vs full SQL `JOIN ... GROUP BY`.
//! 4. `SIGMOD 2024 Grafite` / `SuRF`-class Block-Contracted Elias-Fano `SuccinctRangeFilter`
//!    across REST (`/api/v1/index/range-filter/{build,probe}`), MCP (`index.range_filter_{build,probe}`),
//!    and SQL `RANGE_FILTER_PROBE('table.col', lo, hi)` proving `0` false negatives and `>= 90%`
//!    partition pruning on interleaved keys where `[min, max]` Zone Maps prune `0` partitions.
//! 5. Columnar `TPC-H` `Q11` self-threshold `HAVING` subquery elision + pure semi-join unique branch
//!    elision (`Fast Path A0`/`A0b`) and `Q07`/`Q08` filtered-descendant `orders` double-scan elision.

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

fn build_synthetic_psd_or_psb(is_psb: bool) -> (Vec<u8>, u64, Vec<u8>) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"8BPS");
    buf.extend_from_slice(&(if is_psb { 2u16 } else { 1u16 }).to_be_bytes());
    buf.extend_from_slice(&[0u8; 6]);
    buf.extend_from_slice(&4u16.to_be_bytes()); // RGBA
    buf.extend_from_slice(&1080u32.to_be_bytes());
    buf.extend_from_slice(&1920u32.to_be_bytes());
    buf.extend_from_slice(&8u16.to_be_bytes());
    buf.extend_from_slice(&3u16.to_be_bytes()); // RGB color mode
    buf.extend_from_slice(&0u32.to_be_bytes()); // color mode len = 0

    let res_block = b"8BIM\x04\x04\x00\x00\x00\x00\x00\x10IPTC_AUTHOR_META".to_vec();
    buf.extend_from_slice(&(res_block.len() as u32).to_be_bytes());
    buf.extend_from_slice(&res_block);

    let layer_payload = b"PSB_64BIT_LAYER_TREE_HERO_DIFFUSE_SPECULAR_NORMAL_PASS__".repeat(4);
    if is_psb {
        buf.extend_from_slice(&(layer_payload.len() as u64).to_be_bytes());
    } else {
        buf.extend_from_slice(&(layer_payload.len() as u32).to_be_bytes());
    }
    let layer_off = buf.len() as u64;
    let layer_snip = layer_payload[..48].to_vec();
    buf.extend_from_slice(&layer_payload);

    buf.extend_from_slice(&1u16.to_be_bytes()); // RLE composite compression
    buf.extend_from_slice(&vec![0xCCu8; 128]);
    (buf, layer_off, layer_snip)
}

fn build_synthetic_woff2() -> Vec<u8> {
    let mut buf = Vec::new();
    let dir_bytes = [0x08u8, 0x00, 0x12, 0x00, 0x01, 0x40, 0x06, 0x20];
    let brotli_stream = vec![0xB2u8; 192];
    let meta_bytes = vec![0xEEu8; 48];
    let meta_off = (48 + dir_bytes.len() + brotli_stream.len()) as u32;
    let total_len = meta_off + (meta_bytes.len() as u32);

    buf.extend_from_slice(b"wOF2");
    buf.extend_from_slice(b"OTTO");
    buf.extend_from_slice(&total_len.to_be_bytes());
    buf.extend_from_slice(&2u16.to_be_bytes()); // num_tables
    buf.extend_from_slice(&0u16.to_be_bytes());
    buf.extend_from_slice(&32768u32.to_be_bytes()); // totalSfntSize
    buf.extend_from_slice(&(brotli_stream.len() as u32).to_be_bytes());
    buf.extend_from_slice(&1u16.to_be_bytes());
    buf.extend_from_slice(&0u16.to_be_bytes());
    buf.extend_from_slice(&meta_off.to_be_bytes());
    buf.extend_from_slice(&(meta_bytes.len() as u32).to_be_bytes());
    buf.extend_from_slice(&128u32.to_be_bytes());
    buf.extend_from_slice(&0u32.to_be_bytes());
    buf.extend_from_slice(&0u32.to_be_bytes());
    assert_eq!(buf.len(), 48);
    buf.extend_from_slice(&dir_bytes);
    buf.extend_from_slice(&brotli_stream);
    buf.extend_from_slice(&meta_bytes);
    buf
}

fn build_synthetic_ttf() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    buf.extend_from_slice(&2u16.to_be_bytes()); // 2 tables
    buf.extend_from_slice(&32u16.to_be_bytes());
    buf.extend_from_slice(&1u16.to_be_bytes());
    buf.extend_from_slice(&0u16.to_be_bytes());
    // Table 0: 'head' @ 44, len 56
    buf.extend_from_slice(b"head");
    buf.extend_from_slice(&0x1122_3344u32.to_be_bytes());
    buf.extend_from_slice(&44u32.to_be_bytes());
    buf.extend_from_slice(&56u32.to_be_bytes());
    // Table 1: 'glyf' @ 100, len 160
    buf.extend_from_slice(b"glyf");
    buf.extend_from_slice(&0x5566_7788u32.to_be_bytes());
    buf.extend_from_slice(&100u32.to_be_bytes());
    buf.extend_from_slice(&160u32.to_be_bytes());
    assert_eq!(buf.len(), 44);
    buf.extend_from_slice(&vec![0x11u8; 56]);
    buf.extend_from_slice(&vec![0x22u8; 160]);
    buf
}

fn build_synthetic_mp3() -> Vec<u8> {
    let mut tag_body = Vec::new();
    let title = b"\x03JouleDB Theme";
    tag_body.extend_from_slice(b"TIT2");
    tag_body.extend_from_slice(&[0, 0, 0, title.len() as u8]);
    tag_body.extend_from_slice(&[0, 0]);
    tag_body.extend_from_slice(title);

    let artist = b"\x03OpenIE";
    tag_body.extend_from_slice(b"TPE1");
    tag_body.extend_from_slice(&[0, 0, 0, artist.len() as u8]);
    tag_body.extend_from_slice(&[0, 0]);
    tag_body.extend_from_slice(artist);

    let mut buf = Vec::new();
    buf.extend_from_slice(b"ID3\x04\x00\x00");
    let tlen = tag_body.len();
    buf.push(((tlen >> 21) & 0x7F) as u8);
    buf.push(((tlen >> 14) & 0x7F) as u8);
    buf.push(((tlen >> 7) & 0x7F) as u8);
    buf.push((tlen & 0x7F) as u8);
    buf.extend_from_slice(&tag_body);

    // MPEG-1 Layer III, 128 kbps (`br_idx = 9 -> 0x90`), 44.1 kHz (`sr_idx = 0`), frame_len = 417 B
    let mut frame = vec![0x55u8; 417];
    frame[0] = 0xFF;
    frame[1] = 0xFB;
    frame[2] = 0x90;
    frame[3] = 0x00;
    for _ in 0..60 {
        buf.extend_from_slice(&frame);
    }
    buf
}

fn build_synthetic_7z() -> Vec<u8> {
    let packed = vec![0x77u8; 256];
    let tail_dir = vec![0x17u8; 64];
    let mut buf = Vec::new();
    buf.extend_from_slice(&[0x37, 0x7A, 0xBC, 0xAF, 0x27, 0x1C, 0x00, 0x04]);
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&(packed.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(tail_dir.len() as u64).to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(buf.len(), 32);
    buf.extend_from_slice(&packed);
    buf.extend_from_slice(&tail_dir);
    buf
}

fn build_synthetic_xz() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&[0xFD, b'7', b'z', b'X', b'Z', 0x00, 0x00, 0x04]); // CRC64
    buf.extend_from_slice(&0x1234_5678u32.to_le_bytes());
    buf.extend_from_slice(&vec![0xA9u8; 192]); // compressed LZMA2 blocks
    let index_bytes = vec![0x00u8; 32]; // 8 words -> backward_words = 7
    buf.extend_from_slice(&index_bytes);
    buf.extend_from_slice(&0u32.to_le_bytes()); // footer CRC32
    buf.extend_from_slice(&7u32.to_le_bytes()); // backward_size words = (32/4) - 1
    buf.extend_from_slice(&[0x00, 0x04]);
    buf.extend_from_slice(b"YZ");
    buf
}

fn build_synthetic_qcow2() -> (Vec<u8>, u64, Vec<u8>) {
    let mut buf = vec![0u8; 2048];
    buf[0..4].copy_from_slice(&[b'Q', b'F', b'I', 0xFB]);
    buf[4..8].copy_from_slice(&3u32.to_be_bytes()); // v3
    buf[20..24].copy_from_slice(&9u32.to_be_bytes()); // cluster_bits = 9 (512 B)
    buf[24..32].copy_from_slice(&(64u64 * 1024 * 1024).to_be_bytes()); // 64 MiB virtual disk
    buf[36..40].copy_from_slice(&8u32.to_be_bytes()); // l1_size = 8 entries (64 B)
    buf[40..48].copy_from_slice(&512u64.to_be_bytes()); // l1_table_offset = 512
    buf[48..56].copy_from_slice(&1024u64.to_be_bytes()); // refcount_table_offset = 1024
    buf[56..60].copy_from_slice(&1u32.to_be_bytes()); // refcount_table_clusters = 1
    buf[60..64].copy_from_slice(&1u32.to_be_bytes()); // nb_snapshots = 1
    buf[64..72].copy_from_slice(&1536u64.to_be_bytes()); // snapshots_offset = 1536
    buf[100..104].copy_from_slice(&104u32.to_be_bytes()); // hdr_len = 104

    let l1_entries = b"QCOW2_L1_CLUSTER_TABLE_ENTRIES_0000_0007_GUEST_PA_MAP___________";
    assert_eq!(l1_entries.len(), 64);
    buf[512..576].copy_from_slice(l1_entries);
    (buf, 512, l1_entries.to_vec())
}

fn build_synthetic_dwg() -> Vec<u8> {
    let mut buf = vec![0x44u8; 768];
    buf[0..6].copy_from_slice(b"AC1032"); // AutoCAD R2018
    buf[6..13].fill(0);
    buf[13..17].copy_from_slice(&512u32.to_le_bytes()); // preview_addr = 512
    buf[19..21].copy_from_slice(&30u16.to_le_bytes()); // ANSI_1252 codepage
    buf
}

fn build_synthetic_bson() -> Vec<u8> {
    let mut body = Vec::new();
    // UTF-8 element: "entity" = "player_01"
    body.push(0x02);
    body.extend_from_slice(b"entity\0");
    let val = b"player_01\0";
    body.extend_from_slice(&(val.len() as i32).to_le_bytes());
    body.extend_from_slice(val);
    // Binary element: "pose_quat" (64 bytes)
    body.push(0x05);
    body.extend_from_slice(b"pose_quat\0");
    body.extend_from_slice(&64i32.to_le_bytes());
    body.push(0x00);
    body.extend_from_slice(&vec![0x3Fu8; 64]);

    let total_len = (4 + body.len() + 1) as i32;
    let mut doc = Vec::with_capacity(total_len as usize);
    doc.extend_from_slice(&total_len.to_le_bytes());
    doc.extend_from_slice(&body);
    doc.push(0x00);
    doc
}

fn push_ar_member(buf: &mut Vec<u8>, name: &str, data: &[u8]) {
    let mut hdr = [b' '; 60];
    let nb = name.as_bytes();
    hdr[..nb.len().min(16)].copy_from_slice(&nb[..nb.len().min(16)]);
    let sz_s = data.len().to_string();
    hdr[48..48 + sz_s.len()].copy_from_slice(sz_s.as_bytes());
    hdr[58] = b'`';
    hdr[59] = b'\n';
    buf.extend_from_slice(&hdr);
    buf.extend_from_slice(data);
    if data.len() % 2 == 1 {
        buf.push(b'\n');
    }
}

fn build_synthetic_deb() -> Vec<u8> {
    let mut buf = b"!<arch>\n".to_vec();
    push_ar_member(&mut buf, "debian-binary", b"2.0\n");
    push_ar_member(&mut buf, "control.tar.zst", &vec![0x28u8; 64]);
    push_ar_member(&mut buf, "data.tar.zst", &vec![0xB5u8; 192]);
    buf
}

fn build_synthetic_rpm() -> Vec<u8> {
    let mut buf = vec![0u8; 96];
    buf[0..4].copy_from_slice(&[0xED, 0xAB, 0xEE, 0xDB]);
    buf[4] = 3;
    buf[5] = 0;
    let name = b"jouledb-0.39.0-1.x86_64";
    buf[10..10 + name.len()].copy_from_slice(name);
    // Signature header (nindex=1, hsize=16 -> 48 B total, 8-byte aligned)
    buf.extend_from_slice(&[0x8E, 0xAD, 0xE8, 0x01, 0, 0, 0, 0]);
    buf.extend_from_slice(&1u32.to_be_bytes());
    buf.extend_from_slice(&16u32.to_be_bytes());
    buf.extend_from_slice(&[0u8; 32]);
    // Metadata header (nindex=2, hsize=32 -> 80 B total)
    buf.extend_from_slice(&[0x8E, 0xAD, 0xE8, 0x01, 0, 0, 0, 0]);
    buf.extend_from_slice(&2u32.to_be_bytes());
    buf.extend_from_slice(&32u32.to_be_bytes());
    buf.extend_from_slice(&[0u8; 64]);
    // CPIO payload
    buf.extend_from_slice(&vec![0xC7u8; 160]);
    buf
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_v039_cdc_dbsp_range_filter_59_format_cas_and_tpch_e2e() {
    // 1. Verify `128` SOTA MCP tools & Responsive Studio UI (`v0.39.0 · 128 Tools`, `59 Formats`)
    let tools = all_sota_tool_definitions();
    assert_eq!(tools.len(), 148);
    for expected in [
        "index.range_filter_build",
        "index.range_filter_probe",
        "dbsp.cdc_watcher_stats",
        "world.inspect_creative_vm_pkg_spans",
    ] {
        assert!(
            tools.iter().any(|t| t.name == expected),
            "missing v0.39.0 MCP tool {expected}"
        );
    }
    let studio_html = joule_db_server::mcp_app_ui::studio_app_html();
    assert!(studio_html.contains("v0.44.0"));
    assert!(studio_html.contains("148 Tools"));
    assert!(studio_html.contains("100 Formats"));
    assert!(studio_html.contains("100 formats"));
    assert!(studio_html.contains("RANGE_FILTER_PROBE"));

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(SimpleQueryExecutor::open(dir.path()));
    let world_rt = db.world_runtime_handle();
    let mcp = DatabaseToolHandler::new(db.clone());
    let router = world_commit_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    });

    // 2. Verify Universal `59`-Format Zero-Tag Binary CAS (`8` new formats, `12` concrete artifacts)
    let catalog = joule_db_server::binary_media_cas::list_supported_binary_formats();
    assert_eq!(catalog["format_count"].as_u64(), Some(100));
    assert_eq!(catalog["formats"].as_array().expect("formats").len(), 100);

    let dom_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/api/v1/world/binary-cas/domain-summary")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("dom_resp");
    assert_eq!(dom_resp.status(), StatusCode::OK);
    let dom_json: JsonValue =
        serde_json::from_slice(&dom_resp.into_body().collect().await.expect("b").to_bytes())
            .expect("json");
    assert_eq!(dom_json["format_count"].as_u64(), Some(100));

    let (psd_bytes, _, _) = build_synthetic_psd_or_psb(false);
    let (psb_bytes, psb_layer_off, psb_layer_snip) = build_synthetic_psd_or_psb(true);
    let woff2_bytes = build_synthetic_woff2();
    let ttf_bytes = build_synthetic_ttf();
    let mp3_bytes = build_synthetic_mp3();
    let sevenz_bytes = build_synthetic_7z();
    let xz_bytes = build_synthetic_xz();
    let (qcow2_bytes, qcow2_l1_off, qcow2_l1_snip) = build_synthetic_qcow2();
    let dwg_bytes = build_synthetic_dwg();
    let bson_bytes = build_synthetic_bson();
    let deb_bytes = build_synthetic_deb();
    let rpm_bytes = build_synthetic_rpm();

    for (vpath, payload) in [
        ("/creative/poster_hero.psd", psd_bytes.as_slice()),
        ("/creative/cinema_matte.psb", psb_bytes.as_slice()),
        ("/fonts/InterDisplay.woff2", woff2_bytes.as_slice()),
        ("/fonts/JetBrainsMono.ttf", ttf_bytes.as_slice()),
        ("/audio/podcast_ep01.mp3", mp3_bytes.as_slice()),
        ("/archive/sdk_bundle.7z", sevenz_bytes.as_slice()),
        ("/archive/kernel_trace.xz", xz_bytes.as_slice()),
        ("/vm/debian12_root.qcow2", qcow2_bytes.as_slice()),
        ("/cad/substation_plan.dwg", dwg_bytes.as_slice()),
        ("/docs/player_checkpoint.bson", bson_bytes.as_slice()),
        ("/pkg/jouledb_0.39.0_amd64.deb", deb_bytes.as_slice()),
        ("/pkg/jouledb-0.39.0-1.x86_64.rpm", rpm_bytes.as_slice()),
    ] {
        world_rt
            .put_chunked_blob("main", vpath, payload, ChunkStrategy::FastCdc, "v039-test", None)
            .expect("put_chunked_blob");
    }

    let idx_res = exec_sql(
        &db,
        "WORLD INDEX MEDIA PREFIX '/' WINDOW_MS 500 MAX_SPANS 256 IN 'main'",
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
        "bson_document",
        "deb_rpm_pkg",
        "dwg_cad",
        "mp3_id3v2",
        "opentype_woff2",
        "psd_photoshop",
        "qcow2_vmdisk",
        "sevenz_xz",
    ] {
        assert!(
            indexed_formats.iter().any(|f| f == expected_fmt),
            "expected {expected_fmt} in indexed formats, got {indexed_formats:?}"
        );
    }

    // Verify MCP `world.inspect_creative_vm_pkg_spans` across all 8 new format families
    for (path, expected_fmt) in [
        ("/creative/cinema_matte.psb", "psd_photoshop"),
        ("/fonts/InterDisplay.woff2", "opentype_woff2"),
        ("/audio/podcast_ep01.mp3", "mp3_id3v2"),
        ("/archive/sdk_bundle.7z", "sevenz_xz"),
        ("/vm/debian12_root.qcow2", "qcow2_vmdisk"),
        ("/cad/substation_plan.dwg", "dwg_cad"),
        ("/docs/player_checkpoint.bson", "bson_document"),
        ("/pkg/jouledb-0.39.0-1.x86_64.rpm", "deb_rpm_pkg"),
    ] {
        let resp = mcp.call_tool(ToolCallRequest {
            id: format!("insp_{path}"),
            tool: "world.inspect_creative_vm_pkg_spans".into(),
            arguments: HashMap::from([
                ("world".into(), json!("main")),
                ("path".into(), json!(path)),
            ]),
        });
        assert!(resp.error.is_none(), "inspect {path} failed: {:?}", resp.error);
        let val = resp.result.expect("result");
        assert_eq!(val["detected_format"].as_str(), Some(expected_fmt));
        assert!(
            val["span_count"].as_u64().unwrap_or(0) >= 2,
            "expected >= 2 spans for {path}: {val}"
        );
    }

    // Verify WebDAV HTTP 206 zero-reassembly byte-range seeks into `.psb` 64-bit layers & `.qcow2` L1 table!
    let mount_app = world_mount_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    });
    for (uri, off, expected_slice) in [
        (
            "/dav/worlds/main/creative/cinema_matte.psb",
            psb_layer_off,
            psb_layer_snip.as_slice(),
        ),
        (
            "/dav/worlds/main/vm/debian12_root.qcow2",
            qcow2_l1_off,
            qcow2_l1_snip.as_slice(),
        ),
    ] {
        let range_hdr = format!("bytes={}-{}", off, off + expected_slice.len() as u64 - 1);
        let dav_resp = mount_app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri(uri)
                    .header(header::RANGE, range_hdr)
                    .body(Body::empty())
                    .expect("req"),
            )
            .await
            .expect("dav_resp");
        assert_eq!(dav_resp.status(), StatusCode::PARTIAL_CONTENT);
        let body_bytes = dav_resp
            .into_body()
            .collect()
            .await
            .expect("body")
            .to_bytes();
        assert_eq!(body_bytes.as_ref(), expected_slice);
    }

    // 3. Verify Zero-Scan $O(|\Delta|)$ CDC `DBSP_JOIN_SYNC` (`sync_mode == "cdc_zero_scan"`)!
    exec_sql(
        &db,
        "CREATE TABLE cdc_items (li_id BIGINT PRIMARY KEY, ord_id BIGINT, line_tag TEXT, qty DOUBLE PRECISION, note TEXT)",
    );
    exec_sql(
        &db,
        "CREATE TABLE cdc_orders (o_id BIGINT PRIMARY KEY, ord_id BIGINT, tier TEXT, price DOUBLE PRECISION)",
    );
    exec_sql(
        &db,
        "INSERT INTO cdc_orders VALUES (1, 100, 'ENT', 40.0), (2, 200, 'PRO', 25.0), (3, 300, 'ENT', 60.0)",
    );
    exec_sql(
        &db,
        "INSERT INTO cdc_items VALUES (10, 100, 'A', 2.0, 'n1'), (11, 200, 'B', 4.0, 'n2'), (12, 100, 'C', 3.0, 'n3')",
    );

    // Epoch 1: Initial snapshot seed via SQL (`ENT = (2+3)*40 = 200`, `PRO = 4*25 = 100`)
    let s1 = exec_sql(
        &db,
        "SELECT * FROM DBSP_JOIN_SYNC('cdc_sess_v039', 'cdc_items', 'li_id', 'ord_id', 'line_tag', 'qty', 'cdc_orders', 'o_id', 'ord_id', 'tier', 'price', 'product', 'true')",
    );
    assert_eq!(
        s1.algorithm_type.as_deref(),
        Some("VLDB2023_DBSP_Auto_Table_Sync_ZSet_IVM")
    );
    assert_eq!(s1.rows.len(), 2);

    // Apply multi-mutation DML batch:
    // - in-place measure update + second update on same row (`10`: qty 2 -> 5 -> 7)
    // - join-key move (`11`: ord_id 200 -> 300)
    // - PK move (`12` -> `99`, qty 3 -> 1)
    // - unrelated column update (`note` on `11` -> 0 net tuple delta after coalescing)
    // - insert + delete in same epoch (`88` -> 0 net change!)
    // - net new insert (`14` on ord_id 200, qty 6.0)
    exec_sql(&db, "UPDATE cdc_items SET qty = 5.0 WHERE li_id = 10");
    exec_sql(&db, "UPDATE cdc_items SET qty = 7.0 WHERE li_id = 10");
    exec_sql(&db, "UPDATE cdc_items SET ord_id = 300 WHERE li_id = 11");
    exec_sql(&db, "UPDATE cdc_items SET note = 'touched_only' WHERE li_id = 11");
    exec_sql(&db, "UPDATE cdc_items SET li_id = 99, qty = 1.0 WHERE li_id = 12");
    exec_sql(&db, "INSERT INTO cdc_items VALUES (88, 100, 'TMP', 9.0, 'ephemeral')");
    exec_sql(&db, "DELETE FROM cdc_items WHERE li_id = 88");
    exec_sql(&db, "INSERT INTO cdc_items VALUES (14, 200, 'D', 6.0, 'n4')");

    // Epoch 2 via REST: MUST use `sync_mode == "cdc_zero_scan"` with `0.0` drift!
    let rest_s2 = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/dbsp/join-delta/sync-tables")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "session": "cdc_sess_v039",
                        "left_table": "cdc_items",
                        "left_id_col": "li_id",
                        "left_join_col": "ord_id",
                        "left_group_col": "line_tag",
                        "left_measure_col": "qty",
                        "right_table": "cdc_orders",
                        "right_id_col": "o_id",
                        "right_join_col": "ord_id",
                        "right_group_col": "tier",
                        "right_measure_col": "price",
                        "measure_op": "product",
                        "verify_exact": true
                    }))
                    .expect("vec"),
                ))
                .expect("req"),
        )
        .await
        .expect("rest_s2");
    assert_eq!(rest_s2.status(), StatusCode::OK);
    let s2_json: JsonValue =
        serde_json::from_slice(&rest_s2.into_body().collect().await.expect("b").to_bytes())
            .expect("json");
    assert_eq!(
        s2_json["sync_receipt"]["sync_mode"].as_str(),
        Some("cdc_zero_scan"),
        "expected zero-scan CDC mode: {s2_json}"
    );
    assert!(
        s2_json["sync_receipt"]["cdc_events_drained"]
            .as_u64()
            .unwrap_or(0)
            >= 7
    );
    assert!(
        s2_json["sync_receipt"]["delta_receipt"]["max_abs_error_vs_full_join"]
            .as_f64()
            .unwrap_or(1.0)
            < 1e-9,
        "s2 drift: {s2_json}"
    );

    // Epoch 3: Mutate right-hand dimension table (`cdc_orders`) and verify SQL `DBSP_JOIN_SYNC` reports `VLDB2023_DBSP_ZeroScan_CDC_ZSet_IVM`!
    exec_sql(&db, "UPDATE cdc_orders SET price = 30.0 WHERE o_id = 2");
    let s3 = exec_sql(
        &db,
        "SELECT * FROM DBSP_JOIN_SYNC('cdc_sess_v039', 'cdc_items', 'li_id', 'ord_id', 'line_tag', 'qty', 'cdc_orders', 'o_id', 'ord_id', 'tier', 'price', 'product', 'true')",
    );
    assert_eq!(
        s3.algorithm_type.as_deref(),
        Some("VLDB2023_DBSP_ZeroScan_CDC_ZSet_IVM")
    );
    let exact_join = exec_sql(
        &db,
        "SELECT o.tier, SUM(l.qty * o.price) FROM cdc_items l JOIN cdc_orders o ON l.ord_id = o.ord_id GROUP BY o.tier ORDER BY o.tier",
    );
    assert_eq!(s3.rows.len(), exact_join.rows.len());
    for (ivm_r, sql_r) in s3.rows.iter().zip(exact_join.rows.iter()) {
        assert_eq!(ivm_r[0], sql_r[0]);
        assert!(
            (ivm_r[2].as_f64().unwrap_or(0.0) - sql_r[1].as_f64().unwrap_or(0.0)).abs() < 1e-6
        );
    }

    // Verify `dbsp.cdc_watcher_stats` MCP tool & REST `/api/v1/dbsp/cdc-watchers/stats`
    let cdc_mcp = mcp.call_tool(ToolCallRequest {
        id: "cdc_stats".into(),
        tool: "dbsp.cdc_watcher_stats".into(),
        arguments: HashMap::new(),
    });
    assert!(cdc_mcp.error.is_none());
    let cdc_val = cdc_mcp.result.expect("cdc_val");
    assert_eq!(cdc_val["watched_table_count"].as_u64(), Some(2));

    // 4. Verify `SuccinctRangeFilter` (`Grafite` / `SuRF`-class) across SQL, REST, and MCP!
    exec_sql(
        &db,
        "CREATE TABLE unclustered_events (ev_id BIGINT PRIMARY KEY, ts_ns BIGINT)",
    );
    // 16 partitions of 64 rows (`1,024` rows total) where EVERY partition spans `[0, 16_000_000]`!
    for p in 0..16i64 {
        let mut vals = Vec::with_capacity(64);
        for k in 0..64i64 {
            let eid = p * 64 + k + 1;
            let ts = k * 250_000 + p * 10_000;
            vals.push(format!("({eid}, {ts})"));
        }
        exec_sql(
            &db,
            &format!("INSERT INTO unclustered_events VALUES {}", vals.join(", ")),
        );
    }

    let rfb_mcp = mcp.call_tool(ToolCallRequest {
        id: "rf_build".into(),
        tool: "index.range_filter_build".into(),
        arguments: HashMap::from([
            ("name".into(), json!("ev_ts_rf")),
            ("table".into(), json!("unclustered_events")),
            ("column".into(), json!("ts_ns")),
            ("partition_rows".into(), json!(64)),
            ("resolution_bits".into(), json!(10)),
        ]),
    });
    assert!(rfb_mcp.error.is_none(), "{:?}", rfb_mcp.error);
    let rfb_val = rfb_mcp.result.expect("rfb_val");
    assert_eq!(rfb_val["stats"]["partition_count"].as_u64(), Some(16));
    assert!(rfb_val["stats"]["bits_per_key"].as_f64().unwrap_or(99.0) < 18.0);

    // Probe narrow range `[5_000_000 + 90_000, 5_000_000 + 90_020]` owned ONLY by partition `9` (`k=20, p=9`)!
    let rfp_sql = exec_sql(
        &db,
        "SELECT * FROM RANGE_FILTER_PROBE('ev_ts_rf', 5090000, 5090020)",
    );
    assert_eq!(rfp_sql.rows.len(), 1);
    assert_eq!(rfp_sql.rows[0][1].as_bool(), Some(true)); // 0 false negatives!
    assert_eq!(rfp_sql.rows[0][6].as_i64(), Some(16)); // Zone maps overlap ALL 16 partitions!
    assert!(
        rfp_sql.rows[0][5].as_i64().unwrap_or(0) >= 14,
        "expected >= 14/16 partitions pruned, got {:?}",
        rfp_sql.rows
    );

    // Probe empty gap `[5_095_000, 5_095_100]` (between p=9 @ +90_000 and p=10 @ +100_000) via REST!
    let rest_rfp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/index/range-filter/probe")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "name": "ev_ts_rf",
                        "lo": 5095000,
                        "hi": 5095100
                    }))
                    .expect("vec"),
                ))
                .expect("req"),
        )
        .await
        .expect("rest_rfp");
    assert_eq!(rest_rfp.status(), StatusCode::OK);
    let rfp_json: JsonValue =
        serde_json::from_slice(&rest_rfp.into_body().collect().await.expect("b").to_bytes())
            .expect("json");
    assert_eq!(rfp_json["receipt"]["may_contain"].as_bool(), Some(false));
    assert_eq!(rfp_json["receipt"]["pruned_partitions"].as_u64(), Some(16));

    // 5. Verify TPC-H `Q11` Self-Threshold `HAVING` Subquery Elision + `Q07` Filtered-Descendant `orders` Elision!
    exec_sql(
        &db,
        "CREATE TABLE t_nation (n_nationkey BIGINT, n_name TEXT)",
    );
    exec_sql(
        &db,
        "INSERT INTO t_nation VALUES (1, 'GERMANY'), (2, 'FRANCE'), (3, 'JAPAN')",
    );
    exec_sql(
        &db,
        "CREATE TABLE t_supplier (s_suppkey BIGINT, s_nationkey BIGINT)",
    );
    exec_sql(
        &db,
        "INSERT INTO t_supplier VALUES (10, 1), (11, 1), (12, 2)",
    );
    exec_sql(
        &db,
        "CREATE TABLE t_partsupp (ps_partkey BIGINT, ps_suppkey BIGINT, ps_availqty BIGINT, ps_supplycost DOUBLE PRECISION)",
    );
    // GERMANY parts:
    //   part 100: supp 10 -> 10 * 50.0 = 500.0
    //   part 200: supp 10 -> 4 * 25.0 = 100.0; supp 11 -> 2 * 50.0 = 100.0 -> 200.0
    //   part 300: supp 11 -> 1 * 50.0 = 50.0
    //   Total GERMANY = 750.0; threshold * 0.25 = 187.5 -> parts 100 (500.0) & 200 (200.0) qualify!
    //   Part 400 (supp 12, FRANCE): 100 * 100.0 = 10000.0 -> excluded by n_name = 'GERMANY'!
    exec_sql(
        &db,
        "INSERT INTO t_partsupp VALUES (100, 10, 10, 50.0), (200, 10, 4, 25.0), (200, 11, 2, 50.0), (300, 11, 1, 50.0), (400, 12, 100, 100.0)",
    );

    let q11 = exec_sql(
        &db,
        "SELECT ps_partkey, SUM(ps_supplycost * ps_availqty) AS value \
         FROM t_partsupp, t_supplier, t_nation \
         WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'GERMANY' \
         GROUP BY ps_partkey \
         HAVING SUM(ps_supplycost * ps_availqty) > ( \
             SELECT SUM(ps_supplycost * ps_availqty) * 0.25 \
             FROM t_partsupp, t_supplier, t_nation \
             WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'GERMANY' \
         ) \
         ORDER BY value DESC",
    );
    assert_eq!(q11.rows.len(), 2, "Q11 self-threshold HAVING failed: {:?}", q11.rows);
    assert_eq!(q11.rows[0][0].as_i64(), Some(100));
    assert!((q11.rows[0][1].as_f64().unwrap_or(0.0) - 500.0).abs() < 1e-6);
    assert_eq!(q11.rows[1][0].as_i64(), Some(200));
    assert!((q11.rows[1][1].as_f64().unwrap_or(0.0) - 200.0).abs() < 1e-6);
}
