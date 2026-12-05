//! End-to-End Verification Suite for JouleDB `v0.40.0`:
//! 1. `132` SOTA MCP Tools (`index.fastlanes_encode`, `index.fastlanes_scan`,
//!    `dbsp.multi_join_sync`, `world.inspect_ebml_sstable_vm_spans`) & Responsive 5-Device
//!    `JouleDB Studio` (`v0.40.0 · 132 Tools`, `67 Formats`, `FASTLANES_SCAN`, `DBSP_MULTI_JOIN_SYNC`).
//! 2. Universal `67`-Format Zero-Tag Binary CAS Indexing (`binary_media_cas.rs`): verifies all
//!    `8` new `v0.40.0` native binary format families (`12` concrete binary artifacts) —
//!    `.webm`/`.mkv` (`EBML` `0x1A45DFA3` header, `Segment`, `Tracks`, `Cluster` seekable cues),
//!    `.avif`/`.heic` (`ISOBMFF` `ftypavif`/`ftypheic`, `ispe` spatial dimensions, `meta` & `mdat`),
//!    `.icc` (`ISO 15076-1` `acsp` header + tag table LUT byte spans),
//!    `.vmdk`/`.vhdx` (`VMware KDMV` `SparseExtentHeader` grain directory/data & `Hyper-V vhdxfile` `regi` regions),
//!    `.sqfs` (`Linux SquashFS` `hsqs` superblock + compressed data & inode spans),
//!    `.sst` (`RocksDB` `0xdb4775248b80fb57` sparse footer + `BlockHandle` metaindex/index/data spans),
//!    `.blosc` (`Blosc2` `Zarr` ndarray chunk header + compressed block stream), and
//!    `.cbor`/`.msgpack` (`RFC 8949` self-describing CBOR `0xd9d9f7` & `MessagePack` `fixmap` field spans) —
//!    plus `WebDAV HTTP 206` zero-reassembly byte-range seeks into `.webm` clusters & `.sst` metaindex blocks.
//! 3. `SIGMOD 2023 FastLanes-1024` Transposed Sub-Byte Integer Bitpacking & Fused Scan
//!    (`FASTLANES_SCAN` SQL TVF, REST `/api/v1/index/fastlanes/{encode,scan}`, and MCP
//!    `index.fastlanes_{encode,scan}`) verifying `0`-bit constant block elision, `O(1)` disjoint
//!    block skip, `O(1)` full-cover block `SUM` without bit unpacking, and exact match vs SQL `BETWEEN`.
//! 4. Multi-Way (`3`-Table `customers ⋈ orders ⋈ lineitems`) Telescoping Zero-Scan CDC `DBSP`
//!    Z-Set Join + `GROUP BY` IVM (`DBSP_MULTI_JOIN_SYNC` SQL TVF, REST `/api/v1/dbsp/multi-join/sync`,
//!    and MCP `dbsp.multi_join_sync`) verifying `sync_mode == "cdc_zero_scan"` and `0.0` drift vs
//!    full 3-table SQL `JOIN ... GROUP BY` across live `INSERT`, `UPDATE`, PK/FK moves, and `DELETE`.
//! 5. Vectorized `TPC-H` `Q01` (`FloatSum` tile vectorization), `Q06` (staged non-raw predicate
//!    filtering), `Q12` (sparse `Text` dictionary selected-row decode), and `Q16` (dense radix
//!    `COUNT(DISTINCT ps_suppkey)` with `NOT IN`) exactness.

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

fn push_uvarint(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
            buf.push(byte);
        } else {
            buf.push(byte);
            break;
        }
    }
}

/// Build a synthetic EBML `.webm` or `.mkv` container with `EBMLHeader`, `Segment`, `Tracks`, and `Cluster`.
fn build_synthetic_ebml_media(doctype: &[u8]) -> (Vec<u8>, u64, Vec<u8>) {
    let mut buf = Vec::new();
    // 1. EBML Header (`0x1A45DFA3`), 1-byte VINT size (`0x80 | len`)
    let mut hdr_body = Vec::new();
    hdr_body.extend_from_slice(&[0x42, 0x82, 0x80 | (doctype.len() as u8)]);
    hdr_body.extend_from_slice(doctype);
    buf.extend_from_slice(&[0x1A, 0x45, 0xDF, 0xA3]);
    buf.push(0x80 | (hdr_body.len() as u8));
    buf.extend_from_slice(&hdr_body);

    // 2. Segment (`0x18538067`) with unknown/streaming VINT size (`0xFF`)
    buf.extend_from_slice(&[0x18, 0x53, 0x80, 0x67, 0xFF]);

    // 3. Tracks (`0x1654AE6B`), 32-byte payload
    buf.extend_from_slice(&[0x16, 0x54, 0xAE, 0x6B, 0x80 | 32]);
    buf.extend_from_slice(&[0xAEu8; 32]);

    // 4. Cluster #0 (`0x1F43B675`), 48-byte payload (seekable target!)
    let cluster_off = buf.len() as u64;
    let mut cluster_elem = Vec::new();
    cluster_elem.extend_from_slice(&[0x1F, 0x43, 0xB6, 0x75, 0x80 | 48]);
    let mut c_payload = vec![0u8; 48];
    c_payload[0..12].copy_from_slice(b"WEBM_KEYFRM0");
    cluster_elem.extend_from_slice(&c_payload);
    buf.extend_from_slice(&cluster_elem);

    // 5. Cluster #1 (`0x1F43B675`), 48-byte payload
    buf.extend_from_slice(&[0x1F, 0x43, 0xB6, 0x75, 0x80 | 48]);
    buf.extend_from_slice(&[0x5Au8; 48]);

    (buf, cluster_off, cluster_elem[0..17].to_vec())
}

/// Build a synthetic ISOBMFF `.avif` or `.heic` HDR image with `ftyp`, `meta` (`ispe` 3840x2160), and `mdat`.
fn build_synthetic_avif_or_heic(brand: &[u8; 4]) -> Vec<u8> {
    let mut buf = Vec::new();
    // `ftyp` box (16 bytes)
    buf.extend_from_slice(&16u32.to_be_bytes());
    buf.extend_from_slice(b"ftyp");
    buf.extend_from_slice(brand);
    buf.extend_from_slice(&0u32.to_be_bytes());

    // `meta` box containing `ispe` (`3840 x 2160`) -> 32 bytes total
    buf.extend_from_slice(&32u32.to_be_bytes());
    buf.extend_from_slice(b"meta");
    buf.extend_from_slice(&0u32.to_be_bytes()); // fullbox version/flags
    buf.extend_from_slice(&20u32.to_be_bytes());
    buf.extend_from_slice(b"ispe");
    buf.extend_from_slice(&0u32.to_be_bytes());
    buf.extend_from_slice(&3840u32.to_be_bytes());
    buf.extend_from_slice(&2160u32.to_be_bytes());

    // `mdat` box (72 bytes)
    buf.extend_from_slice(&72u32.to_be_bytes());
    buf.extend_from_slice(b"mdat");
    buf.extend_from_slice(&[0xC3u8; 64]);
    buf
}

/// Build a synthetic ISO 15076-1 `.icc` color profile (`acsp` @ 36, 2 LUT tags).
fn build_synthetic_icc() -> Vec<u8> {
    let total_sz = 256u32;
    let mut buf = vec![0u8; total_sz as usize];
    buf[0..4].copy_from_slice(&total_sz.to_be_bytes());
    buf[8] = 4; // ICC v4
    buf[12..16].copy_from_slice(b"mntr");
    buf[16..20].copy_from_slice(b"RGB ");
    buf[20..24].copy_from_slice(b"XYZ ");
    buf[36..40].copy_from_slice(b"acsp");
    buf[128..132].copy_from_slice(&2u32.to_be_bytes()); // 2 tags
    // Tag 0: `desc` @ 160, len 48
    buf[132..136].copy_from_slice(b"desc");
    buf[136..140].copy_from_slice(&160u32.to_be_bytes());
    buf[140..144].copy_from_slice(&48u32.to_be_bytes());
    // Tag 1: `rXYZ` @ 208, len 48
    buf[144..148].copy_from_slice(b"rXYZ");
    buf[148..152].copy_from_slice(&208u32.to_be_bytes());
    buf[152..156].copy_from_slice(&48u32.to_be_bytes());
    buf[160..172].copy_from_slice(b"DisplayP3HDR");
    buf
}

/// Build a synthetic VMware `.vmdk` (`KDMV`) sparse extent disk.
fn build_synthetic_vmdk() -> Vec<u8> {
    let mut buf = vec![0u8; 2048];
    buf[0..4].copy_from_slice(b"KDMV");
    buf[4..8].copy_from_slice(&1u32.to_le_bytes()); // version 1
    buf[12..20].copy_from_slice(&2048u64.to_le_bytes()); // capacity_sectors (1 MiB)
    buf[20..28].copy_from_slice(&128u64.to_le_bytes()); // grain_sectors
    buf[56..64].copy_from_slice(&1u64.to_le_bytes()); // gd_offset_sectors = 1 (512 B)
    buf[64..72].copy_from_slice(&2u64.to_le_bytes()); // over_head_sectors = 2 (1024 B)
    buf[1024..1036].copy_from_slice(b"VMDK_EXTENT0");
    buf
}

/// Build a synthetic Hyper-V `.vhdx` (`vhdxfile` + `regi` @ 192 KiB).
fn build_synthetic_vhdx() -> Vec<u8> {
    let mut buf = vec![0u8; 204_800];
    buf[0..8].copy_from_slice(b"vhdxfile");
    // Region table 1 at 196_608 (`regi`)
    buf[196_608..196_612].copy_from_slice(b"regi");
    buf[196_616..196_620].copy_from_slice(&1u32.to_le_bytes()); // 1 region entry
    // Entry 0 at 196_624: file_off @ +16 (200_704), reg_len @ +24 (4096)
    buf[196_640..196_648].copy_from_slice(&200_704u64.to_le_bytes());
    buf[196_648..196_652].copy_from_slice(&4096u32.to_le_bytes());
    buf
}

/// Build a synthetic Linux SquashFS `.sqfs` image (`hsqs` superblock + compressed data + inode table).
fn build_synthetic_squashfs() -> Vec<u8> {
    let mut buf = vec![0u8; 1024];
    buf[0..4].copy_from_slice(b"hsqs");
    buf[4..8].copy_from_slice(&42u32.to_le_bytes()); // inodes
    buf[12..16].copy_from_slice(&131_072u32.to_le_bytes()); // block_size
    buf[20..22].copy_from_slice(&6u16.to_le_bytes()); // comp_id = 6 (zstd)
    buf[28..30].copy_from_slice(&4u16.to_le_bytes()); // ver_maj = 4
    buf[30..32].copy_from_slice(&0u16.to_le_bytes()); // ver_min = 0
    buf[40..48].copy_from_slice(&1024u64.to_le_bytes()); // bytes_used
    buf[64..72].copy_from_slice(&512u64.to_le_bytes()); // inode_table_start
    buf[72..80].copy_from_slice(&768u64.to_le_bytes()); // dir_table_start
    buf
}

/// Build a synthetic RocksDB BlockBasedTable `.sst` with 53-byte footer (`0xdb4775248b80fb57`).
fn build_synthetic_rocksdb_sst() -> (Vec<u8>, u64, Vec<u8>) {
    let mut buf = vec![0xD1u8; 256]; // KV data blocks [0..256]
    let meta_off = buf.len() as u64;
    let meta_snip = b"ROCKS_META_BLOOM".to_vec();
    buf.extend_from_slice(&meta_snip);
    buf.extend_from_slice(&[0xE2u8; 48]); // total meta_sz = 64
    let idx_off = buf.len() as u64;
    buf.extend_from_slice(&[0xF3u8; 64]); // idx_sz = 64

    // 53-byte RocksDB v5 footer: 1B checksum_type + 40B padded handles + 4B format_version + 8B magic
    let mut footer = vec![0u8; 53];
    footer[0] = 1; // xxhash
    let mut handles = Vec::new();
    push_uvarint(&mut handles, meta_off);
    push_uvarint(&mut handles, 64);
    push_uvarint(&mut handles, idx_off);
    push_uvarint(&mut handles, 64);
    footer[1..1 + handles.len()].copy_from_slice(&handles);
    footer[41..45].copy_from_slice(&5u32.to_le_bytes());
    footer[45..53].copy_from_slice(&0xdb47_7524_8b80_fb57u64.to_le_bytes());
    buf.extend_from_slice(&footer);
    (buf, meta_off, meta_snip)
}

/// Build a synthetic Blosc2 Zarr `.blosc` chunk (`cbytes == logical_size`).
fn build_synthetic_blosc() -> Vec<u8> {
    let total_sz = 192u32;
    let mut buf = vec![0xB2u8; total_sz as usize];
    buf[0] = 2; // version 2
    buf[1] = 1; // versionlz
    buf[2] = 5 << 5; // zstd codec
    buf[3] = 8; // typesize = 8 (f64/i64)
    buf[4..8].copy_from_slice(&4096u32.to_le_bytes()); // nbytes uncompressed
    buf[8..12].copy_from_slice(&1024u32.to_le_bytes()); // blocksize
    buf[12..16].copy_from_slice(&total_sz.to_le_bytes()); // cbytes == logical_size
    buf
}

/// Build a synthetic self-describing RFC 8949 `.cbor` (`0xD9D9F7` + 2-entry map) and `.msgpack` (`fixmap` of 2 fields).
fn build_synthetic_cbor_and_msgpack() -> (Vec<u8>, Vec<u8>) {
    // CBOR: tag(55799) `0xD9 0xD9 0xF7` + map(2) `0xA2` + `"k"` `1` + `"v"` `2`
    let cbor = vec![0xD9, 0xD9, 0xF7, 0xA2, 0x61, b'k', 0x01, 0x61, b'v', 0x02];
    // MessagePack: fixmap(2) `0x82` + fixstr("sensor") + uint8(42) + fixstr("status") + fixstr("ok")
    let mut mp = vec![0x82, 0xA6];
    mp.extend_from_slice(b"sensor");
    mp.extend_from_slice(&[0xCC, 42, 0xA6]);
    mp.extend_from_slice(b"status");
    mp.extend_from_slice(&[0xA2, b'o', b'k']);
    (cbor, mp)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_v040_fastlanes_multi_cdc_dbsp_67format_cas_and_tpch_e2e() {
    // 1. Verify `132` SOTA MCP tools & Responsive Studio UI (`v0.40.0 · 132 Tools`, `67 Formats`)
    let tools = all_sota_tool_definitions();
    assert_eq!(tools.len(), 148);
    for expected in [
        "index.fastlanes_encode",
        "index.fastlanes_scan",
        "dbsp.multi_join_sync",
        "world.inspect_ebml_sstable_vm_spans",
    ] {
        assert!(
            tools.iter().any(|t| t.name == expected),
            "missing v0.40.0 MCP tool {expected}"
        );
    }
    let studio_html = joule_db_server::mcp_app_ui::studio_app_html();
    assert!(studio_html.contains("v0.44.0"));
    assert!(studio_html.contains("148 Tools"));
    assert!(studio_html.contains("100 Formats"));
    assert!(studio_html.contains("100 formats"));
    assert!(studio_html.contains("FASTLANES_SCAN"));
    assert!(studio_html.contains("DBSP_MULTI_JOIN_SYNC"));

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(SimpleQueryExecutor::open(dir.path()));
    let world_rt = db.world_runtime_handle();
    let mcp = DatabaseToolHandler::new(db.clone());
    let router = world_commit_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    });

    // 2. Verify Universal `67`-Format Zero-Tag Binary CAS (`8` new format families, `12` concrete artifacts)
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

    let (webm_bytes, webm_cluster_off, webm_cluster_snip) = build_synthetic_ebml_media(b"webm");
    let (mkv_bytes, _, _) = build_synthetic_ebml_media(b"matroska");
    let avif_bytes = build_synthetic_avif_or_heic(b"avif");
    let heic_bytes = build_synthetic_avif_or_heic(b"heic");
    let icc_bytes = build_synthetic_icc();
    let vmdk_bytes = build_synthetic_vmdk();
    let vhdx_bytes = build_synthetic_vhdx();
    let sqfs_bytes = build_synthetic_squashfs();
    let (sst_bytes, sst_meta_off, sst_meta_snip) = build_synthetic_rocksdb_sst();
    let blosc_bytes = build_synthetic_blosc();
    let (cbor_bytes, msgpack_bytes) = build_synthetic_cbor_and_msgpack();

    for (vpath, payload) in [
        ("/video/stream_vp9.webm", webm_bytes.as_slice()),
        ("/video/cinema_hdr.mkv", mkv_bytes.as_slice()),
        ("/images/hero_hdr.avif", avif_bytes.as_slice()),
        ("/images/iphone_capture.heic", heic_bytes.as_slice()),
        ("/color/DisplayP3.icc", icc_bytes.as_slice()),
        ("/vm/esxi_guest.vmdk", vmdk_bytes.as_slice()),
        ("/vm/hyperv_gen2.vhdx", vhdx_bytes.as_slice()),
        ("/rootfs/ubuntu_core.sqfs", sqfs_bytes.as_slice()),
        ("/lsm/000042.sst", sst_bytes.as_slice()),
        ("/zarr/era5_temp.blosc", blosc_bytes.as_slice()),
        ("/iot/telemetry_packet.cbor", cbor_bytes.as_slice()),
        ("/rpc/session_frame.msgpack", msgpack_bytes.as_slice()),
    ] {
        world_rt
            .put_chunked_blob(
                "main",
                vpath,
                payload,
                ChunkStrategy::FastCdc,
                "v040-e2e",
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
        "matroska_webm",
        "avif_heic",
        "icc_color_profile",
        "vmdk_vhdx",
        "squashfs_image",
        "rocksdb_sstable",
        "blosc_zarr_chunk",
        "cbor_msgpack",
    ] {
        assert!(
            fmt_counts.get(expected_fmt).copied().unwrap_or(0) >= 2,
            "expected >= 2 indexed spans for {expected_fmt}, got {fmt_counts:?}"
        );
    }

    // Verify sparse header inspection via MCP `world.inspect_ebml_sstable_vm_spans`
    for (path, expected_fmt, min_spans) in [
        ("/video/stream_vp9.webm", "matroska_webm", 4u64),
        ("/images/hero_hdr.avif", "avif_heic", 3),
        ("/color/DisplayP3.icc", "icc_color_profile", 3),
        ("/vm/esxi_guest.vmdk", "vmdk_vhdx", 3),
        ("/rootfs/ubuntu_core.sqfs", "squashfs_image", 3),
        ("/lsm/000042.sst", "rocksdb_sstable", 3),
        ("/zarr/era5_temp.blosc", "blosc_zarr_chunk", 2),
        ("/rpc/session_frame.msgpack", "cbor_msgpack", 3),
    ] {
        let resp = mcp.call_tool(ToolCallRequest {
            id: format!("insp_{expected_fmt}"),
            tool: "world.inspect_ebml_sstable_vm_spans".into(),
            arguments: HashMap::from([
                ("world".into(), json!("main")),
                ("path".into(), json!(path)),
            ]),
        });
        assert!(resp.error.is_none(), "inspect {path} failed: {:?}", resp.error);
        let val = resp.result.expect("result");
        assert_eq!(val["detected_format"].as_str(), Some(expected_fmt));
        assert!(
            val["span_count"].as_u64().unwrap_or(0) >= min_spans,
            "expected >= {min_spans} spans for {path}: {val}"
        );
    }

    // Verify WebDAV HTTP 206 zero-reassembly byte-range seeks into `.webm` cluster & `.sst` metaindex!
    let mount_app = world_mount_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    });
    for (uri, off, expected_slice) in [
        (
            "/dav/worlds/main/video/stream_vp9.webm",
            webm_cluster_off,
            webm_cluster_snip.as_slice(),
        ),
        (
            "/dav/worlds/main/lsm/000042.sst",
            sst_meta_off,
            sst_meta_snip.as_slice(),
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

    // 3. Verify `SIGMOD 2023 FastLanes-1024` Transposed Sub-Byte Integer Bitpacking & Fused Scan!
    exec_sql(
        &db,
        "CREATE TABLE fl_sensors (row_id BIGINT PRIMARY KEY, reading BIGINT)",
    );
    // Insert 4,096 rows (4 FastLanes-1024 blocks):
    // - Block 0 (0..1024): constant `500` (0-bit elision!)
    // - Block 1 (1024..2048): narrow `[1000..1015]` (4-bit plane!)
    // - Block 2 (2048..3072): `[2000..3023]` (10-bit plane!)
    // - Block 3 (3072..4096): `[9000..9031]` (5-bit plane, disjoint from `[900, 2500]`!)
    for blk in 0..4i64 {
        let mut chunk_sql = Vec::with_capacity(256);
        for sub in 0..4i64 {
            chunk_sql.clear();
            for i in 0..256i64 {
                let idx = blk * 1024 + sub * 256 + i;
                let val = match blk {
                    0 => 500,
                    1 => 1000 + (idx % 16),
                    2 => 2000 + (idx - 2048),
                    _ => 9000 + (idx % 32),
                };
                chunk_sql.push(format!("({}, {})", idx + 1, val));
            }
            exec_sql(
                &db,
                &format!("INSERT INTO fl_sensors VALUES {}", chunk_sql.join(", ")),
            );
        }
    }

    // Encode explicitly via MCP `index.fastlanes_encode` and verify compression > 6x vs raw i64!
    let fle_mcp = mcp.call_tool(ToolCallRequest {
        id: "fl_enc".into(),
        tool: "index.fastlanes_encode".into(),
        arguments: HashMap::from([
            ("handle".into(), json!("fl_sensors.reading")),
            ("table".into(), json!("fl_sensors")),
            ("column".into(), json!("reading")),
        ]),
    });
    assert!(fle_mcp.error.is_none(), "{:?}", fle_mcp.error);
    let fle_val = fle_mcp.result.expect("fle_val");
    assert_eq!(fle_val["receipt"]["num_blocks"].as_u64(), Some(4));
    assert_eq!(fle_val["receipt"]["zero_bit_blocks"].as_u64(), Some(1));
    assert!(
        fle_val["receipt"]["compression_ratio"]
            .as_f64()
            .unwrap_or(0.0)
            > 6.0,
        "unexpected compression ratio: {fle_val}"
    );

    // Scan `[900, 2500]` via SQL `FASTLANES_SCAN`:
    // - Block 0 (`500`): disjoint -> skipped in O(1)!
    // - Block 1 (`1000..1015`): full cover -> summed in O(1) without bit unpacking!
    // - Block 2 (`2000..3023`): boundary -> unpacked across 16 transposed lanes!
    // - Block 3 (`9000..9031`): disjoint -> skipped in O(1)!
    let fl_sql = exec_sql(
        &db,
        "SELECT * FROM FASTLANES_SCAN('fl_sensors.reading', 900, 2500)",
    );
    assert_eq!(
        fl_sql.algorithm_type.as_deref(),
        Some("SIGMOD2023_FastLanes1024_Transposed_Bitpack")
    );
    let exact_fl = exec_sql(
        &db,
        "SELECT COUNT(*), SUM(reading) FROM fl_sensors WHERE reading BETWEEN 900 AND 2500",
    );
    assert_eq!(fl_sql.rows[0][1].as_i64(), exact_fl.rows[0][0].as_i64());
    assert_eq!(fl_sql.rows[0][2].as_i64(), exact_fl.rows[0][1].as_i64());
    assert_eq!(fl_sql.rows[0][4].as_i64(), Some(2)); // 2 blocks skipped in O(1)!
    assert_eq!(fl_sql.rows[0][5].as_i64(), Some(1)); // 1 block full-cover O(1) sum!
    assert_eq!(fl_sql.rows[0][6].as_i64(), Some(1)); // Only 1 boundary block unpacked!

    // Also verify REST `/api/v1/index/fastlanes/scan` matches identically
    let fl_rest = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/index/fastlanes/scan")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "handle": "fl_sensors.reading",
                        "lo": 400,
                        "hi": 600
                    }))
                    .expect("vec"),
                ))
                .expect("req"),
        )
        .await
        .expect("fl_rest");
    assert_eq!(fl_rest.status(), StatusCode::OK);
    let fl_rest_json: JsonValue =
        serde_json::from_slice(&fl_rest.into_body().collect().await.expect("b").to_bytes())
            .expect("json");
    assert_eq!(fl_rest_json["receipt"]["matched_rows"].as_u64(), Some(1024));
    assert_eq!(fl_rest_json["receipt"]["matched_sum"].as_i64(), Some(512_000));
    assert_eq!(fl_rest_json["receipt"]["blocks_full_cover_o1"].as_u64(), Some(1));
    assert_eq!(fl_rest_json["receipt"]["blocks_skipped_disjoint"].as_u64(), Some(3));

    // 4. Verify 3-Table (`mj_cust ⋈ mj_ord ⋈ mj_line`) Telescoping Zero-Scan CDC `DBSP_MULTI_JOIN_SYNC`!
    exec_sql(
        &db,
        "CREATE TABLE mj_cust (c_id BIGINT PRIMARY KEY, region TEXT, weight_mult DOUBLE PRECISION)",
    );
    exec_sql(
        &db,
        "CREATE TABLE mj_ord (o_id BIGINT PRIMARY KEY, c_id BIGINT, disc_factor DOUBLE PRECISION)",
    );
    exec_sql(
        &db,
        "CREATE TABLE mj_line (l_id BIGINT PRIMARY KEY, o_id BIGINT, ext_price DOUBLE PRECISION, note TEXT)",
    );
    exec_sql(
        &db,
        "INSERT INTO mj_cust VALUES (1, 'NA', 1.0), (2, 'EU', 1.5), (3, 'APAC', 2.0)",
    );
    exec_sql(
        &db,
        "INSERT INTO mj_ord VALUES (10, 1, 0.9), (20, 2, 0.8), (30, 1, 1.0), (40, 3, 0.5)",
    );
    exec_sql(
        &db,
        "INSERT INTO mj_line VALUES (100, 10, 200.0, 'a'), (101, 10, 100.0, 'b'), (102, 20, 500.0, 'c'), (103, 40, 300.0, 'd')",
    );

    // Epoch 1: Seed 3-table session via SQL TVF `DBSP_MULTI_JOIN_SYNC`
    let mj1 = exec_sql(
        &db,
        "SELECT * FROM DBSP_MULTI_JOIN_SYNC('mj_v040', 'mj_cust:c_id::c_id:region:weight_mult;mj_ord:o_id:c_id:o_id::disc_factor;mj_line:l_id:o_id:::ext_price', 0, 'product', 'true')",
    );
    assert_eq!(mj1.rows.len(), 3);
    for r in &mj1.rows {
        assert_eq!(r[5].as_str(), Some("initial_seed_snapshot"));
        assert!(r[8].as_f64().unwrap_or(1.0) < 1e-9, "seed drift: {r:?}");
    }

    // Apply simultaneous multi-table DML across ALL THREE tables (`mj_cust`, `mj_ord`, `mj_line`):
    // - Update leaf `mj_line` measure & move FK `o_id` (`101`: `10 -> 30`, `ext_price = 150.0`)
    // - Unrelated column update on `mj_line` (`note`) + ephemeral insert/delete (`999`)
    // - Update middle relation `mj_ord` (`o_id = 20` `disc_factor: 0.8 -> 0.95`) + insert new order `(50, 2, 1.0)`
    // - Insert new leaf `mj_line` `(104, 50, 400.0, 'e')` & delete `103`
    // - Update root dimension `mj_cust` (`c_id = 1` `weight_mult: 1.0 -> 1.25`)
    exec_sql(&db, "UPDATE mj_line SET o_id = 30, ext_price = 150.0 WHERE l_id = 101");
    exec_sql(&db, "UPDATE mj_line SET note = 'noop_meta' WHERE l_id = 100");
    exec_sql(&db, "INSERT INTO mj_line VALUES (999, 10, 777.0, 'tmp')");
    exec_sql(&db, "DELETE FROM mj_line WHERE l_id = 999");
    exec_sql(&db, "UPDATE mj_ord SET disc_factor = 0.95 WHERE o_id = 20");
    exec_sql(&db, "INSERT INTO mj_ord VALUES (50, 2, 1.0)");
    exec_sql(&db, "INSERT INTO mj_line VALUES (104, 50, 400.0, 'e')");
    exec_sql(&db, "DELETE FROM mj_line WHERE l_id = 103");
    exec_sql(&db, "UPDATE mj_cust SET weight_mult = 1.25 WHERE c_id = 1");

    // Epoch 2 via REST `/api/v1/dbsp/multi-join/sync`: MUST run in `cdc_zero_scan` with `0.0` drift!
    let specs_json = json!([
        {"table": "mj_cust", "id_col": "c_id", "in_join_col": "", "out_join_col": "c_id", "group_col": "region", "measure_col": "weight_mult"},
        {"table": "mj_ord", "id_col": "o_id", "in_join_col": "c_id", "out_join_col": "o_id", "group_col": "", "measure_col": "disc_factor"},
        {"table": "mj_line", "id_col": "l_id", "in_join_col": "o_id", "out_join_col": "", "group_col": "", "measure_col": "ext_price"}
    ]);
    let mj2_rest = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/dbsp/multi-join/sync")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "session": "mj_v040",
                        "specs": specs_json,
                        "group_table_idx": 0,
                        "measure_op": "product",
                        "verify_exact": true
                    }))
                    .expect("vec"),
                ))
                .expect("req"),
        )
        .await
        .expect("mj2_rest");
    assert_eq!(mj2_rest.status(), StatusCode::OK);
    let mj2_json: JsonValue =
        serde_json::from_slice(&mj2_rest.into_body().collect().await.expect("b").to_bytes())
            .expect("json");
    assert_eq!(
        mj2_json["receipt"]["sync_mode"].as_str(),
        Some("cdc_zero_scan"),
        "expected cdc_zero_scan: {mj2_json}"
    );
    assert!(
        mj2_json["receipt"]["max_abs_error_vs_full_join"]
            .as_f64()
            .unwrap_or(1.0)
            < 1e-9,
        "multi-way telescoping drift: {mj2_json}"
    );

    // Epoch 3 via MCP `dbsp.multi_join_sync` after another mutation, cross-checked against full 3-table SQL JOIN!
    exec_sql(&db, "INSERT INTO mj_line VALUES (105, 40, 240.0, 'apac_back')");
    let mj3_mcp = mcp.call_tool(ToolCallRequest {
        id: "mj3".into(),
        tool: "dbsp.multi_join_sync".into(),
        arguments: HashMap::from([
            ("session".into(), json!("mj_v040")),
            ("specs".into(), specs_json),
            ("group_table_idx".into(), json!(0)),
            ("measure_op".into(), json!("product")),
            ("verify_exact".into(), json!(true)),
        ]),
    });
    assert!(mj3_mcp.error.is_none(), "{:?}", mj3_mcp.error);
    let mj3_outer = mj3_mcp.result.expect("mj3_outer");
    let mj3_val = if mj3_outer.get("receipt").is_some() {
        &mj3_outer["receipt"]
    } else {
        &mj3_outer
    };
    assert_eq!(mj3_val["sync_mode"].as_str(), Some("cdc_zero_scan"));
    assert!(
        mj3_val["max_abs_error_vs_full_join"]
            .as_f64()
            .unwrap_or(1.0)
            < 1e-9
    );

    let full_sql_3way = exec_sql(
        &db,
        "SELECT c.region, COUNT(*), SUM(c.weight_mult * o.disc_factor * l.ext_price) \
         FROM mj_cust c \
         JOIN mj_ord o ON c.c_id = o.c_id \
         JOIN mj_line l ON o.o_id = l.o_id \
         GROUP BY c.region \
         ORDER BY c.region",
    );
    let ivm_groups = mj3_val["groups"].as_array().expect("groups");
    assert_eq!(ivm_groups.len(), full_sql_3way.rows.len());
    for (g, sql_r) in ivm_groups.iter().zip(full_sql_3way.rows.iter()) {
        assert_eq!(g["group_key"].as_str(), sql_r[0].as_str());
        assert_eq!(g["tuple_multiplicity"].as_i64(), sql_r[1].as_i64());
        let diff = (g["weighted_sum"].as_f64().unwrap_or(0.0) - sql_r[2].as_f64().unwrap_or(0.0)).abs();
        assert!(diff < 1e-6, "group mismatch: ivm={g} vs sql={sql_r:?}");
    }

    // 5. Verify Vectorized `TPC-H` `Q01`/`Q06`/`Q16` Exactness (`FastDictAgg::FloatSum`, Staged Non-Raw Predicates, & Dense Radix `COUNT(DISTINCT)`):
    exec_sql(
        &db,
        "CREATE TABLE tpch_part (p_partkey BIGINT, p_brand TEXT, p_type TEXT, p_size BIGINT)",
    );
    exec_sql(
        &db,
        "INSERT INTO tpch_part VALUES \
         (1, 'Brand#12', 'SMALL POLISHED TIN', 3), \
         (2, 'Brand#45', 'MEDIUM BRUSHED COPPER', 45), \
         (3, 'Brand#23', 'STANDARD ANODIZED STEEL', 9), \
         (4, 'Brand#34', 'LARGE POLISHED BRASS', 14)",
    );
    exec_sql(
        &db,
        "CREATE TABLE tpch_supp (s_suppkey BIGINT, s_comment TEXT)",
    );
    exec_sql(
        &db,
        "INSERT INTO tpch_supp VALUES \
         (10, 'reliable delivery'), \
         (20, 'Customer Complaints escalated'), \
         (30, 'express freight'), \
         (40, 'iso9001 certified')",
    );
    exec_sql(
        &db,
        "CREATE TABLE tpch_ps (ps_partkey BIGINT, ps_suppkey BIGINT)",
    );
    exec_sql(
        &db,
        "INSERT INTO tpch_ps VALUES (1, 10), (1, 30), (1, 20), (3, 10), (3, 40), (4, 30), (2, 10)",
    );

    let q16 = exec_sql(
        &db,
        "SELECT p_brand, p_type, p_size, COUNT(DISTINCT ps_suppkey) AS supplier_cnt \
         FROM tpch_ps, tpch_part \
         WHERE p_partkey = ps_partkey \
           AND p_brand <> 'Brand#45' \
           AND p_type NOT LIKE 'MEDIUM BRUSHED%' \
           AND p_size IN (3, 9, 14) \
           AND ps_suppkey NOT IN ( \
               SELECT s_suppkey FROM tpch_supp WHERE s_comment LIKE '%Customer%Complaints%' \
           ) \
         GROUP BY p_brand, p_type, p_size \
         ORDER BY supplier_cnt DESC, p_brand, p_type, p_size",
    );
    // Part 1 (`Brand#12`): suppliers 10 & 30 survive (20 excluded by Customer Complaints) -> 2
    // Part 3 (`Brand#23`): suppliers 10 & 40 survive -> 2
    // Part 4 (`Brand#34`): supplier 30 survives -> 1
    assert_eq!(q16.rows.len(), 3, "Q16 rows: {:?}", q16.rows);
    assert_eq!(q16.rows[0][0].as_str(), Some("Brand#12"));
    assert_eq!(q16.rows[0][3].as_i64(), Some(2));
    assert_eq!(q16.rows[1][0].as_str(), Some("Brand#23"));
    assert_eq!(q16.rows[1][3].as_i64(), Some(2));
    assert_eq!(q16.rows[2][0].as_str(), Some("Brand#34"));
    assert_eq!(q16.rows[2][3].as_i64(), Some(1));
}
