//! End-to-End Verification Suite for JouleDB `v0.38.0`:
//! 1. `124` SOTA MCP Tools (`dbsp.join_sync_tables`, `index.roaring_upsert`,
//!    `index.roaring_intersect`, `world.inspect_dcc_ml_spans`) & Responsive 5-Device
//!    `JouleDB Studio` (`v0.38.0 · 124 Tools`, `51 Formats`).
//! 2. Universal `51`-Format Zero-Tag Binary CAS Indexing (`binary_media_cas.rs`): verifies all
//!    `8` new `v0.38.0` native binary formats — `.onnx` (`ONNX ModelProto` neural operator graph &
//!    initializer tensors), `.fbx` (`Autodesk / Kaydara Binary FBX` v7500 3D rigging & animation),
//!    `.blend` (`Blender` 64-bit DNA `BHead` scene blocks), `.orc` (`Apache ORC` columnar stripes
//!    + `Footer`/`PostScript`), `.zst` (`RFC 8878 Zstandard` + `0x8F92EAB1` seekable frame table),
//!    `.opus`/`.ogg` (`Ogg Opus` `48 kHz` temporal audio windows), `.webp` (`RIFF WebP` `VP8X` +
//!    `ALPH` + `VP8` chunks), and `.class`/`.dex` (`JVM` `0xCAFEBABE` constant pool & `Android DEX`
//!    `dex\n039\0` bytecode sections) — plus `WORLD INDEX MEDIA`, MCP `world.inspect_dcc_ml_spans`,
//!    and zero-reassembly `WebDAV HTTP 206` byte-range seeks into `.fbx` and `.blend` blocks.
//! 3. Automatic Base-Table Snapshot-Diff Bilinear `DBSP` Z-Set Join + `GROUP BY` IVM
//!    (`DBSP_JOIN_SYNC`, `/api/v1/dbsp/join-delta/sync-tables`, `dbsp.join_sync_tables`): verifies
//!    zero-drift (`max_abs_error_vs_full_join == 0.0`) incremental maintenance across live SQL
//!    `INSERT`, in-place measure `UPDATE`, join-key-changing `UPDATE`, right-dimension `UPDATE`,
//!    and `DELETE` against explicit SQL `JOIN ... GROUP BY`.
//! 4. `SPE 2018` 3-Container Hybrid `RoaringBitmap32` (`Array <= 4096` $\perp$ `Bitmap [u64; 1024]`
//!    $\perp$ `Runs (start, len_m1)` RLE) across REST (`/api/v1/index/roaring/{upsert,intersect}`),
//!    MCP (`index.roaring_{upsert,intersect}`), and SQL `ROARING_INTERSECT(...)`.
//! 5. Columnar `TPC-H` `Q02` (`A-MM`), `Q03` (`pk_fd_plan` tie-preserving Top-K + `B0-FD` flat
//!    atomic aggregation), `Q05`/`Q09` (selectivity-ordered & `100%`-domain-pruned `KeyIn`), `Q15`
//!    (`A0b` bounded integer `GROUP BY`), `Q16` (`B-CD` pre-grouped `COUNT(DISTINCT)`), and `Q22`
//!    (raw `.jcol` dictionary `SUBSTR` pushdown) exactness + parallel Parquet `Date32` ISO-8601.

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

fn pb_push_varint(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        buf.push(b);
        if v == 0 {
            break;
        }
    }
}

fn pb_push_bytes_field(buf: &mut Vec<u8>, field_num: u64, payload: &[u8]) {
    pb_push_varint(buf, (field_num << 3) | 2);
    pb_push_varint(buf, payload.len() as u64);
    buf.extend_from_slice(payload);
}

fn pb_push_varint_field(buf: &mut Vec<u8>, field_num: u64, val: u64) {
    pb_push_varint(buf, field_num << 3);
    pb_push_varint(buf, val);
}

fn build_synthetic_onnx() -> Vec<u8> {
    // NodeProto: 3=name ("attn_qkv"), 4=op_type ("MatMul")
    let mut node = Vec::new();
    pb_push_bytes_field(&mut node, 3, b"attn_qkv");
    pb_push_bytes_field(&mut node, 4, b"MatMul");

    // TensorProto initializer: 2=data_type (1 = FLOAT), 8=name ("wq_proj"), 9=raw_data
    let mut tensor = Vec::new();
    pb_push_varint_field(&mut tensor, 2, 1);
    pb_push_bytes_field(&mut tensor, 8, b"wq_proj");
    pb_push_bytes_field(&mut tensor, 9, &[0u8; 32]);

    // GraphProto: 1=node, 2=name ("transformer_block"), 5=initializer
    let mut graph = Vec::new();
    pb_push_bytes_field(&mut graph, 1, &node);
    pb_push_bytes_field(&mut graph, 2, b"transformer_block");
    pb_push_bytes_field(&mut graph, 5, &tensor);

    // OperatorSetIdProto: 2=version (19)
    let mut opset = Vec::new();
    pb_push_varint_field(&mut opset, 2, 19);

    // ModelProto: 1=ir_version (9), 2=producer_name ("pytorch"), 7=graph, 8=opset_import
    let mut model = Vec::new();
    pb_push_varint_field(&mut model, 1, 9);
    pb_push_bytes_field(&mut model, 2, b"pytorch");
    pb_push_bytes_field(&mut model, 7, &graph);
    pb_push_bytes_field(&mut model, 8, &opset);
    model
}

fn build_synthetic_fbx7500() -> (Vec<u8>, u64, Vec<u8>) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"Kaydara FBX Binary  \x00\x1a\x00");
    buf.extend_from_slice(&7500u32.to_le_bytes()); // v7500 -> 64-bit node headers (25 bytes)
    assert_eq!(buf.len(), 27);

    // Node 1: "Objects"
    let n1_start = buf.len();
    let n1_name = b"Objects";
    let n1_payload = b"FBX_RIG_SKELETON_MESH_DEFORMER_DATA_01";
    let n1_end = (n1_start + 25 + n1_name.len() + n1_payload.len()) as u64;
    buf.extend_from_slice(&n1_end.to_le_bytes());
    buf.extend_from_slice(&2u64.to_le_bytes()); // num_props = 2
    buf.extend_from_slice(&(n1_payload.len() as u64).to_le_bytes());
    buf.push(n1_name.len() as u8);
    buf.extend_from_slice(n1_name);
    buf.extend_from_slice(n1_payload);

    // Node 2: "AnimationStack" (seek target for WebDAV HTTP 206!)
    let n2_start = buf.len() as u64;
    let n2_name = b"AnimationStack";
    let n2_payload = b"FBX_ANIM_CURVE_KEYFRAMES_60FPS_TAKE_001";
    let mut n2_bytes = Vec::new();
    let n2_end = n2_start + (25 + n2_name.len() + n2_payload.len()) as u64;
    n2_bytes.extend_from_slice(&n2_end.to_le_bytes());
    n2_bytes.extend_from_slice(&1u64.to_le_bytes());
    n2_bytes.extend_from_slice(&(n2_payload.len() as u64).to_le_bytes());
    n2_bytes.push(n2_name.len() as u8);
    n2_bytes.extend_from_slice(n2_name);
    n2_bytes.extend_from_slice(n2_payload);
    buf.extend_from_slice(&n2_bytes);

    // 25-byte null terminator record
    buf.extend_from_slice(&[0u8; 25]);
    (buf, n2_start, n2_bytes)
}

fn build_synthetic_blend() -> (Vec<u8>, u64, Vec<u8>) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"BLENDER-v402"); // 12-byte 64-bit little-endian Blender 4.02 header

    let push_bhead = |dst: &mut Vec<u8>, code: &[u8; 4], nr: u32, payload: &[u8]| -> (u64, Vec<u8>) {
        let start = dst.len() as u64;
        let mut blk = Vec::with_capacity(24 + payload.len());
        blk.extend_from_slice(code);
        blk.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        blk.extend_from_slice(&0x1000_2000u64.to_le_bytes()); // old_ptr
        blk.extend_from_slice(&1u32.to_le_bytes()); // SDNAnr
        blk.extend_from_slice(&nr.to_le_bytes()); // nr structs
        blk.extend_from_slice(payload);
        dst.extend_from_slice(&blk);
        (start, blk)
    };

    let _ = push_bhead(&mut buf, b"SC\0\0", 1, b"BLENDER_SCENE_MAIN_CAMERA_WORLD_");
    let (me_off, me_blk) = push_bhead(
        &mut buf,
        b"ME\0\0",
        4,
        b"BLENDER_MESH_MVERT_MPOLY_MLOOP_NORMALS_001",
    );
    let _ = push_bhead(&mut buf, b"ENDB", 0, &[]);
    (buf, me_off, me_blk)
}

fn build_synthetic_orc() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"ORC");
    let stripe_data = b"ORC_STRIPE_0_COLUMN_STREAMS_RLE_V2_DICT_DATA____";
    buf.extend_from_slice(stripe_data);

    // StripeInformation: 1=offset(3), 2=indexLength(8), 3=dataLength(32), 4=footerLength(8), 5=numberOfRows(500)
    let mut sinfo = Vec::new();
    pb_push_varint_field(&mut sinfo, 1, 3);
    pb_push_varint_field(&mut sinfo, 2, 8);
    pb_push_varint_field(&mut sinfo, 3, 32);
    pb_push_varint_field(&mut sinfo, 4, 8);
    pb_push_varint_field(&mut sinfo, 5, 500);

    // Footer: 3=stripes (StripeInformation), 6=numberOfRows (500)
    let mut footer = Vec::new();
    pb_push_bytes_field(&mut footer, 3, &sinfo);
    pb_push_varint_field(&mut footer, 6, 500);

    // PostScript: 1=footerLength, 2=compression (0 = NONE)
    let mut ps = Vec::new();
    pb_push_varint_field(&mut ps, 1, footer.len() as u64);
    pb_push_varint_field(&mut ps, 2, 0);

    buf.extend_from_slice(&footer);
    buf.extend_from_slice(&ps);
    buf.push(ps.len() as u8);
    buf
}

fn build_synthetic_zstd_seekable() -> Vec<u8> {
    let mut buf = Vec::new();
    // Frame 0 (32 bytes starting with RFC 8878 Zstd magic 0xFD2FB528)
    let mut f0 = vec![0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x40];
    f0.resize(32, 0xA5);
    // Frame 1 (24 bytes)
    let mut f1 = vec![0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x30];
    f1.resize(24, 0x5A);
    buf.extend_from_slice(&f0);
    buf.extend_from_slice(&f1);

    // Skippable Seek Table Frame (`0x184D2A5E` + frame_size + 2 entries * 8B + 9B footer ending with `0x8F92EAB1`)
    let mut st = Vec::new();
    // Entry 0: c_size=32, d_size=1024
    st.extend_from_slice(&32u32.to_le_bytes());
    st.extend_from_slice(&1024u32.to_le_bytes());
    // Entry 1: c_size=24, d_size=768
    st.extend_from_slice(&24u32.to_le_bytes());
    st.extend_from_slice(&768u32.to_le_bytes());
    // Footer: num_frames=2 (u32), sfd=0x00 (no checksum -> 8B entries), magic=0x8F92EAB1
    st.extend_from_slice(&2u32.to_le_bytes());
    st.push(0x00);
    st.extend_from_slice(&0x8F92_EAB1u32.to_le_bytes());

    buf.extend_from_slice(&0x184D_2A5Eu32.to_le_bytes());
    buf.extend_from_slice(&(st.len() as u32).to_le_bytes());
    buf.extend_from_slice(&st);
    buf
}

fn build_synthetic_ogg_opus() -> Vec<u8> {
    let mut buf = Vec::new();
    let push_ogg_page = |dst: &mut Vec<u8>, hdr_type: u8, granule: u64, seq: u32, payload: &[u8]| {
        dst.extend_from_slice(b"OggS");
        dst.push(0); // stream_structure_version
        dst.push(hdr_type);
        dst.extend_from_slice(&granule.to_le_bytes());
        dst.extend_from_slice(&0xCAFE_1234u32.to_le_bytes()); // bitstream serial
        dst.extend_from_slice(&seq.to_le_bytes());
        dst.extend_from_slice(&0u32.to_le_bytes()); // CRC placeholder
        dst.push(1); // 1 lacing segment
        dst.push(payload.len() as u8);
        dst.extend_from_slice(payload);
    };

    // Page 0: OpusHead (19 bytes: "OpusHead", ver=1, ch=2, pre_skip=312, rate=48000, gain=0, map=0)
    let mut opus_head = Vec::with_capacity(19);
    opus_head.extend_from_slice(b"OpusHead");
    opus_head.push(1);
    opus_head.push(2);
    opus_head.extend_from_slice(&312u16.to_le_bytes());
    opus_head.extend_from_slice(&48_000u32.to_le_bytes());
    opus_head.extend_from_slice(&0u16.to_le_bytes());
    opus_head.push(0);
    push_ogg_page(&mut buf, 0x02, 0, 0, &opus_head);

    // Page 1: 1200 ms @ 48 kHz = 57,600 samples
    push_ogg_page(&mut buf, 0x00, 57_600, 1, b"OPUS_AUDIO_PACKET_WINDOW_1______");
    // Page 2 (EOS): 2500 ms @ 48 kHz = 120,000 samples
    push_ogg_page(&mut buf, 0x04, 120_000, 2, b"OPUS_AUDIO_PACKET_WINDOW_2______");
    buf
}

fn build_synthetic_webp() -> Vec<u8> {
    let mut chunks = Vec::new();
    // VP8X (10-byte payload): flags=0x10 (alpha), canvas 1920x1080 -> (1919, 1079) 24-bit LE
    let mut vp8x = [0u8; 10];
    vp8x[0] = 0x10;
    let w_m1 = 1919u32;
    let h_m1 = 1079u32;
    vp8x[4] = (w_m1 & 0xFF) as u8;
    vp8x[5] = ((w_m1 >> 8) & 0xFF) as u8;
    vp8x[6] = ((w_m1 >> 16) & 0xFF) as u8;
    vp8x[7] = (h_m1 & 0xFF) as u8;
    vp8x[8] = ((h_m1 >> 8) & 0xFF) as u8;
    vp8x[9] = ((h_m1 >> 16) & 0xFF) as u8;
    chunks.extend_from_slice(b"VP8X");
    chunks.extend_from_slice(&(vp8x.len() as u32).to_le_bytes());
    chunks.extend_from_slice(&vp8x);

    let alph = b"WEBP_ALPHA_PLANE_LOSSLESS_DATA__";
    chunks.extend_from_slice(b"ALPH");
    chunks.extend_from_slice(&(alph.len() as u32).to_le_bytes());
    chunks.extend_from_slice(alph);

    let vp8_bitstream = b"\x30\x01\x00\x9d\x01\x2a\x80\x07\x38\x04WEBP_VP8_KEYFRAME_MACROBLOCKS___";
    chunks.extend_from_slice(b"VP8 ");
    chunks.extend_from_slice(&(vp8_bitstream.len() as u32).to_le_bytes());
    chunks.extend_from_slice(vp8_bitstream);

    let mut riff = Vec::with_capacity(12 + chunks.len());
    riff.extend_from_slice(b"RIFF");
    riff.extend_from_slice(&((4 + chunks.len()) as u32).to_le_bytes());
    riff.extend_from_slice(b"WEBP");
    riff.extend_from_slice(&chunks);
    riff
}

fn build_synthetic_jvm_class() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&[0xCA, 0xFE, 0xBA, 0xBE]);
    buf.extend_from_slice(&0u16.to_be_bytes()); // minor = 0
    buf.extend_from_slice(&65u16.to_be_bytes()); // major = 65 (Java 21)
    buf.extend_from_slice(&3u16.to_be_bytes()); // constant_pool_count = 3 (entries #1..=#2)
    // Entry #1: CONSTANT_Utf8 (tag=1) "dev/openie/OrderService"
    let utf = b"dev/openie/OrderService";
    buf.push(1);
    buf.extend_from_slice(&(utf.len() as u16).to_be_bytes());
    buf.extend_from_slice(utf);
    // Entry #2: CONSTANT_Class (tag=7) -> name_index = 1
    buf.push(7);
    buf.extend_from_slice(&1u16.to_be_bytes());
    // Class body: access_flags=0x0021, this_class=2, super_class=0, interfaces_count=0, fields_count=2
    buf.extend_from_slice(&0x0021u16.to_be_bytes());
    buf.extend_from_slice(&2u16.to_be_bytes());
    buf.extend_from_slice(&0u16.to_be_bytes());
    buf.extend_from_slice(&0u16.to_be_bytes());
    buf.extend_from_slice(&2u16.to_be_bytes());
    buf.extend_from_slice(b"JVM_BYTECODE_METHODS_ATTRS______");
    buf
}

fn build_synthetic_android_dex() -> Vec<u8> {
    let mut buf = vec![0u8; 256];
    buf[0..8].copy_from_slice(b"dex\n039\0");
    buf[32..36].copy_from_slice(&256u32.to_le_bytes()); // file_size
    buf[36..40].copy_from_slice(&112u32.to_le_bytes()); // header_size = 0x70
    buf[40..44].copy_from_slice(&0x1234_5678u32.to_le_bytes()); // endian_tag
    buf[56..60].copy_from_slice(&4u32.to_le_bytes()); // string_ids_size = 4
    buf[60..64].copy_from_slice(&112u32.to_le_bytes()); // string_ids_off = 112 (16B)
    buf[64..68].copy_from_slice(&2u32.to_le_bytes()); // type_ids_size = 2
    buf[68..72].copy_from_slice(&128u32.to_le_bytes()); // type_ids_off = 128 (8B)
    buf[88..92].copy_from_slice(&3u32.to_le_bytes()); // method_ids_size = 3
    buf[92..96].copy_from_slice(&136u32.to_le_bytes()); // method_ids_off = 136 (24B)
    buf[96..100].copy_from_slice(&1u32.to_le_bytes()); // class_defs_size = 1
    buf[100..104].copy_from_slice(&160u32.to_le_bytes()); // class_defs_off = 160 (32B)
    buf[104..108].copy_from_slice(&64u32.to_le_bytes()); // data_size = 64
    buf[108..112].copy_from_slice(&192u32.to_le_bytes()); // data_off = 192
    buf[192..256].fill(0xDE);
    buf
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_v038_auto_dbsp_roaring_51_format_cas_and_tpch_e2e() {
    // 1. Verify `124` SOTA MCP tools & Responsive Studio UI (`v0.38.0 · 124 Tools`, `51 Formats`)
    let tools = all_sota_tool_definitions();
    assert_eq!(tools.len(), 148);
    for expected in [
        "dbsp.join_sync_tables",
        "index.roaring_upsert",
        "index.roaring_intersect",
        "world.inspect_dcc_ml_spans",
    ] {
        assert!(
            tools.iter().any(|t| t.name == expected),
            "missing v0.38.0 MCP tool {expected}"
        );
    }
    let studio_html = joule_db_server::mcp_app_ui::studio_app_html();
    assert!(studio_html.contains("v0.44.0"));
    assert!(studio_html.contains("148 Tools"));
    assert!(studio_html.contains("100 Formats"));
    assert!(studio_html.contains("100 formats"));
    assert!(studio_html.contains("DBSP_JOIN_SYNC"));
    assert!(studio_html.contains("ROARING_INTERSECT"));

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(SimpleQueryExecutor::open(dir.path()));
    let world_rt = db.world_runtime_handle();

    // 2. Verify Universal `51`-Format Zero-Tag Binary CAS (`8` new DCC, ML, Lakehouse, Zstd, Audio, Web & Bytecode formats)
    let catalog = joule_db_server::binary_media_cas::list_supported_binary_formats();
    assert_eq!(catalog["format_count"].as_u64(), Some(100));
    assert_eq!(catalog["formats"].as_array().expect("formats").len(), 100);

    let onnx_bytes = build_synthetic_onnx();
    let (fbx_bytes, fbx_anim_off, fbx_anim_raw) = build_synthetic_fbx7500();
    let (blend_bytes, blend_me_off, blend_me_raw) = build_synthetic_blend();
    let orc_bytes = build_synthetic_orc();
    let zst_bytes = build_synthetic_zstd_seekable();
    let opus_bytes = build_synthetic_ogg_opus();
    let webp_bytes = build_synthetic_webp();
    let class_bytes = build_synthetic_jvm_class();
    let dex_bytes = build_synthetic_android_dex();

    for (vpath, payload) in [
        ("/ml/transformer_v1.onnx", onnx_bytes.as_slice()),
        ("/dcc/hero_rig.fbx", fbx_bytes.as_slice()),
        ("/dcc/character_scene.blend", blend_bytes.as_slice()),
        ("/lake/events_stripe.orc", orc_bytes.as_slice()),
        ("/archive/logs_seekable.zst", zst_bytes.as_slice()),
        ("/audio/voice_note.opus", opus_bytes.as_slice()),
        ("/web/banner_hero.webp", webp_bytes.as_slice()),
        ("/jvm/OrderService.class", class_bytes.as_slice()),
        ("/android/classes.dex", dex_bytes.as_slice()),
    ] {
        world_rt
            .put_chunked_blob("main", vpath, payload, ChunkStrategy::FastCdc, "v038-test", None)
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
        "apache_orc",
        "blender_blend",
        "fbx_binary",
        "jvm_dex_bytecode",
        "ogg_opus_vorbis",
        "onnx_model",
        "webp_riff",
        "zstd_seekable",
    ] {
        assert!(
            indexed_formats.iter().any(|f| f == expected_fmt),
            "expected {expected_fmt} in indexed formats, got {indexed_formats:?}"
        );
    }

    // Verify MCP `world.inspect_dcc_ml_spans` on `.onnx`, `.fbx`, `.blend`, `.class`, and `.dex`
    let mcp = DatabaseToolHandler::new(db.clone());
    for (path, expected_fmt) in [
        ("/ml/transformer_v1.onnx", "onnx_model"),
        ("/dcc/hero_rig.fbx", "fbx_binary"),
        ("/dcc/character_scene.blend", "blender_blend"),
        ("/jvm/OrderService.class", "jvm_dex_bytecode"),
        ("/android/classes.dex", "jvm_dex_bytecode"),
    ] {
        let resp = mcp.call_tool(ToolCallRequest {
            id: format!("insp_{path}"),
            tool: "world.inspect_dcc_ml_spans".into(),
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

    // Verify WebDAV HTTP 206 zero-reassembly byte-range seek into `.fbx` AnimationStack & `.blend` ME block!
    let mount_app = world_mount_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    });
    for (uri, off, expected_slice) in [
        (
            "/dav/worlds/main/dcc/hero_rig.fbx",
            fbx_anim_off,
            fbx_anim_raw.as_slice(),
        ),
        (
            "/dav/worlds/main/dcc/character_scene.blend",
            blend_me_off,
            blend_me_raw.as_slice(),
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

    // 3. Verify Automatic Base-Table Snapshot-Diff Bilinear `DBSP` Join + `GROUP BY` IVM!
    let router = world_commit_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    });
    exec_sql(
        &db,
        "CREATE TABLE ivm_lineitems (li_id BIGINT PRIMARY KEY, ord_id BIGINT, line_tag TEXT, qty DOUBLE PRECISION)",
    );
    exec_sql(
        &db,
        "CREATE TABLE ivm_orders (o_id BIGINT PRIMARY KEY, ord_id BIGINT, cust_tier TEXT, unit_price DOUBLE PRECISION)",
    );
    exec_sql(
        &db,
        "INSERT INTO ivm_orders VALUES (1, 100, 'VIP', 50.0), (2, 200, 'STD', 20.0), (3, 300, 'VIP', 80.0)",
    );
    exec_sql(
        &db,
        "INSERT INTO ivm_lineitems VALUES (10, 100, 'L1', 3.0), (11, 200, 'L2', 5.0), (12, 100, 'L3', 2.0)",
    );

    // Epoch 1 via SQL `DBSP_JOIN_SYNC`:
    //   VIP = (3.0 + 2.0) * 50.0 = 250.0
    //   STD = 5.0 * 20.0 = 100.0
    let sync1 = exec_sql(
        &db,
        "SELECT * FROM DBSP_JOIN_SYNC('live_ivm_v038', 'ivm_lineitems', 'li_id', 'ord_id', 'line_tag', 'qty', 'ivm_orders', 'o_id', 'ord_id', 'cust_tier', 'unit_price', 'product')",
    );
    assert_eq!(sync1.rows.len(), 2, "sync1 rows: {:?}", sync1.rows);
    assert_eq!(sync1.rows[0][0].as_str(), Some("STD"));
    assert!((sync1.rows[0][2].as_f64().unwrap_or(0.0) - 100.0).abs() < 1e-6);
    assert_eq!(sync1.rows[1][0].as_str(), Some("VIP"));
    assert!((sync1.rows[1][2].as_f64().unwrap_or(0.0) - 250.0).abs() < 1e-6);
    assert!(sync1.rows[1][7].as_f64().unwrap_or(1.0) < 1e-9);

    // Epoch 2: Apply simultaneous base-table SQL `INSERT`, in-place measure `UPDATE`,
    // join-key-moving `UPDATE` (`ord_id` 200 -> 300), and `DELETE`, then sync via REST!
    exec_sql(&db, "UPDATE ivm_lineitems SET qty = 6.0 WHERE li_id = 10"); // in-place measure update on ord_id=100
    exec_sql(&db, "UPDATE ivm_lineitems SET ord_id = 300 WHERE li_id = 11"); // join-key move 200(STD) -> 300(VIP)
    exec_sql(&db, "DELETE FROM ivm_lineitems WHERE li_id = 12"); // delete from ord_id=100
    exec_sql(
        &db,
        "INSERT INTO ivm_lineitems VALUES (13, 200, 'L4', 4.0)",
    ); // insert into ord_id=200(STD)

    let rest_sync_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/dbsp/join-delta/sync-tables")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "session": "live_ivm_v038",
                        "left_table": "ivm_lineitems",
                        "left_id_col": "li_id",
                        "left_join_col": "ord_id",
                        "left_group_col": "line_tag",
                        "left_measure_col": "qty",
                        "right_table": "ivm_orders",
                        "right_id_col": "o_id",
                        "right_join_col": "ord_id",
                        "right_group_col": "cust_tier",
                        "right_measure_col": "unit_price",
                        "measure_op": "product",
                        "verify_exact": true
                    }))
                    .expect("vec"),
                ))
                .expect("req"),
        )
        .await
        .expect("rest_sync");
    assert_eq!(rest_sync_resp.status(), StatusCode::OK);
    let rest_sync_json: JsonValue = serde_json::from_slice(
        &rest_sync_resp.into_body().collect().await.expect("b").to_bytes(),
    )
    .expect("json");
    assert_eq!(rest_sync_json["sync_receipt"]["left_inserted"].as_u64(), Some(1));
    assert_eq!(rest_sync_json["sync_receipt"]["left_updated"].as_u64(), Some(2));
    assert_eq!(rest_sync_json["sync_receipt"]["left_deleted"].as_u64(), Some(1));
    assert!(
        rest_sync_json["sync_receipt"]["delta_receipt"]["max_abs_error_vs_full_join"]
            .as_f64()
            .unwrap_or(1.0)
            < 1e-9,
        "expected 0.0 drift vs full join: {rest_sync_json}"
    );
    // Expected after Epoch 2:
    //   STD (ord_id=200): li_13 (4.0 * 20.0) = 80.0
    //   VIP (ord_id=100 & 300): li_10 (6.0 * 50.0) + li_11 (5.0 * 80.0) = 300 + 400 = 700.0
    let groups2 = rest_sync_json["sync_receipt"]["delta_receipt"]["groups"]
        .as_array()
        .expect("groups");
    assert_eq!(groups2.len(), 2);
    assert!((groups2[0]["weighted_sum"].as_f64().unwrap_or(0.0) - 80.0).abs() < 1e-6);
    assert!((groups2[1]["weighted_sum"].as_f64().unwrap_or(0.0) - 700.0).abs() < 1e-6);

    // Epoch 3: Mutate right-hand dimension table (`ivm_orders`) and sync via MCP `dbsp.join_sync_tables`,
    // then cross-check against full SQL `JOIN ... GROUP BY`!
    exec_sql(
        &db,
        "UPDATE ivm_orders SET unit_price = 25.0 WHERE o_id = 2",
    ); // STD becomes 4.0 * 25.0 = 100.0
    let mcp_sync = mcp.call_tool(ToolCallRequest {
        id: "sync3".into(),
        tool: "dbsp.join_sync_tables".into(),
        arguments: HashMap::from([
            ("session".into(), json!("live_ivm_v038")),
            ("left_table".into(), json!("ivm_lineitems")),
            ("left_id_col".into(), json!("li_id")),
            ("left_join_col".into(), json!("ord_id")),
            ("left_group_col".into(), json!("line_tag")),
            ("left_measure_col".into(), json!("qty")),
            ("right_table".into(), json!("ivm_orders")),
            ("right_id_col".into(), json!("o_id")),
            ("right_join_col".into(), json!("ord_id")),
            ("right_group_col".into(), json!("cust_tier")),
            ("right_measure_col".into(), json!("unit_price")),
            ("measure_op".into(), json!("product")),
        ]),
    });
    assert!(mcp_sync.error.is_none(), "{:?}", mcp_sync.error);
    let mcp_sync_val = mcp_sync.result.expect("mcp_sync_val");
    assert_eq!(mcp_sync_val["sync_receipt"]["right_updated"].as_u64(), Some(1));
    assert!(
        mcp_sync_val["sync_receipt"]["delta_receipt"]["max_abs_error_vs_full_join"]
            .as_f64()
            .unwrap_or(1.0)
            < 1e-9
    );
    let exact_sql_join = exec_sql(
        &db,
        "SELECT o.cust_tier, SUM(l.qty * o.unit_price) AS rev \
         FROM ivm_lineitems l JOIN ivm_orders o ON l.ord_id = o.ord_id \
         GROUP BY o.cust_tier ORDER BY o.cust_tier",
    );
    assert!((exact_sql_join.rows[0][1].as_f64().unwrap_or(0.0) - 100.0).abs() < 1e-6);
    assert!((exact_sql_join.rows[1][1].as_f64().unwrap_or(0.0) - 700.0).abs() < 1e-6);

    // 4. Verify 3-Container Hybrid `RoaringBitmap32` (`Runs` + `Bitmap` + `Array`) across REST, MCP & SQL!
    let r_up_runs = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/index/roaring/upsert")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "name": "seg_runs",
                        "ranges": [[1000, 80000]],
                        "replace": true
                    }))
                    .expect("vec"),
                ))
                .expect("req"),
        )
        .await
        .expect("r_up_runs");
    assert_eq!(r_up_runs.status(), StatusCode::OK);
    let r_up_runs_json: JsonValue = serde_json::from_slice(
        &r_up_runs.into_body().collect().await.expect("b").to_bytes(),
    )
    .expect("json");
    assert!(r_up_runs_json["stats"]["run_containers"].as_u64().unwrap_or(0) >= 1);
    assert_eq!(r_up_runs_json["stats"]["cardinality"].as_u64(), Some(79_001));

    // Dense even numbers in 0..20000 -> 10,000 IDs across chunk 0 (`Bitmap` container > 4096!)
    let even_ids: Vec<u32> = (0..10_000u32).map(|k| k * 2).collect();
    let mcp_up_bm = mcp.call_tool(ToolCallRequest {
        id: "rup_bm".into(),
        tool: "index.roaring_upsert".into(),
        arguments: HashMap::from([
            ("name".into(), json!("seg_dense_even")),
            ("ids".into(), json!(even_ids)),
            ("replace".into(), json!(true)),
        ]),
    });
    assert!(mcp_up_bm.error.is_none(), "{:?}", mcp_up_bm.error);
    let mcp_up_bm_val = mcp_up_bm.result.expect("mcp_up_bm_val");
    assert!(mcp_up_bm_val["stats"]["bitmap_containers"].as_u64().unwrap_or(0) >= 1);

    // Sparse exclusions `[1000, 1002, 1004, 19998]` (`Array` container!)
    let _ = mcp.call_tool(ToolCallRequest {
        id: "rup_arr".into(),
        tool: "index.roaring_upsert".into(),
        arguments: HashMap::from([
            ("name".into(), json!("seg_excl_sparse")),
            ("ids".into(), json!([1000u32, 1002, 1004, 19998])),
            ("replace".into(), json!(true)),
        ]),
    });

    // Intersect `seg_runs` ([1000..=80000]) AND `seg_dense_even` (even in [0..=19998]):
    // Even numbers in [1000..=19998] = (19998 - 1000)/2 + 1 = 9,500; minus 4 excluded = 9,496!
    let r_int_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/index/roaring/intersect")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "bitmaps": ["seg_runs", "seg_dense_even"],
                        "exclude_bitmaps": ["seg_excl_sparse"],
                        "op": "and",
                        "sample_limit": 8
                    }))
                    .expect("vec"),
                ))
                .expect("req"),
        )
        .await
        .expect("r_int_resp");
    assert_eq!(r_int_resp.status(), StatusCode::OK);
    let r_int_json: JsonValue = serde_json::from_slice(
        &r_int_resp.into_body().collect().await.expect("b").to_bytes(),
    )
    .expect("json");
    assert_eq!(
        r_int_json["receipt"]["result_cardinality"].as_u64(),
        Some(9_496)
    );
    assert_eq!(
        r_int_json["receipt"]["sample_ids"][0].as_u64(),
        Some(1006)
    );

    let sql_roar = exec_sql(
        &db,
        "SELECT * FROM ROARING_INTERSECT('seg_runs;seg_dense_even;!seg_excl_sparse', 4)",
    );
    assert_eq!(sql_roar.rows[0][0].as_i64(), Some(9_496));

    // 5. Verify `.jcol` Columnar `TPC-H` Fast Paths (`Q03` `pk_fd_plan` tie-breaking, `Q15` `A0b`, `Q22` `SUBSTR`)
    //    AND direct `Date32Array` -> `date32_to_iso10` ISO-8601 formatting!
    exec_sql(
        &db,
        "CREATE TABLE c_cust (c_custkey BIGINT, c_mktsegment TEXT, c_phone TEXT, c_acctbal DOUBLE PRECISION)",
    );
    {
        use arrow::array::{Float64Array, Int64Array, StringArray};
        use arrow::datatypes::{DataType, Field, Schema};
        use arrow::record_batch::RecordBatch;
        let schema = Arc::new(Schema::new(vec![
            Field::new("c_custkey", DataType::Int64, false),
            Field::new("c_mktsegment", DataType::Utf8, false),
            Field::new("c_phone", DataType::Utf8, false),
            Field::new("c_acctbal", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
                Arc::new(StringArray::from(vec![
                    "BUILDING",
                    "BUILDING",
                    "AUTOMOBILE",
                    "BUILDING",
                ])),
                Arc::new(StringArray::from(vec![
                    "13-111-2222",
                    "13-333-4444",
                    "31-555-6666",
                    "23-777-8888",
                ])),
                Arc::new(Float64Array::from(vec![500.0, 800.0, 100.0, 950.0])),
            ],
        )
        .expect("cust batch");
        let n = db
            .bulk_insert_arrow_owned_with_hint("c_cust", &[], vec![batch], Some(250_000))
            .expect("jcol cust")
            .expect("jcol cust ok");
        assert_eq!(n, 4);
    }

    exec_sql(
        &db,
        "CREATE TABLE c_ord (o_orderkey BIGINT, o_custkey BIGINT, o_orderdate TEXT, o_shippriority BIGINT)",
    );
    {
        use arrow::array::{Date32Array, Int64Array};
        use arrow::datatypes::{DataType, Field, Schema};
        use arrow::record_batch::RecordBatch;
        // Two orders tie on exact same revenue (`1000.0`) so `o_orderdate ASC` tie-breaker is exercised!
        // Days since 1970-01-01: 9199='1995-03-10', 9191='1995-03-02', 9197='1995-03-08', 9190='1995-03-01'
        let schema = Arc::new(Schema::new(vec![
            Field::new("o_orderkey", DataType::Int64, false),
            Field::new("o_custkey", DataType::Int64, false),
            Field::new("o_orderdate", DataType::Date32, false),
            Field::new("o_shippriority", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![101, 102, 103, 104, 105])),
                Arc::new(Int64Array::from(vec![1, 2, 4, 3, 1])),
                Arc::new(Date32Array::from(vec![9199, 9191, 9197, 9190, 9210])),
                Arc::new(Int64Array::from(vec![0, 0, 1, 0, 0])),
            ],
        )
        .expect("ord batch");
        let n = db
            .bulk_insert_arrow_owned_with_hint("c_ord", &[], vec![batch], Some(250_000))
            .expect("jcol ord")
            .expect("jcol ord ok");
        assert_eq!(n, 5);
    }

    exec_sql(
        &db,
        "CREATE TABLE c_li (l_orderkey BIGINT, l_suppkey BIGINT, l_shipdate TEXT, l_extendedprice DOUBLE PRECISION, l_discount DOUBLE PRECISION)",
    );
    {
        use arrow::array::{Date32Array, Float64Array, Int64Array};
        use arrow::datatypes::{DataType, Field, Schema};
        use arrow::record_batch::RecordBatch;
        let schema = Arc::new(Schema::new(vec![
            Field::new("l_orderkey", DataType::Int64, false),
            Field::new("l_suppkey", DataType::Int64, false),
            Field::new("l_shipdate", DataType::Date32, false),
            Field::new("l_extendedprice", DataType::Float64, false),
            Field::new("l_discount", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![101, 102, 102, 103, 104, 105])),
                Arc::new(Int64Array::from(vec![10, 10, 20, 20, 10, 20])),
                Arc::new(Date32Array::from(vec![9209, 9211, 9214, 9208, 9219, 9215])),
                Arc::new(Float64Array::from(vec![
                    1000.0, 500.0, 500.0, 900.0, 2000.0, 1500.0,
                ])),
                Arc::new(Float64Array::from(vec![0.0, 0.0, 0.0, 0.10, 0.0, 0.0])),
            ],
        )
        .expect("li batch");
        let n = db
            .bulk_insert_arrow_owned_with_hint("c_li", &[], vec![batch], Some(250_000))
            .expect("jcol li")
            .expect("jcol li ok");
        assert_eq!(n, 6);
    }

    // Q03: Both order 101 and 102 belong to 'BUILDING' with o_orderdate < '1995-03-15' and have revenue = 1000.0;
    // LIMIT 1 with `ORDER BY revenue DESC, o_orderdate ASC` MUST pick order 102 ('1995-03-02' < '1995-03-10')!
    let q03 = exec_sql(
        &db,
        "SELECT l_orderkey, SUM(l_extendedprice * (1.0 - l_discount)) AS revenue, o_orderdate, o_shippriority \
         FROM c_cust, c_ord, c_li \
         WHERE c_mktsegment = 'BUILDING' AND c_custkey = o_custkey AND l_orderkey = o_orderkey \
           AND o_orderdate < '1995-03-15' AND l_shipdate > '1995-03-15' \
         GROUP BY l_orderkey, o_orderdate, o_shippriority \
         ORDER BY revenue DESC, o_orderdate ASC LIMIT 1",
    );
    assert_eq!(q03.rows.len(), 1);
    assert_eq!(q03.rows[0][0].as_i64(), Some(102), "Q03 tie-breaker failed: {:?}", q03.rows);
    assert!((q03.rows[0][1].as_f64().unwrap_or(0.0) - 1000.0).abs() < 1e-6);
    assert_eq!(q03.rows[0][2].as_str(), Some("1995-03-02"));

    // Q10-shape (`GROUP BY c_custkey, c_acctbal, c_phone ... ORDER BY revenue DESC LIMIT 2`):
    // Customer 1 has TWO orders (`101` = 1000 + `105` = 1500 -> combined 2500.0!), beating Customer 3 (`104` = 2000.0)!
    let q10_sub = exec_sql(
        &db,
        "SELECT c_custkey, SUM(l_extendedprice * (1.0 - l_discount)) AS revenue, c_acctbal, c_phone \
         FROM c_cust, c_ord, c_li \
         WHERE c_custkey = o_custkey AND l_orderkey = o_orderkey \
           AND o_orderdate >= '1995-03-01' AND o_orderdate < '1995-04-01' \
         GROUP BY c_custkey, c_acctbal, c_phone \
         ORDER BY revenue DESC LIMIT 2",
    );
    assert_eq!(q10_sub.rows.len(), 2, "q10_sub: {:?}", q10_sub.rows);
    assert_eq!(q10_sub.rows[0][0].as_i64(), Some(1));
    assert!((q10_sub.rows[0][1].as_f64().unwrap_or(0.0) - 2500.0).abs() < 1e-6);
    assert_eq!(q10_sub.rows[1][0].as_i64(), Some(3));
    assert!((q10_sub.rows[1][1].as_f64().unwrap_or(0.0) - 2000.0).abs() < 1e-6);

    // Q15 bounded integer `GROUP BY l_suppkey` (`Fast Path A0b`): suppkey 10 -> 1000+500+2000 = 3500; suppkey 20 -> 500+810+1500 = 2810
    let q15_sub = exec_sql(
        &db,
        "SELECT l_suppkey, SUM(l_extendedprice * (1.0 - l_discount)) AS total_revenue \
         FROM c_li WHERE l_shipdate >= '1995-03-01' AND l_shipdate < '1995-04-01' \
         GROUP BY l_suppkey ORDER BY l_suppkey",
    );
    assert_eq!(q15_sub.rows.len(), 2);
    assert_eq!(q15_sub.rows[0][0].as_i64(), Some(10));
    assert!((q15_sub.rows[0][1].as_f64().unwrap_or(0.0) - 3500.0).abs() < 1e-6);
    assert_eq!(q15_sub.rows[1][0].as_i64(), Some(20));
    assert!((q15_sub.rows[1][1].as_f64().unwrap_or(0.0) - 2810.0).abs() < 1e-6);

    // Q22 `SUBSTRING(c_phone FROM 1 FOR 2)` dictionary pushdown
    let q22_sub = exec_sql(
        &db,
        "SELECT SUBSTRING(c_phone FROM 1 FOR 2) AS cntrycode, COUNT(*), SUM(c_acctbal) \
         FROM c_cust WHERE SUBSTRING(c_phone FROM 1 FOR 2) IN ('13', '23') \
         GROUP BY SUBSTRING(c_phone FROM 1 FOR 2) ORDER BY cntrycode",
    );
    assert_eq!(q22_sub.rows.len(), 2);
    assert_eq!(q22_sub.rows[0][0].as_str(), Some("13"));
    assert_eq!(q22_sub.rows[0][1].as_i64(), Some(2));
    assert!((q22_sub.rows[0][2].as_f64().unwrap_or(0.0) - 1300.0).abs() < 1e-6);
}
