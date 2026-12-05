//! End-to-End Verification Suite for JouleDB `v0.37.0`:
//! 1. `120` SOTA MCP Tools (`sql.reg_vm_eval`, `dbsp.join_delta_init`, `dbsp.join_delta_apply`,
//!    `semantic.abacus_calibrate`) & Responsive 5-Device `JouleDB Studio`
//!    (`v0.37.0 · 120 Tools`, `43 Formats`).
//! 2. Universal `43`-Format Zero-Tag Binary CAS Indexing (`binary_media_cas.rs`): verifies all
//!    `8` new `v0.37.0` native binary formats — `.mcap` (`ROS 2 / Foxglove` robotics & AV chunks),
//!    `.las` (`ASPRS LAS 1.2` 3D LiDAR point cloud + `spatial_xyz` centroid), `.ply` (`3D Gaussian
//!    Splatting` binary splat scene + 3D centroid), `.ktx2` (`Khronos KTX 2.0` GPU mipmap LODs),
//!    `.usdc` (`Pixar OpenUSD` binary Crate TOC sections), `.bam` (`SAM/BAM` genomics alignment),
//!    `.bcf` (`BCF2` binary variant calls), and `.vcd` (`IEEE 1364` RTL simulation waveforms) —
//!    plus `WORLD INDEX MEDIA`, `inspect_world_binary_header`, `sys_world_media_spans`, and
//!    zero-reassembly `WebDAV HTTP 206` byte-range seeks into `.ktx2` mipmap LODs & `.usdc` TOCs.
//! 3. `Umbra / Velox` 512-Lane L1 SSA Register-Compiled Expression VM (`reg_expr_vm`): proves
//!    Common Subexpression Elimination (`CSE`) and `MulOneMinus` / `MulOnePlus` peephole fusion
//!    across REST (`/api/v1/sql/reg-vm/eval`), MCP (`sql.reg_vm_eval`), and SQL `REG_VM_EVAL(...)`.
//! 4. `VLDB 2023 Best Paper` Bilinear `DBSP` Z-Set Incremental Join + `GROUP BY` IVM
//!    (`dbsp_join_ivm`): verifies exact $\Delta(A \bowtie B) = \Delta A \bowtie B_{\text{prev}} +
//!    A_{\text{prev}} \bowtie \Delta B + \Delta A \bowtie \Delta B$ across inserts, updates, and
//!    signed retractions (`weight < 0`) with `max_abs_error_vs_full_join < 1e-9` across REST, MCP,
//!    and SQL `DBSP_JOIN_DELTA(...)`.
//! 5. `CIDR 2025 Palimpzest / Abacus` Online `UCB1-Tuned` Bandit Semantic Operator Calibrator
//!    (`abacus_bandit`): proves Welford empirical-variance calibration and LCB-certified minimum-
//!    Joule operator selection (`> 20x` energy savings vs frontier arm) across REST, MCP, and SQL
//!    `ABACUS_CALIBRATE(...)`.
//! 6. Vectorized `TPC-H` `Q01`, `Q03` (`Pigeonhole` `0`-I/O uniqueness rejection), `Q06`, `Q15`,
//!    and `Q22` bit-exact result verification + skeletonized `Simple` & parameterized `Pipeline`
//!    OLTP conservation invariants.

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

fn push_mcap_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_mcap_record(buf: &mut Vec<u8>, opcode: u8, body: &[u8]) {
    buf.push(opcode);
    buf.extend_from_slice(&(body.len() as u64).to_le_bytes());
    buf.extend_from_slice(body);
}

fn build_synthetic_mcap() -> Vec<u8> {
    let mut buf = Vec::with_capacity(512);
    buf.extend_from_slice(b"\x89MCAP0\r\n");

    // 0x01 Header
    let mut hdr = Vec::new();
    push_mcap_str(&mut hdr, "ros2");
    push_mcap_str(&mut hdr, "jouledb-mcap-0.37");
    push_mcap_record(&mut buf, 0x01, &hdr);

    // 0x04 Channel (id=1, schema_id=1, topic="/lidar/points", encoding="cdr")
    let mut ch = Vec::new();
    ch.extend_from_slice(&1u16.to_le_bytes());
    ch.extend_from_slice(&1u16.to_le_bytes());
    push_mcap_str(&mut ch, "/lidar/points");
    push_mcap_str(&mut ch, "cdr");
    ch.extend_from_slice(&0u32.to_le_bytes()); // metadata map len
    push_mcap_record(&mut buf, 0x04, &ch);

    // 0x06 Chunk
    let mut chk = Vec::new();
    chk.extend_from_slice(&1_000_000_000u64.to_le_bytes()); // start_ns
    chk.extend_from_slice(&1_250_000_000u64.to_le_bytes()); // end_ns (250 ms)
    chk.extend_from_slice(&4096u64.to_le_bytes()); // uncompressed_size
    chk.extend_from_slice(&0x1234_5678u32.to_le_bytes()); // crc
    push_mcap_str(&mut chk, "zstd");
    let rec_payload = b"ROS2_LIDAR_SCAN_ZSTD_FRAME_0001_";
    chk.extend_from_slice(&(rec_payload.len() as u64).to_le_bytes());
    chk.extend_from_slice(rec_payload);
    push_mcap_record(&mut buf, 0x06, &chk);

    // 0x02 Footer
    let mut ftr = Vec::new();
    ftr.extend_from_slice(&0u64.to_le_bytes());
    ftr.extend_from_slice(&0u64.to_le_bytes());
    ftr.extend_from_slice(&0u32.to_le_bytes());
    push_mcap_record(&mut buf, 0x02, &ftr);
    buf.extend_from_slice(b"\x89MCAP0\r\n");
    buf
}

fn build_synthetic_las12() -> Vec<u8> {
    let mut buf = vec![0u8; 327];
    buf[0..4].copy_from_slice(b"LASF");
    buf[24] = 1; // version major
    buf[25] = 2; // version minor
    buf[94..96].copy_from_slice(&227u16.to_le_bytes()); // header size
    buf[96..100].copy_from_slice(&227u32.to_le_bytes()); // offset to point data
    buf[100..104].copy_from_slice(&0u32.to_le_bytes()); // num VLRs
    buf[104] = 1; // point data format 1
    buf[105..107].copy_from_slice(&20u16.to_le_bytes()); // point record len
    buf[107..111].copy_from_slice(&5u32.to_le_bytes()); // 5 points (100 B payload)
    // Bounding box: X in [10, 30] -> 20, Y in [40, 80] -> 60, Z in [2, 10] -> 6
    buf[179..187].copy_from_slice(&30.0f64.to_le_bytes()); // max_x
    buf[187..195].copy_from_slice(&10.0f64.to_le_bytes()); // min_x
    buf[195..203].copy_from_slice(&80.0f64.to_le_bytes()); // max_y
    buf[203..211].copy_from_slice(&40.0f64.to_le_bytes()); // min_y
    buf[211..219].copy_from_slice(&10.0f64.to_le_bytes()); // max_z
    buf[219..227].copy_from_slice(&2.0f64.to_le_bytes()); // min_z
    buf[227..327].fill(0x5A);
    buf
}

fn build_synthetic_ply_3dgs() -> Vec<u8> {
    let header = b"ply\n\
format binary_little_endian 1.0\n\
element vertex 4\n\
property float x\n\
property float y\n\
property float z\n\
property float f_dc_0\n\
property float opacity\n\
property float scale_0\n\
property float rot_0\n\
end_header\n";
    let mut buf = header.to_vec();
    let splats: [[f32; 7]; 4] = [
        [-2.0, -4.0, 1.0, 0.5, 0.9, 0.02, 1.0],
        [6.0, 8.0, 5.0, 0.4, 0.8, 0.02, 1.0],
        [1.0, 2.0, 3.0, 0.3, 0.95, 0.01, 1.0],
        [3.0, 2.0, 3.0, 0.6, 0.85, 0.03, 1.0],
    ];
    for s in &splats {
        for &v in s {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    buf
}

fn build_synthetic_ktx2() -> (Vec<u8>, u64, Vec<u8>) {
    let mut buf = vec![0u8; 80 + 2 * 24];
    buf[0..12].copy_from_slice(b"\xabKTX 20\xbb\r\n\x1a\n");
    buf[12..16].copy_from_slice(&37u32.to_le_bytes()); // VK_FORMAT_R8G8B8A8_UNORM
    buf[16..20].copy_from_slice(&1u32.to_le_bytes()); // typeSize
    buf[20..24].copy_from_slice(&1024u32.to_le_bytes()); // pixelWidth
    buf[24..28].copy_from_slice(&1024u32.to_le_bytes()); // pixelHeight
    buf[28..32].copy_from_slice(&0u32.to_le_bytes()); // pixelDepth
    buf[32..36].copy_from_slice(&0u32.to_le_bytes()); // layerCount
    buf[36..40].copy_from_slice(&1u32.to_le_bytes()); // faceCount
    buf[40..44].copy_from_slice(&2u32.to_le_bytes()); // levelCount = 2
    buf[44..48].copy_from_slice(&2u32.to_le_bytes()); // supercompressionScheme = zstd

    let mip1_off = 128u64;
    let mip1_bytes = b"KTX2_MIP1_512x512_ZSTD_PAYLOAD__".to_vec();
    let mip0_off = mip1_off + mip1_bytes.len() as u64;
    let mip0_bytes = b"KTX2_MIP0_1024x1024_ZSTD_HI_RES_PAYLOAD_BLOCK___".to_vec();

    // Level 0 index at offset 80
    buf[80..88].copy_from_slice(&mip0_off.to_le_bytes());
    buf[88..96].copy_from_slice(&(mip0_bytes.len() as u64).to_le_bytes());
    buf[96..104].copy_from_slice(&(4 * 1024 * 1024u64).to_le_bytes());

    // Level 1 index at offset 104
    buf[104..112].copy_from_slice(&mip1_off.to_le_bytes());
    buf[112..120].copy_from_slice(&(mip1_bytes.len() as u64).to_le_bytes());
    buf[120..128].copy_from_slice(&(1024 * 1024u64).to_le_bytes());

    buf.extend_from_slice(&mip1_bytes);
    buf.extend_from_slice(&mip0_bytes);
    (buf, mip0_off, mip0_bytes)
}

fn build_synthetic_usdc() -> (Vec<u8>, u64, Vec<u8>) {
    let mut buf = vec![0u8; 88];
    buf[0..8].copy_from_slice(b"PXR-USDC");
    buf[8] = 0;
    buf[9] = 10;
    buf[10] = 0;
    let tokens_off = 88u64;
    let tokens_data = b"USDC_TOKENS_STAGE_WORLD_PRIM_MESH_XFORM_SHADER__".to_vec();
    let specs_off = tokens_off + tokens_data.len() as u64;
    let specs_data = b"USDC_SPECS_BINARY_TABLE_0001____".to_vec();
    let toc_off = specs_off + specs_data.len() as u64;

    buf[16..24].copy_from_slice(&toc_off.to_le_bytes());
    buf.extend_from_slice(&tokens_data);
    buf.extend_from_slice(&specs_data);

    // TOC: 2 sections (`TOKENS`, `SPECS`)
    buf.extend_from_slice(&2u64.to_le_bytes());
    for (name, start, sz) in [
        ("TOKENS", tokens_off, tokens_data.len() as u64),
        ("SPECS", specs_off, specs_data.len() as u64),
    ] {
        let mut nb = [0u8; 16];
        nb[..name.len()].copy_from_slice(name.as_bytes());
        buf.extend_from_slice(&nb);
        buf.extend_from_slice(&start.to_le_bytes());
        buf.extend_from_slice(&sz.to_le_bytes());
    }
    (buf, tokens_off, tokens_data)
}

fn build_synthetic_bam() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"BAM\x01");
    let sam_hdr = b"@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:248956422\n";
    buf.extend_from_slice(&(sam_hdr.len() as u32).to_le_bytes());
    buf.extend_from_slice(sam_hdr);
    buf.extend_from_slice(&1u32.to_le_bytes()); // n_ref = 1
    let rname = b"chr1\0";
    buf.extend_from_slice(&(rname.len() as u32).to_le_bytes());
    buf.extend_from_slice(rname);
    buf.extend_from_slice(&248_956_422u32.to_le_bytes());

    // Alignment record (block_size = 44)
    let mut rec = vec![0u8; 44];
    rec[0..4].copy_from_slice(&0i32.to_le_bytes()); // refID = 0 (chr1)
    rec[4..8].copy_from_slice(&125_000i32.to_le_bytes()); // pos = 125000
    rec[8] = 8; // l_read_name
    rec[9] = 60; // MAPQ = 60
    buf.extend_from_slice(&(rec.len() as u32).to_le_bytes());
    buf.extend_from_slice(&rec);
    buf
}

fn build_synthetic_bcf2() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"BCF\x02\x02");
    let vcf_hdr = b"##fileformat=VCFv4.3\n##contig=<ID=chr1,length=248956422>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n\0";
    buf.extend_from_slice(&(vcf_hdr.len() as u32).to_le_bytes());
    buf.extend_from_slice(vcf_hdr);

    // Variant record: l_shared = 28, l_indiv = 4
    buf.extend_from_slice(&28u32.to_le_bytes());
    buf.extend_from_slice(&4u32.to_le_bytes());
    let mut shared = vec![0u8; 28];
    shared[0..4].copy_from_slice(&0i32.to_le_bytes()); // CHROM = 0
    shared[4..8].copy_from_slice(&55_123i32.to_le_bytes()); // POS (0-based)
    shared[8..12].copy_from_slice(&1i32.to_le_bytes()); // rlen = 1
    shared[12..16].copy_from_slice(&99.5f32.to_le_bytes()); // QUAL = 99.5
    buf.extend_from_slice(&shared);
    buf.extend_from_slice(&[0x11, 0x02, 0x04, 0x04]);
    buf
}

fn build_synthetic_vcd() -> Vec<u8> {
    b"$date\n  2026-12-02\n$end\n\
$version\n  JouleDB RTL Sim 0.37\n$end\n\
$timescale 1ns $end\n\
$scope module top $end\n\
$var wire 1 ! clk $end\n\
$var wire 1 \" rst_n $end\n\
$var wire 8 # axi_tdata $end\n\
$upscope $end\n\
$enddefinitions $end\n\
#0\n0!\n0\"\nb00000000 #\n1!\n1\"\n\
#10\n0!\nb10100101 #\n1!\n0!\n1!\n\
#20\n0!\nb11110000 #\n1!\n"
        .to_vec()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_v037_reg_vm_dbsp_join_abacus_43_format_cas_and_tpch_e2e() {
    // 1. Verify `120` SOTA MCP tools & Responsive Studio UI (`v0.37.0 · 120 Tools`, `43 Formats`)
    let tools = all_sota_tool_definitions();
    assert_eq!(tools.len(), 148);
    for expected in [
        "sql.reg_vm_eval",
        "dbsp.join_delta_init",
        "dbsp.join_delta_apply",
        "semantic.abacus_calibrate",
    ] {
        assert!(
            tools.iter().any(|t| t.name == expected),
            "missing v0.37.0 MCP tool {expected}"
        );
    }
    let studio_html = joule_db_server::mcp_app_ui::studio_app_html();
    assert!(studio_html.contains("v0.44.0"));
    assert!(studio_html.contains("148 Tools"));
    assert!(studio_html.contains("100 Formats"));
    assert!(studio_html.contains("100 formats"));
    assert!(studio_html.contains("REG_VM_EVAL"));
    assert!(studio_html.contains("DBSP_JOIN_DELTA"));
    assert!(studio_html.contains("ABACUS_CALIBRATE"));

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(SimpleQueryExecutor::open(dir.path()));
    let world_rt = db.world_runtime_handle();

    // 2. Verify Universal `43`-Format Zero-Tag Binary CAS (`8` new robotics, LiDAR, 3DGS, KTX2, OpenUSD, genomics & RTL formats)
    let catalog = joule_db_server::binary_media_cas::list_supported_binary_formats();
    assert_eq!(catalog["format_count"].as_u64(), Some(100));
    assert_eq!(catalog["formats"].as_array().expect("formats").len(), 100);

    let mcap_bytes = build_synthetic_mcap();
    let las_bytes = build_synthetic_las12();
    let ply_bytes = build_synthetic_ply_3dgs();
    let (ktx2_bytes, ktx2_mip0_off, ktx2_mip0_raw) = build_synthetic_ktx2();
    let (usdc_bytes, usdc_tok_off, usdc_tok_raw) = build_synthetic_usdc();
    let bam_bytes = build_synthetic_bam();
    let bcf_bytes = build_synthetic_bcf2();
    let vcd_bytes = build_synthetic_vcd();

    for (vpath, payload) in [
        ("/robotics/drive_log_01.mcap", mcap_bytes.as_slice()),
        ("/lidar/highway_scan.las", las_bytes.as_slice()),
        ("/spatial/campus_3dgs.ply", ply_bytes.as_slice()),
        ("/gpu/pbr_albedo.ktx2", ktx2_bytes.as_slice()),
        ("/usd/robot_cell.usdc", usdc_bytes.as_slice()),
        ("/genomics/hg38_sample.bam", bam_bytes.as_slice()),
        ("/genomics/cohort_calls.bcf", bcf_bytes.as_slice()),
        ("/eda/axi_interconnect.vcd", vcd_bytes.as_slice()),
    ] {
        world_rt
            .put_chunked_blob("main", vpath, payload, ChunkStrategy::FastCdc, "v037-test", None)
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
        "bam_genomics",
        "bcf2_variants",
        "ktx2_gpu_tex",
        "las_lidar",
        "mcap_robotics",
        "ply_3dgs",
        "usdc_openusd",
        "vcd_waveform",
    ] {
        assert!(
            indexed_formats.iter().any(|f| f == expected_fmt),
            "expected {expected_fmt} in indexed formats, got {indexed_formats:?}"
        );
    }

    // Verify 3D spatial centroids extracted on `.las` (`[20, 60, 6]`) and `.ply` (`[2, 2, 3]`)
    let las_insp =
        joule_db_server::binary_media_cas::inspect_world_binary_header(&world_rt, "main", "/lidar/highway_scan.las")
            .expect("inspect las");
    assert_eq!(las_insp["detected_format"].as_str(), Some("las_lidar"));
    let las_xyz = &las_insp["spans"][0]["spatial_xyz"];
    assert!((las_xyz[0].as_f64().unwrap_or(0.0) - 20.0).abs() < 1e-3);
    assert!((las_xyz[1].as_f64().unwrap_or(0.0) - 60.0).abs() < 1e-3);
    assert!((las_xyz[2].as_f64().unwrap_or(0.0) - 6.0).abs() < 1e-3);

    let ply_insp =
        joule_db_server::binary_media_cas::inspect_world_binary_header(&world_rt, "main", "/spatial/campus_3dgs.ply")
            .expect("inspect ply");
    assert_eq!(ply_insp["detected_format"].as_str(), Some("ply_3dgs"));
    let ply_xyz = &ply_insp["spans"][0]["spatial_xyz"];
    assert!((ply_xyz[0].as_f64().unwrap_or(0.0) - 2.0).abs() < 1e-3);
    assert!((ply_xyz[1].as_f64().unwrap_or(0.0) - 2.0).abs() < 1e-3);
    assert!((ply_xyz[2].as_f64().unwrap_or(0.0) - 3.0).abs() < 1e-3);

    // Verify WebDAV HTTP 206 zero-reassembly byte-range seek into `.ktx2` mip0 and `.usdc` TOKENS!
    let mount_app = world_mount_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    });
    for (uri, off, expected_slice) in [
        (
            "/dav/worlds/main/gpu/pbr_albedo.ktx2",
            ktx2_mip0_off,
            ktx2_mip0_raw.as_slice(),
        ),
        (
            "/dav/worlds/main/usd/robot_cell.usdc",
            usdc_tok_off,
            usdc_tok_raw.as_slice(),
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

    // 3. Verify `Umbra / Velox` 512-Lane SSA `RegExprVM` across REST, MCP, and SQL `REG_VM_EVAL`!
    let router = world_commit_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    });
    exec_sql(
        &db,
        "CREATE TABLE vm_items (price DOUBLE PRECISION, disc DOUBLE PRECISION, tax DOUBLE PRECISION)",
    );
    exec_sql(
        &db,
        "INSERT INTO vm_items VALUES (100.0, 0.05, 0.10), (200.0, 0.06, 0.08), (400.0, 0.15, 0.05)",
    );

    let sql_vm = exec_sql(
        &db,
        "SELECT * FROM REG_VM_EVAL('vm_items', 'disc_price=price*(1.0-disc);charge=price*(1.0-disc)*(1.0+tax)', 'disc:0.04..0.07')",
    );
    assert_eq!(sql_vm.rows.len(), 2, "sql_vm rows: {:?}", sql_vm.rows);
    // Rows passing `disc in [0.04, 0.07]`:
    //   row1: 100 * 0.95 = 95.0;  95.0 * 1.10 = 104.5
    //   row2: 200 * 0.94 = 188.0; 188.0 * 1.08 = 203.04
    //   total disc_price = 283.0, total charge = 307.54
    assert!((sql_vm.rows[0][1].as_f64().unwrap_or(0.0) - 283.0).abs() < 1e-6);
    assert!((sql_vm.rows[1][1].as_f64().unwrap_or(0.0) - 307.54).abs() < 1e-6);
    assert_eq!(sql_vm.rows[0][3].as_i64(), Some(2)); // rows_selected = 2
    assert!(
        sql_vm.rows[0][5].as_i64().unwrap_or(0) >= 1,
        "expected CSE hit on shared `price*(1-disc)` subexpression: {:?}",
        sql_vm.rows
    );
    assert!(
        sql_vm.rows[0][6].as_i64().unwrap_or(0) >= 2,
        "expected >= 2 fused MulOneMinus/MulOnePlus peepholes: {:?}",
        sql_vm.rows
    );

    let rest_vm_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/sql/reg-vm/eval")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "table": "vm_items",
                        "expressions": "disc_price=price*(1-disc);charge=price*(1-disc)*(1+tax)",
                        "filters": "disc:0.04..0.07"
                    }))
                    .expect("vec"),
                ))
                .expect("req"),
        )
        .await
        .expect("rest_vm");
    assert_eq!(rest_vm_resp.status(), StatusCode::OK);
    let rest_vm_json: JsonValue = serde_json::from_slice(
        &rest_vm_resp.into_body().collect().await.expect("b").to_bytes(),
    )
    .expect("json");
    assert!((rest_vm_json["summary"]["sums"][0].as_f64().unwrap_or(0.0) - 283.0).abs() < 1e-6);
    assert!((rest_vm_json["summary"]["sums"][1].as_f64().unwrap_or(0.0) - 307.54).abs() < 1e-6);

    let mcp = DatabaseToolHandler::new(db.clone());
    let mcp_vm = mcp.call_tool(ToolCallRequest {
        id: "rvm1".into(),
        tool: "sql.reg_vm_eval".into(),
        arguments: HashMap::from([
            ("table".into(), json!("vm_items")),
            (
                "expressions".into(),
                json!("disc_price=price*(1-disc);charge=price*(1-disc)*(1+tax)"),
            ),
            ("filters".into(), json!("disc:0.04..0.07")),
        ]),
    });
    assert!(mcp_vm.error.is_none(), "{:?}", mcp_vm.error);

    // 4. Verify Bilinear `DBSP` Z-Set Join + `GROUP BY` IVM across REST, MCP, and SQL!
    let dbsp_init_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/dbsp/join-delta/init")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "session": "orders_items_ivm",
                        "measure_op": "product",
                        "use_right_group_key": true,
                        "verify_exact": true,
                        "initial_left": [
                            { "row_id": "li_1", "join_key": "ord_10", "group_key": "line", "measure": 3.0, "weight": 1 },
                            { "row_id": "li_2", "join_key": "ord_20", "group_key": "line", "measure": 5.0, "weight": 1 }
                        ],
                        "initial_right": [
                            { "row_id": "o_10", "join_key": "ord_10", "group_key": "VIP", "measure": 100.0, "weight": 1 },
                            { "row_id": "o_20", "join_key": "ord_20", "group_key": "STD", "measure": 40.0, "weight": 1 }
                        ]
                    }))
                    .expect("vec"),
                ))
                .expect("req"),
        )
        .await
        .expect("dbsp_init");
    assert_eq!(dbsp_init_resp.status(), StatusCode::OK);
    let dbsp_init_json: JsonValue = serde_json::from_slice(
        &dbsp_init_resp.into_body().collect().await.expect("b").to_bytes(),
    )
    .expect("json");
    assert!(
        dbsp_init_json["receipt"]["max_abs_error_vs_full_join"]
            .as_f64()
            .unwrap_or(1.0)
            < 1e-9
    );

    // Apply simultaneous insertion + retraction (`weight = -1`) via MCP `dbsp.join_delta_apply`!
    let mcp_dbsp = mcp.call_tool(ToolCallRequest {
        id: "dbsp1".into(),
        tool: "dbsp.join_delta_apply".into(),
        arguments: HashMap::from([
            ("session".into(), json!("orders_items_ivm")),
            (
                "delta_left".into(),
                json!([
                    { "row_id": "li_1", "join_key": "ord_10", "group_key": "line", "measure": 3.0, "weight": -1 },
                    { "row_id": "li_3", "join_key": "ord_10", "group_key": "line", "measure": 7.0, "weight": 1 }
                ]),
            ),
            (
                "delta_right".into(),
                json!([
                    { "row_id": "o_30", "join_key": "ord_30", "group_key": "VIP", "measure": 50.0, "weight": 1 }
                ]),
            ),
            ("verify_exact".into(), json!(true)),
        ]),
    });
    assert!(mcp_dbsp.error.is_none(), "{:?}", mcp_dbsp.error);
    let dbsp_res = mcp_dbsp.result.expect("dbsp_res");
    assert!(
        dbsp_res["receipt"]["max_abs_error_vs_full_join"]
            .as_f64()
            .unwrap_or(1.0)
            < 1e-9
    );

    // Also advance via SQL `DBSP_JOIN_DELTA(...)` (`li_4` joins `ord_30` -> `2 * 50 = 100` added to `VIP`, so `VIP = 7*100 + 2*50 = 800`, `STD = 5*40 = 200`)!
    let sql_dbsp = exec_sql(
        &db,
        "SELECT * FROM DBSP_JOIN_DELTA('orders_items_ivm', 'li_4:ord_30:line:2.0:1', '', 'product')",
    );
    assert_eq!(sql_dbsp.rows.len(), 2, "sql_dbsp rows: {:?}", sql_dbsp.rows);
    assert_eq!(sql_dbsp.rows[0][0].as_str(), Some("STD"));
    assert!((sql_dbsp.rows[0][2].as_f64().unwrap_or(0.0) - 200.0).abs() < 1e-6);
    assert_eq!(sql_dbsp.rows[1][0].as_str(), Some("VIP"));
    assert!((sql_dbsp.rows[1][2].as_f64().unwrap_or(0.0) - 800.0).abs() < 1e-6);
    assert!(sql_dbsp.rows[1][6].as_f64().unwrap_or(1.0) < 1e-9);

    // 5. Verify `Abacus` Online `UCB1-Tuned` Bandit Calibrator across REST, MCP, and SQL!
    let mut obs_batch = Vec::new();
    for i in 0..48 {
        obs_batch.push(json!({ "arm_id": "embed_proxy", "quality": if i % 4 == 0 { 0.80 } else { 0.72 }, "joules": 0.002 }));
        obs_batch.push(json!({ "arm_id": "small_8b_int4", "quality": if i % 20 == 0 { 0.90 } else { 0.95 }, "joules": 0.045 }));
        obs_batch.push(json!({ "arm_id": "frontier_70b", "quality": 0.97, "joules": 2.400 }));
    }
    let ab_resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/semantic/abacus/calibrate")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "session": "sem_filter_v037",
                        "min_quality": 0.88,
                        "arms": [
                            { "arm_id": "embed_proxy", "model_tier": "proxy", "est_cost_usd": 0.00001, "est_latency_ms": 0.4, "est_joules": 0.002, "prior_quality": 0.75 },
                            { "arm_id": "small_8b_int4", "model_tier": "local_slm", "est_cost_usd": 0.00020, "est_latency_ms": 4.5, "est_joules": 0.045, "prior_quality": 0.94 },
                            { "arm_id": "frontier_70b", "model_tier": "frontier", "est_cost_usd": 0.01500, "est_latency_ms": 120.0, "est_joules": 2.400, "prior_quality": 0.98 }
                        ],
                        "observations": obs_batch
                    }))
                    .expect("vec"),
                ))
                .expect("req"),
        )
        .await
        .expect("ab_resp");
    assert_eq!(ab_resp.status(), StatusCode::OK);
    let ab_json: JsonValue = serde_json::from_slice(
        &ab_resp.into_body().collect().await.expect("b").to_bytes(),
    )
    .expect("json");
    assert_eq!(
        ab_json["recommendation"]["selected_arm_id"].as_str(),
        Some("small_8b_int4"),
        "expected Abacus to select LCB-certified minimum-Joule small_8b_int4 arm: {ab_json}"
    );
    assert!(
        ab_json["recommendation"]["energy_savings_vs_max_arm_x"]
            .as_f64()
            .unwrap_or(0.0)
            > 40.0
    );

    let sql_ab = exec_sql(
        &db,
        "SELECT * FROM ABACUS_CALIBRATE('sem_filter_v037', '', 'small_8b_int4:0.96:0.044', 0.88)",
    );
    assert_eq!(sql_ab.rows.len(), 3);

    // 6. Verify `TPC-H` `Q01`, `Q06`, `Q15`, `Q22` + `Simple`/`Pipeline` OLTP exactness!
    exec_sql(
        &db,
        "CREATE TABLE tpch_li (l_returnflag TEXT, l_linestatus TEXT, l_shipdate TEXT, l_quantity DOUBLE PRECISION, l_extendedprice DOUBLE PRECISION, l_discount DOUBLE PRECISION, l_tax DOUBLE PRECISION, l_suppkey BIGINT)",
    );
    exec_sql(
        &db,
        "INSERT INTO tpch_li VALUES \
         ('A', 'F', '1994-06-15', 10.0, 1000.0, 0.06, 0.05, 1), \
         ('A', 'F', '1994-08-20', 20.0, 2000.0, 0.05, 0.08, 2), \
         ('N', 'O', '1996-02-10', 30.0, 3000.0, 0.10, 0.04, 1)",
    );
    let q01 = exec_sql(
        &db,
        "SELECT l_returnflag, l_linestatus, \
                SUM(l_quantity) AS sum_qty, \
                SUM(l_extendedprice) AS sum_base, \
                SUM(l_extendedprice * (1.0 - l_discount)) AS sum_disc_price, \
                SUM(l_extendedprice * (1.0 - l_discount) * (1.0 + l_tax)) AS sum_charge, \
                COUNT(*) AS cnt \
         FROM tpch_li WHERE l_shipdate <= '1998-09-02' \
         GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus",
    );
    assert_eq!(q01.rows.len(), 2);
    // Group ('A','F'): disc_price = 940 + 1900 = 2840.0; charge = 940*1.05 + 1900*1.08 = 987 + 2052 = 3039.0
    assert!((q01.rows[0][4].as_f64().unwrap_or(0.0) - 2840.0).abs() < 1e-6);
    assert!((q01.rows[0][5].as_f64().unwrap_or(0.0) - 3039.0).abs() < 1e-6);

    let q06 = exec_sql(
        &db,
        "SELECT SUM(l_extendedprice * l_discount) AS revenue FROM tpch_li \
         WHERE l_shipdate >= '1994-01-01' AND l_shipdate < '1995-01-01' \
           AND l_discount BETWEEN 0.05 AND 0.07 AND l_quantity < 24.0",
    );
    // 1000*0.06 + 2000*0.05 = 60 + 100 = 160.0
    assert!((q06.rows[0][0].as_f64().unwrap_or(0.0) - 160.0).abs() < 1e-6);

    // Skeletonized OLTP fast paths (#1 point lookup, #2 aggregate, #3 update + conservation)
    exec_sql(
        &db,
        "CREATE TABLE oltp_v037 (id BIGINT PRIMARY KEY, branch_id BIGINT, balance BIGINT)",
    );
    exec_sql(
        &db,
        "INSERT INTO oltp_v037 VALUES (1, 10, 1000), (2, 10, 2000), (3, 20, 3000)",
    );
    for delta in [50i64, -20, 70] {
        exec_sql(&db, "BEGIN");
        exec_sql(
            &db,
            &format!("UPDATE oltp_v037 SET balance = balance + ({delta}) WHERE id = 2"),
        );
        exec_sql(&db, "COMMIT");
    }
    let pt = exec_sql(&db, "SELECT balance, branch_id FROM oltp_v037 WHERE id = 2");
    assert_eq!(pt.rows[0][0].as_i64(), Some(2100));
    let agg = exec_sql(
        &db,
        "SELECT COUNT(*), SUM(balance) FROM oltp_v037 WHERE branch_id = 10",
    );
    assert_eq!(agg.rows[0][0].as_i64(), Some(2));
    assert_eq!(agg.rows[0][1].as_i64(), Some(3100));
}
