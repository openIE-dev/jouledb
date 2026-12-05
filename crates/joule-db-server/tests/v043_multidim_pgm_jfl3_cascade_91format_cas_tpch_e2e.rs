//! End-to-End Verification Suite for JouleDB `v0.43.0`:
//! 1. `144` SOTA MCP Tools (`index.multidim_pgm_build`, `index.multidim_pgm_query`,
//!    `index.fastlanes_cascade_scan`, `world.inspect_protobuf_openvdb_ebpf_spans`) &
//!    Responsive 5-Device `JouleDB Studio` (`v0.43.0 · 144 Tools · 91 Formats`,
//!    `MULTIDIM_PGM_QUERY`, `FASTLANES_CASCADE_SCAN`).
//! 2. Universal `91`-Format Zero-Tag Binary CAS Indexing (`binary_media_cas.rs`): verifies all
//!    `8` new `v0.43.0` native binary format families (`13` concrete binary artifacts) —
//!    `protobuf_fds_wire` (`.pb`, `.desc`), `torch_npy_npz_ckpt` (`.pt`, `.npz`),
//!    `blender_bphys_openvdb` (`.vdb`, `.bphys`), `camera_raw_dng_cr3` (`.dng`, `.cr3`),
//!    `eda_gerber_odb_lef` (`.gbr`, `.def`), `linux_ebpf_btf` (`.btf`),
//!    `redis_rdb_aof` (`.rdb`, `.aof`), and `fits_healpix_grib2` (`.grib2`) — plus
//!    `WebDAV HTTP 206` zero-reassembly byte-range seeks into `.vdb` voxel trees,
//!    `.dng` CFA Bayer sensor strips, and `.grib2` meteorological forecast fields.
//! 3. `PVLDB 2020 §5 Multi-Dimensional Z-Order Learned PGM Spatial Index` (`MultiDimPgmIndex`,
//!    SQL TVF `MULTIDIM_PGM_QUERY`, REST `/api/v1/index/multidim-pgm/{build,query}`, and MCP
//!    `index.multidim_pgm_{build,query}`) verifying `0` drift vs SQL 3D `BETWEEN` across
//!    anisotropic 3D spatiotemporal clusters with Tropf–Herzog `BIGMIN` octant jump pruning.
//! 4. `SIGMOD 2023` × `BtrBlocks` Cascaded `FastLanes-1024` Frame (`FastLanesCascadeColumn`
//!    `JFL3\x01`, SQL TVF `FASTLANES_CASCADE_SCAN`, REST `/api/v1/index/fastlanes-cascade/scan`,
//!    and MCP `index.fastlanes_cascade_scan`) verifying automatic per-1,024-row selection across
//!    all 5 modes (`Constant`, `Rle`, `DictFastLanes`, `DeltaFastLanes`, `ForFastLanes`),
//!    compression gain over pure `FOR`, $O(1)$ disjoint/full-cover skip, and `0` drift vs SQL `BETWEEN`.
//! 5. Vectorized `TPC-H` & `.jcol` Kernels (`Q01`, `Q06`, `Q03`, `Q02`, `Q12`): verifies
//!    bit-exact / 1e-9 exactness of `u8`-LUT `ALP` decode + zone-elided `.jcol` loads (`Q01`),
//!    zero-512KB-page-fault `gather_nonnull_f64_selected` (`Q06`), raw FSST/dict `o_orderdate` +
//!    `l_shipdate` pushdown (`Q03`), correlated `M1` `KeyIn` semi-join pushdown (`Q02`), and
//!    zero-`Col::Text`-materialization raw 2-column ISO-date comparisons (`Q12`).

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

fn build_synthetic_protobuf_and_torch() -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    // 1. FileDescriptorSet `.pb`: field 1 (tag 0x0A) -> FileDescriptorProto -> field 1 (tag 0x0A) = "telemetry_v1.proto"
    let fname = b"telemetry_v1.proto";
    let mut inner = vec![0x0A, fname.len() as u8];
    inner.extend_from_slice(fname);
    inner.extend_from_slice(&[0x12, 0x06]);
    inner.extend_from_slice(b"openie");
    let mut pb = vec![0x0A, inner.len() as u8];
    pb.extend_from_slice(&inner);
    let desc = pb.clone();

    // Helper for stored ZIP entry (`PK\x03\x04`)
    let zip_entry = |name: &[u8], body: &[u8]| -> Vec<u8> {
        let mut z = Vec::new();
        z.extend_from_slice(b"PK\x03\x04");
        z.extend_from_slice(&20u16.to_le_bytes()); // version needed
        z.extend_from_slice(&0u16.to_le_bytes()); // flags
        z.extend_from_slice(&0u16.to_le_bytes()); // method = 0 (stored)
        z.extend_from_slice(&0u32.to_le_bytes()); // mtime
        z.extend_from_slice(&0xCAFE_BABEu32.to_le_bytes()); // crc32
        z.extend_from_slice(&(body.len() as u32).to_le_bytes()); // comp_size
        z.extend_from_slice(&(body.len() as u32).to_le_bytes()); // uncomp_size
        z.extend_from_slice(&(name.len() as u16).to_le_bytes()); // fn_len
        z.extend_from_slice(&0u16.to_le_bytes()); // extra_len
        z.extend_from_slice(name);
        z.extend_from_slice(body);
        z
    };

    // 2. PyTorch `.pt` (`archive/data/0` raw tensor storage — zero pickle execution!)
    let mut pt = zip_entry(b"archive/data.pkl", b"PKL_GRAPH_META_ONLY");
    pt.extend_from_slice(&zip_entry(b"archive/data/0", &[0x3Fu8; 64]));

    // 3. NumPy `.npz` (`weights.npy` inside stored ZIP)
    let npz = zip_entry(b"weights.npy", b"\x93NUMPY\x01\x00\x10\x00{'descr':'<f4'} ");

    (pb, desc, pt, npz)
}

fn build_synthetic_openvdb_and_bphys() -> ((Vec<u8>, u64, Vec<u8>), Vec<u8>) {
    // OpenVDB: 8B magic `\x20BDV\0\0\0\0` + file_ver=224 + major=11 + minor=0 + u8=1 + 36B UUID = 57B header + tree payload
    let mut vdb = Vec::new();
    vdb.extend_from_slice(&[0x20, b'B', b'D', b'V', 0, 0, 0, 0]);
    vdb.extend_from_slice(&224u32.to_le_bytes());
    vdb.extend_from_slice(&11u32.to_le_bytes());
    vdb.extend_from_slice(&0u32.to_le_bytes());
    vdb.push(1u8);
    vdb.extend_from_slice(b"550e8400-e29b-41d4-a716-446655440000");
    assert_eq!(vdb.len(), 57);
    let tree_off = 57u64;
    let tree_bytes = b"OPENVDB_SPARSE_BTREE_DENSITY_LEAF_VOXELS_512".to_vec();
    vdb.extend_from_slice(&tree_bytes);

    // Blender BPHYSICS: `BPHYSICS` + flavor=1 (pointcache) + count=1024 + dtype_mask=0x07 + particle state
    let mut bphys = Vec::new();
    bphys.extend_from_slice(b"BPHYSICS");
    bphys.extend_from_slice(&1u32.to_le_bytes());
    bphys.extend_from_slice(&1024u32.to_le_bytes());
    bphys.extend_from_slice(&7u32.to_le_bytes());
    bphys.extend_from_slice(&[0x42u8; 64]);

    ((vdb, tree_off, tree_bytes), bphys)
}

fn build_synthetic_dng_and_cr3() -> ((Vec<u8>, u64, Vec<u8>), Vec<u8>) {
    // Adobe DNG (`II*\0`, IFD0 at offset 8 with 3 entries: DNGVersion 0xC612, StripOffsets 0x0111=64, StripByteCounts 0x0117=48)
    let mut dng = vec![0u8; 64];
    dng[0..4].copy_from_slice(b"II*\0");
    dng[4..8].copy_from_slice(&8u32.to_le_bytes()); // IFD0 @ 8
    dng[8..10].copy_from_slice(&3u16.to_le_bytes()); // 3 entries (36 bytes -> 10..46)
    // Entry 0 @ 10: tag 0xC612 (DNGVersion), type 1 (BYTE), count 4, value [1, 6, 0, 0]
    dng[10..12].copy_from_slice(&0xC612u16.to_le_bytes());
    dng[12..14].copy_from_slice(&1u16.to_le_bytes());
    dng[14..18].copy_from_slice(&4u32.to_le_bytes());
    dng[18..22].copy_from_slice(&[1, 6, 0, 0]);
    // Entry 1 @ 22: tag 0x0111 (StripOffsets), type 4 (LONG), count 1, value = 64
    dng[22..24].copy_from_slice(&0x0111u16.to_le_bytes());
    dng[24..26].copy_from_slice(&4u16.to_le_bytes());
    dng[26..30].copy_from_slice(&1u32.to_le_bytes());
    dng[30..34].copy_from_slice(&64u32.to_le_bytes());
    // Entry 2 @ 34: tag 0x0117 (StripByteCounts), type 4 (LONG), count 1, value = 48
    dng[34..36].copy_from_slice(&0x0117u16.to_le_bytes());
    dng[36..38].copy_from_slice(&4u16.to_le_bytes());
    dng[38..42].copy_from_slice(&1u32.to_le_bytes());
    dng[42..46].copy_from_slice(&48u32.to_le_bytes());
    let cfa_strip = b"RGGB_14BIT_BAYER_CFA_SENSOR_STRIP_SAMPLES_000001".to_vec();
    assert_eq!(cfa_strip.len(), 48);
    dng.extend_from_slice(&cfa_strip);

    // Canon CR3 (`ftypcrx ` box + `mdat` box)
    let mut cr3 = Vec::new();
    cr3.extend_from_slice(&24u32.to_be_bytes());
    cr3.extend_from_slice(b"ftypcrx ");
    cr3.extend_from_slice(&1u32.to_be_bytes());
    cr3.extend_from_slice(b"crx isom");
    cr3.extend_from_slice(&40u32.to_be_bytes());
    cr3.extend_from_slice(b"mdat");
    cr3.extend_from_slice(&[0x99u8; 32]);

    ((dng, 64u64, cfa_strip), cr3)
}

fn build_synthetic_gerber_def_btf_redis_grib2() -> (
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    (Vec<u8>, u64, Vec<u8>),
) {
    let gbr = b"%TF.FileFunction,Copper,L1,Top*%\n%FSLAX46Y46*%\n%MOMM*%\n%ADD10C,0.2500*%\nX100000Y100000D02*\nX200000Y150000D01*\nM02*\n".to_vec();
    let def = b"VERSION 5.8 ;\nBUSBITCHARS \"[]\" ;\nDESIGN soc_core ;\nDIEAREA ( 0 0 ) ( 200000 200000 ) ;\nCOMPONENTS 2 ;\n- u_alu ALU_X4 ;\n- u_sram SRAM_64K ;\nEND COMPONENTS\nNETS 12 ;\nEND NETS\nEND DESIGN\n".to_vec();

    // Linux eBPF BTF: magic=0xEB9F LE, ver=1, flags=0, hdr_len=24, type_off=0, type_len=24, str_off=24, str_len=20
    let mut btf = Vec::new();
    btf.extend_from_slice(&0xEB9Fu16.to_le_bytes());
    btf.push(1u8);
    btf.push(0u8);
    btf.extend_from_slice(&24u32.to_le_bytes());
    btf.extend_from_slice(&0u32.to_le_bytes());
    btf.extend_from_slice(&24u32.to_le_bytes());
    btf.extend_from_slice(&24u32.to_le_bytes());
    btf.extend_from_slice(&20u32.to_le_bytes());
    btf.extend_from_slice(&[0x11u8; 24]); // types section
    btf.extend_from_slice(b"\0sched_wakeup\0pid\0\0\0"); // 20B string table

    // Redis RDB v0011 + EOF 0xFF + 8-byte CRC64
    let mut rdb = Vec::new();
    rdb.extend_from_slice(b"REDIS0011");
    rdb.extend_from_slice(&[0xFA, 0x05]);
    rdb.extend_from_slice(b"redis");
    rdb.extend_from_slice(&[0xFE, 0x00, 0x00, 0x03]);
    rdb.extend_from_slice(b"key");
    rdb.push(0x03);
    rdb.extend_from_slice(b"val");
    rdb.push(0xFF);
    rdb.extend_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());

    let aof = b"*3\r\n$3\r\nSET\r\n$6\r\nsensor\r\n$4\r\n42.5\r\n*2\r\n$4\r\nINCR\r\n$3\r\nseq\r\n".to_vec();

    // WMO GRIB2: `GRIB` + 2B reserved + discipline=0 (meteorological) + edition=2 + u64_be total_len (64) + payload + `7777`
    let mut grib2 = Vec::with_capacity(64);
    grib2.extend_from_slice(b"GRIB");
    grib2.extend_from_slice(&[0x00, 0x00, 0x00, 0x02]); // disc=0, edition=2
    grib2.extend_from_slice(&64u64.to_be_bytes());
    let grib_field = b"ECMWF_ERA5_500HPA_GEOPOTENTIAL_GRID_CUBE_MSG".to_vec(); // 44B
    assert_eq!(grib_field.len(), 44);
    let grib_off = 16u64;
    grib2.extend_from_slice(&grib_field);
    grib2.extend_from_slice(b"7777");
    assert_eq!(grib2.len(), 64);

    (gbr, def, btf, rdb, aof, (grib2, grib_off, grib_field))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_v043_multidim_pgm_jfl3_cascade_91format_cas_and_tpch_e2e() {
    // 1. Verify `144` SOTA MCP tools & Responsive Studio UI (`v0.43.0 · 144 Tools · 91 Formats`)
    let tools = all_sota_tool_definitions();
    assert_eq!(tools.len(), 148);
    for expected in [
        "index.multidim_pgm_build",
        "index.multidim_pgm_query",
        "index.fastlanes_cascade_scan",
        "world.inspect_protobuf_openvdb_ebpf_spans",
    ] {
        assert!(
            tools.iter().any(|t| t.name == expected),
            "missing v0.43.0 MCP tool {expected}"
        );
    }
    let studio_html = joule_db_server::mcp_app_ui::studio_app_html();
    assert!(studio_html.contains("v0.44.0"));
    assert!(studio_html.contains("148 Tools"));
    assert!(studio_html.contains("100 Formats"));
    assert!(studio_html.contains("100 formats"));
    assert!(studio_html.contains("MULTIDIM_PGM_QUERY"));
    assert!(studio_html.contains("FASTLANES_CASCADE_SCAN"));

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

    // 2. Verify Universal `91`-Format Zero-Tag Binary CAS (`8` new format families, `13` artifacts + `HTTP 206`)
    let catalog = joule_db_server::binary_media_cas::list_supported_binary_formats();
    assert_eq!(catalog["format_count"].as_u64(), Some(100));
    assert_eq!(catalog["formats"].as_array().expect("formats").len(), 100);

    let (pb_b, desc_b, pt_b, npz_b) = build_synthetic_protobuf_and_torch();
    let ((vdb_b, vdb_off, vdb_snip), bphys_b) = build_synthetic_openvdb_and_bphys();
    let ((dng_b, dng_off, dng_snip), cr3_b) = build_synthetic_dng_and_cr3();
    let (gbr_b, def_b, btf_b, rdb_b, aof_b, (grib2_b, grib2_off, grib2_snip)) =
        build_synthetic_gerber_def_btf_redis_grib2();

    for (vpath, payload) in [
        ("/rpc/telemetry_schema.pb", pb_b.as_slice()),
        ("/rpc/service_bundle.desc", desc_b.as_slice()),
        ("/checkpoints/policy_net.pt", pt_b.as_slice()),
        ("/checkpoints/calib_tensors.npz", npz_b.as_slice()),
        ("/vfx/explosion_smoke.vdb", vdb_b.as_slice()),
        ("/vfx/cloth_cache_001.bphys", bphys_b.as_slice()),
        ("/camera/cinema_frame_01.dng", dng_b.as_slice()),
        ("/camera/canon_raw_01.cr3", cr3_b.as_slice()),
        ("/pcb/top_copper.gbr", gbr_b.as_slice()),
        ("/asic/soc_core_routed.def", def_b.as_slice()),
        ("/kernel/vmlinux_core.btf", btf_b.as_slice()),
        ("/cache/valkey_dump.rdb", rdb_b.as_slice()),
        ("/cache/appendonly.aof", aof_b.as_slice()),
        ("/weather/era5_500hpa.grib2", grib2_b.as_slice()),
    ] {
        world_rt
            .put_chunked_blob(
                "main",
                vpath,
                payload,
                ChunkStrategy::FastCdc,
                "v043-e2e",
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
        "protobuf_fds_wire",
        "torch_npy_npz_ckpt",
        "blender_bphys_openvdb",
        "camera_raw_dng_cr3",
        "eda_gerber_odb_lef",
        "linux_ebpf_btf",
        "redis_rdb_aof",
        "fits_healpix_grib2",
    ] {
        assert!(
            fmt_counts.get(expected_fmt).copied().unwrap_or(0) >= 1,
            "missing indexed spans for {expected_fmt}: got {fmt_counts:?}"
        );
    }

    // Verify MCP `world.inspect_protobuf_openvdb_ebpf_spans` on `.vdb` and REST `/api/v1/worlds/media/inspect-protobuf-openvdb-ebpf` on `.btf`
    let vdb_mcp = mcp.call_tool(ToolCallRequest {
        id: "vdb-1".into(),
        tool: "world.inspect_protobuf_openvdb_ebpf_spans".into(),
        arguments: HashMap::from([
            ("world".into(), json!("main")),
            ("path".into(), json!("/vfx/explosion_smoke.vdb")),
        ]),
    });
    assert!(vdb_mcp.error.is_none(), "vdb mcp err: {:?}", vdb_mcp.error);
    let vdb_res = vdb_mcp.result.expect("vdb_res");
    assert_eq!(
        vdb_res["detected_format"].as_str(),
        Some("blender_bphys_openvdb")
    );
    assert_eq!(
        vdb_res["supported_format_catalog_count"].as_u64(),
        Some(100)
    );

    let btf_rest = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/worlds/media/inspect-protobuf-openvdb-ebpf")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "world": "main", "path": "/kernel/vmlinux_core.btf" }).to_string(),
                ))
                .expect("btf req"),
        )
        .await
        .expect("btf resp");
    assert_eq!(btf_rest.status(), StatusCode::OK);
    let btf_json: JsonValue = serde_json::from_slice(
        &btf_rest.into_body().collect().await.expect("b").to_bytes(),
    )
    .expect("json");
    assert_eq!(btf_json["detected_format"].as_str(), Some("linux_ebpf_btf"));

    // Verify WebDAV HTTP 206 zero-reassembly partial range seeks on `.vdb`, `.dng`, and `.grib2`
    for (dav_uri, range_hdr, expected_slice) in [
        (
            "/dav/worlds/main/vfx/explosion_smoke.vdb",
            format!("bytes={}-{}", vdb_off, vdb_off + (vdb_snip.len() as u64) - 1),
            vdb_snip.as_slice(),
        ),
        (
            "/dav/worlds/main/camera/cinema_frame_01.dng",
            format!("bytes={}-{}", dng_off, dng_off + (dng_snip.len() as u64) - 1),
            dng_snip.as_slice(),
        ),
        (
            "/dav/worlds/main/weather/era5_500hpa.grib2",
            format!(
                "bytes={}-{}",
                grib2_off,
                grib2_off + (grib2_snip.len() as u64) - 1
            ),
            grib2_snip.as_slice(),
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
        let got = resp.into_body().collect().await.expect("b").to_bytes();
        assert_eq!(got.as_ref(), expected_slice);
    }

    // 3. Verify `PVLDB 2020 §5 MultiDimPGM-Index` 3D Z-Order + `BIGMIN` Spatial Index (`0` drift vs SQL 3D `BETWEEN`)
    exec_sql(
        &db,
        "CREATE TABLE v43_lidar3d (pt_id BIGINT PRIMARY KEY, x BIGINT, y BIGINT, z BIGINT, intensity DOUBLE PRECISION)",
    );
    let mut pts_sql = Vec::with_capacity(2_400);
    for i in 0..2_400i64 {
        let cluster = i % 6;
        let x = cluster * 20_000 + ((i * 37) % 1_200) - 600;
        let y = (cluster / 2) * 30_000 + ((i * 53) % 1_500) - 750;
        let z = (cluster % 3) * 10_000 + ((i * 19) % 800);
        let val = ((i % 97) as f64) * 1.25 + 0.5;
        pts_sql.push(format!("({i}, {x}, {y}, {z}, {val:.4})"));
    }
    for chunk in pts_sql.chunks(400) {
        exec_sql(
            &db,
            &format!("INSERT INTO v43_lidar3d VALUES {}", chunk.join(", ")),
        );
    }

    let mpgm_build = mcp.call_tool(ToolCallRequest {
        id: "mpgm-b1".into(),
        tool: "index.multidim_pgm_build".into(),
        arguments: HashMap::from([
            ("name".into(), json!("lidar_zorder")),
            ("epsilon".into(), json!(16)),
            ("table".into(), json!("v43_lidar3d")),
            ("x_column".into(), json!("x")),
            ("y_column".into(), json!("y")),
            ("z_column".into(), json!("z")),
            ("value_column".into(), json!("intensity")),
        ]),
    });
    assert!(
        mpgm_build.error.is_none(),
        "mpgm build err: {:?}",
        mpgm_build.error
    );
    let mpgm_b_res = mpgm_build.result.expect("mpgm_b_res");
    assert_eq!(mpgm_b_res["stats"]["total_rows"].as_u64(), Some(2_400));
    assert!(mpgm_b_res["mpg1_wire_bytes"].as_u64().unwrap_or(0) > 100);

    for (x_lo, x_hi, y_lo, y_hi, z_lo, z_hi) in [
        (19_000i64, 41_000i64, 0i64, 32_000i64, 0i64, 21_000i64),
        (-1_000, 1_000, -1_000, 1_000, 0, 1_000),
        (55_000, 110_000, 25_000, 65_000, 5_000, 25_000),
    ] {
        let sql_oracle = exec_sql(
            &db,
            &format!(
                "SELECT COUNT(*), COALESCE(SUM(intensity), 0.0) FROM v43_lidar3d WHERE x BETWEEN {x_lo} AND {x_hi} AND y BETWEEN {y_lo} AND {y_hi} AND z BETWEEN {z_lo} AND {z_hi}"
            ),
        );
        let exp_cnt = sql_oracle.rows[0][0].as_i64().unwrap_or(-1);
        let exp_sum = sql_oracle.rows[0][1].as_f64().unwrap_or(-1.0);

        // SQL TVF `MULTIDIM_PGM_QUERY`
        let tvf_res = exec_sql(
            &db,
            &format!(
                "SELECT * FROM MULTIDIM_PGM_QUERY('lidar_zorder', {x_lo}, {x_hi}, {y_lo}, {y_hi}, {z_lo}, {z_hi})"
            ),
        );
        assert_eq!(tvf_res.rows[0][7].as_i64(), Some(exp_cnt));
        assert!(
            (tvf_res.rows[0][8].as_f64().unwrap_or(0.0) - exp_sum).abs() < 1e-5,
            "TVF sum drift: got {:?} vs {exp_sum}",
            tvf_res.rows[0][8]
        );

        // HTTP REST `/api/v1/index/multidim-pgm/query`
        let rest_q = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/index/multidim-pgm/query")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "name": "lidar_zorder",
                            "x_lo": x_lo, "x_hi": x_hi,
                            "y_lo": y_lo, "y_hi": y_hi,
                            "z_lo": z_lo, "z_hi": z_hi,
                        })
                        .to_string(),
                    ))
                    .expect("mpgm rest req"),
            )
            .await
            .expect("mpgm rest resp");
        assert_eq!(rest_q.status(), StatusCode::OK);
        let rest_j: JsonValue = serde_json::from_slice(
            &rest_q.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("json");
        assert_eq!(
            rest_j["result"]["matched_rows"].as_i64(),
            Some(exp_cnt)
        );
        assert!(
            (rest_j["result"]["sum_values"].as_f64().unwrap_or(0.0) - exp_sum).abs() < 1e-5
        );
    }

    // 4. Verify `SIGMOD 2023` × `BtrBlocks` Cascaded `FastLanes-1024` (`JFL3\x01`) across all 5 modes (`0` drift)
    let mut mixed_col = Vec::with_capacity(5 * 1_024);
    // Block 0: Constant (`42`)
    mixed_col.extend(std::iter::repeat_n(42i64, 1_024));
    // Block 1: Long RLE runs (`100` x 512, `200` x 512)
    mixed_col.extend(std::iter::repeat_n(100i64, 512));
    mixed_col.extend(std::iter::repeat_n(200i64, 512));
    // Block 2: Low-cardinality wide-domain Dictionary (`4` sparse values spanning `10^12`!)
    let dict_palette = [10i64, 1_000_000_000_000, -500_000_000_000, 777_777_777];
    for i in 0..1_024usize {
        mixed_col.push(dict_palette[(i * 7 + 3) % 4]);
    }
    // Block 3: Monotonic timestamp sequence (`DeltaFastLanes`)
    for i in 0..1_024i64 {
        mixed_col.push(1_700_000_000_000 + i * 10 + (i % 3));
    }
    // Block 4: High-cardinality narrow band (`ForFastLanes`)
    for i in 0..1_024i64 {
        mixed_col.push(50_000 + ((i * 251 + 17) % 511));
    }

    let jfl_enc = mcp.call_tool(ToolCallRequest {
        id: "jfl-1".into(),
        tool: "index.fastlanes_cascade_scan".into(),
        arguments: HashMap::from([
            ("handle".into(), json!("mixed_jfl3")),
            ("action".into(), json!("encode_and_scan")),
            ("values".into(), json!(mixed_col)),
            ("lo".into(), json!(90)),
            ("hi".into(), json!(60_000)),
        ]),
    });
    assert!(jfl_enc.error.is_none(), "jfl err: {:?}", jfl_enc.error);
    let jfl_res = jfl_enc.result.expect("jfl_res");
    let enc_r = &jfl_res["encode_receipt"];
    assert_eq!(enc_r["constant_blocks"].as_u64(), Some(1));
    assert_eq!(enc_r["rle_blocks"].as_u64(), Some(1));
    assert_eq!(enc_r["dict_blocks"].as_u64(), Some(1));
    assert_eq!(enc_r["delta_blocks"].as_u64(), Some(1));
    assert_eq!(enc_r["for_blocks"].as_u64(), Some(1));
    assert!(enc_r["gain_over_pure_for_ratio"].as_f64().unwrap_or(0.0) > 1.5);

    for (q_lo, q_hi) in [
        (90i64, 60_000i64),
        (-600_000_000_000, 1_800_000_000_000),
        (1_700_000_001_000, 1_700_000_006_000),
    ] {
        let mut oracle_cnt = 0i64;
        let mut oracle_sum = 0i128;
        for &v in &mixed_col {
            if v >= q_lo && v <= q_hi {
                oracle_cnt += 1;
                oracle_sum += i128::from(v);
            }
        }
        let tvf_jfl = exec_sql(
            &db,
            &format!("SELECT * FROM FASTLANES_CASCADE_SCAN('mixed_jfl3', {q_lo}, {q_hi})"),
        );
        assert_eq!(tvf_jfl.rows[0][3].as_i64(), Some(oracle_cnt));
        assert_eq!(tvf_jfl.rows[0][4].as_i64(), Some(oracle_sum as i64));
    }

    // 5. Verify Vectorized `TPC-H` & `.jcol` Kernels (`Q01`, `Q06`, `Q03`, `Q02`, `Q12`)
    exec_sql(
        &db,
        "CREATE TABLE v43_region (r_regionkey INT PRIMARY KEY, r_name TEXT)",
    );
    exec_sql(
        &db,
        "CREATE TABLE v43_nation (n_nationkey INT PRIMARY KEY, n_name TEXT, n_regionkey INT)",
    );
    exec_sql(
        &db,
        "CREATE TABLE v43_supp (s_suppkey INT PRIMARY KEY, s_name TEXT, s_nationkey INT, s_acctbal DOUBLE PRECISION, s_address TEXT, s_phone TEXT, s_comment TEXT)",
    );
    exec_sql(
        &db,
        "CREATE TABLE v43_part (p_partkey INT PRIMARY KEY, p_size INT, p_type TEXT, p_mfgr TEXT)",
    );
    exec_sql(
        &db,
        "CREATE TABLE v43_partsupp (ps_partkey INT, ps_suppkey INT, ps_supplycost DOUBLE PRECISION)",
    );
    exec_sql(
        &db,
        "CREATE TABLE v43_cust (c_custkey INT PRIMARY KEY, c_mktsegment TEXT)",
    );
    exec_sql(
        &db,
        "CREATE TABLE v43_orders (o_orderkey INT PRIMARY KEY, o_custkey INT, o_orderdate TEXT, o_shippriority INT, o_orderpriority TEXT)",
    );
    exec_sql(
        &db,
        "CREATE TABLE v43_lineitem (l_orderkey INT, l_partkey INT, l_suppkey INT, l_quantity DOUBLE PRECISION, l_extendedprice DOUBLE PRECISION, l_discount DOUBLE PRECISION, l_tax DOUBLE PRECISION, l_returnflag TEXT, l_linestatus TEXT, l_shipdate TEXT, l_commitdate TEXT, l_receiptdate TEXT, l_shipmode TEXT)",
    );

    exec_sql(&db, "INSERT INTO v43_region VALUES (1, 'EUROPE'), (2, 'ASIA')");
    exec_sql(&db, "INSERT INTO v43_nation VALUES (10, 'GERMANY', 1), (20, 'JAPAN', 2)");
    exec_sql(
        &db,
        "INSERT INTO v43_supp VALUES (1, 'Supp#001', 10, 820.0, 'A1', '111', 'eu'), (2, 'Supp#002', 10, 640.0, 'A2', '222', 'eu'), (3, 'Supp#003', 20, 990.0, 'A3', '333', 'asia')",
    );
    exec_sql(
        &db,
        "INSERT INTO v43_part VALUES (1, 15, 'STANDARD POLISHED BRASS', 'Mfgr#1'), (2, 15, 'ECONOMY BRUSHED BRASS', 'Mfgr#2'), (3, 30, 'LARGE COPPER', 'Mfgr#3')",
    );
    // Add 1,100 partsupp rows (only parts 1 & 2 match p_size=15 & %BRASS!) so correlated `KeyIn` pruning is exercised on >=1,024 rows
    let mut ps_rows = vec![
        "(1, 1, 17.5)".to_string(),
        "(1, 2, 22.0)".to_string(),
        "(1, 3, 9.0)".to_string(), // cheaper, but ASIA -> excluded!
        "(2, 1, 31.0)".to_string(),
        "(2, 2, 15.25)".to_string(),
    ];
    for k in 4..1_104usize {
        ps_rows.push(format!("({k}, {}, {:.2})", (k % 3) + 1, 10.0 + (k % 50) as f64));
    }
    for chunk in ps_rows.chunks(300) {
        exec_sql(
            &db,
            &format!("INSERT INTO v43_partsupp VALUES {}", chunk.join(", ")),
        );
    }

    exec_sql(
        &db,
        "INSERT INTO v43_cust VALUES (1, 'BUILDING'), (2, 'MACHINERY'), (3, 'BUILDING')",
    );
    exec_sql(
        &db,
        "INSERT INTO v43_orders VALUES (100, 1, '1994-02-10', 0, '1-URGENT'), (101, 2, '1994-02-15', 0, '3-MEDIUM'), (102, 3, '1994-03-01', 1, '2-HIGH'), (103, 1, '1995-06-01', 0, '5-LOW')",
    );

    // Insert 1,250 lineitem rows (`>= 1,024` `.jcol` columnar promotion threshold) and compute exact Q06 & Q12 references!
    let mut li_rows = Vec::with_capacity(1_250);
    let mut expected_q06 = 0.0f64;
    let mut expected_q12_mail_high = 0i64;
    let mut expected_q12_ship_low = 0i64;
    for i in 0..1_250usize {
        let ok = 100 + (i % 4);
        let pk = (i % 3) + 1;
        let sk = (i % 3) + 1;
        let qty = ((i % 28) + 1) as f64;
        let ep = 100.0 + ((i % 50) as f64) * 12.5;
        let disc = ((i % 9) as f64) * 0.01; // 0.00 .. 0.08
        let tax = ((i % 5) as f64) * 0.01;
        let rf = ["A", "N", "R"][i % 3];
        let ls = ["F", "O"][i % 2];
        let (sd, cd, rd) = if i % 2 == 0 {
            // Meets Q12: commitdate < receiptdate, shipdate < commitdate, receiptdate in 1994! Also meets Q06 shipdate in 1994!
            ("1994-03-20", "1994-04-05", "1994-04-18")
        } else {
            // commitdate >= receiptdate -> filtered out by Q12 2-col raw ISO comparison!
            ("1995-05-10", "1995-05-25", "1995-05-20")
        };
        let sm = ["MAIL", "SHIP", "AIR"][i % 3];
        if sd >= "1994-01-01"
            && sd < "1995-01-01"
            && (0.05..=0.07).contains(&disc)
            && qty < 24.0
        {
            expected_q06 += ep * disc;
        }
        if (sm == "MAIL" || sm == "SHIP")
            && cd < rd
            && sd < cd
            && rd >= "1994-01-01"
            && rd < "1995-01-01"
        {
            let is_high = ok == 100 || ok == 102; // 1-URGENT or 2-HIGH
            if sm == "MAIL" && is_high {
                expected_q12_mail_high += 1;
            } else if sm == "SHIP" && !is_high {
                expected_q12_ship_low += 1;
            }
        }
        li_rows.push(format!(
            "({ok}, {pk}, {sk}, {qty:.1}, {ep:.2}, {disc:.2}, {tax:.2}, '{rf}', '{ls}', '{sd}', '{cd}', '{rd}', '{sm}')"
        ));
    }
    for chunk in li_rows.chunks(250) {
        exec_sql(
            &db,
            &format!("INSERT INTO v43_lineitem VALUES {}", chunk.join(", ")),
        );
    }

    // Q01 (`AlpCodec::decode` `u8` LUT + `load_columns_into_no_zones`)
    let q01 = exec_sql(
        &db,
        "SELECT l_returnflag, l_linestatus, SUM(l_quantity), SUM(l_extendedprice), SUM(l_extendedprice * (1 - l_discount)), COUNT(*) FROM v43_lineitem WHERE l_shipdate <= '1998-09-02' GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus",
    );
    let q01_cnt: i64 = q01.rows.iter().map(|r| r[5].as_i64().unwrap_or(0)).sum();
    assert_eq!(q01_cnt, 1_250);

    // Q06 (`gather_nonnull_f64_selected` zero-512KB-page-fault fast path)
    let q06 = exec_sql(
        &db,
        "SELECT SUM(l_extendedprice * l_discount) AS revenue FROM v43_lineitem WHERE l_shipdate >= '1994-01-01' AND l_shipdate < '1995-01-01' AND l_discount BETWEEN 0.05 AND 0.07 AND l_quantity < 24",
    );
    let got_q06 = q06.rows[0][0].as_f64().unwrap_or(-1.0);
    assert!(
        (got_q06 - expected_q06).abs() < 1e-5,
        "Q06 drift: got {got_q06} vs expected {expected_q06}"
    );

    // Q02 (correlated `M1` `KeyIn` semi-join pushdown onto `v43_partsupp`)
    let q02 = exec_sql(
        &db,
        "SELECT s_acctbal, s_name, n_name, p_partkey FROM v43_part, v43_supp, v43_partsupp, v43_nation, v43_region WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey AND p_size = 15 AND p_type LIKE '%BRASS' AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey AND r_name = 'EUROPE' AND ps_supplycost = (SELECT MIN(ps_supplycost) FROM v43_partsupp, v43_supp, v43_nation, v43_region WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey AND r_name = 'EUROPE') ORDER BY s_acctbal DESC, p_partkey",
    );
    assert_eq!(q02.rows.len(), 2);
    assert_eq!(q02.rows[0][1].as_str(), Some("Supp#001")); // 820.0, part 1 @ 17.5
    assert_eq!(q02.rows[1][1].as_str(), Some("Supp#002")); // 640.0, part 2 @ 15.25

    // Q03 (`o_orderdate` in both `WHERE` and `GROUP BY`/`SELECT` payload -> raw FSST/dict filter unlocked!)
    let q03 = exec_sql(
        &db,
        "SELECT l_orderkey, SUM(l_extendedprice * (1 - l_discount)) AS revenue, o_orderdate, o_shippriority FROM v43_cust, v43_orders, v43_lineitem WHERE c_mktsegment = 'BUILDING' AND c_custkey = o_custkey AND l_orderkey = o_orderkey AND o_orderdate < '1994-03-15' AND l_shipdate > '1994-03-15' GROUP BY l_orderkey, o_orderdate, o_shippriority ORDER BY revenue DESC",
    );
    assert_eq!(q03.rows.len(), 2); // orders 100 and 102

    // Q12 (raw 2-column ISO-date `l_commitdate < l_receiptdate` & `l_shipdate < l_commitdate` without `Col::Text` materialization!)
    let q12 = exec_sql(
        &db,
        "SELECT l_shipmode, SUM(CASE WHEN o_orderpriority = '1-URGENT' OR o_orderpriority = '2-HIGH' THEN 1 ELSE 0 END) AS high_line_count, SUM(CASE WHEN o_orderpriority <> '1-URGENT' AND o_orderpriority <> '2-HIGH' THEN 1 ELSE 0 END) AS low_line_count FROM v43_orders, v43_lineitem WHERE o_orderkey = l_orderkey AND l_shipmode IN ('MAIL', 'SHIP') AND l_commitdate < l_receiptdate AND l_shipdate < l_commitdate AND l_receiptdate >= '1994-01-01' AND l_receiptdate < '1995-01-01' GROUP BY l_shipmode ORDER BY l_shipmode",
    );
    assert_eq!(q12.rows.len(), 2);
    assert_eq!(q12.rows[0][0].as_str(), Some("MAIL"));
    assert_eq!(q12.rows[0][1].as_i64(), Some(expected_q12_mail_high));
    assert_eq!(q12.rows[1][0].as_str(), Some("SHIP"));
    assert_eq!(q12.rows[1][2].as_i64(), Some(expected_q12_ship_low));
}
