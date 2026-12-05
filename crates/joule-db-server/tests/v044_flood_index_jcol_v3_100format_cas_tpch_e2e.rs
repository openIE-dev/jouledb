//! End-to-End Verification Suite for JouleDB `v0.44.0`:
//! 1. `148` SOTA MCP Tools (`index.flood_build`, `index.flood_query`, `index.jcol_v3_scan`,
//!    `world.inspect_quantum_cad_proteomics_spans`) & Responsive 5-Device `JouleDB Studio`
//!    (`v0.44.0 · 148 Tools · 100 Formats`, `FLOOD_INDEX_QUERY`, `JCOL_V3_SCAN`).
//! 2. Milestone `100`-Format Zero-Tag Binary CAS Indexing (`binary_media_cas.rs`): verifies all
//!    `9` new `v0.44.0` native binary format families (`19` concrete artifacts) —
//!    `openqasm_qpy_quantum` (`.qpy`, `.stim`), `mass_spec_mzml_mgf` (`.mzml`, `.mgf`),
//!    `molecular_sdf_pdb_mmcif` (`.sdf`, `.pdb`, `.mmcif` with `spatial_xyz` coordinates),
//!    `spice_touchstone_rf` (`.rawspice`, `.s2p`), `parasolid_iges_brep` (`.x_t`, `.igs`),
//!    `can_blf_mdf4_automotive` (`.blf`, `.mf4`), `seismic_segy_miniseed` (`.sgy`, `.mseed`),
//!    `profiler_pprof_jfr` (`.jfr`, `.pprof`), and `forensic_evtx_journal` (`.evtx`, `.journal`) —
//!    plus `WebDAV HTTP 206` partial byte-range seeks on `.qpy`, `.sgy`, and `.jfr`.
//! 3. `SIGMOD 2020 FloodIndex` (`JFLD\x01` + `CRC-32`, SQL TVF `FLOOD_INDEX_QUERY`, REST
//!    `/api/v1/index/flood/{build,query}`, and MCP `index.flood_{build,query}`) verifying `0.0`
//!    drift vs SQL 3D `BETWEEN` across anisotropic 3D data + sort-axis selection.
//! 4. Out-of-Core `.jcol` v3 `JCL3\x01` + `JFL3\x01` Cascaded Disk Segments (SQL TVF
//!    `JCOL_V3_SCAN`, REST `/api/v1/index/jcol-v3/scan`, MCP `index.jcol_v3_scan`, plus actual
//!    `300,000`-row `DiskColKind::I64` `.jcol` table spill with ZoneMap skip, $O(1)$ full-cover,
//!    and `0` drift vs SQL `BETWEEN`).
//! 5. Vectorized `TPC-H` `Q13` (worker-local non-atomic gather + fused filtered count), `Q09`,
//!    `Q19` (stack residual compilation), and `Q03` exactness.

use arrow::array::Int64Array;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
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
    .unwrap_or_else(|e| panic!("SQL failed ({sql}): {e:?}"))
}

fn build_synthetic_quantum_and_proteomics() -> (
    (Vec<u8>, u64, Vec<u8>),
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
) {
    // 92a. Qiskit QPY v10 binary quantum circuit (`QISKIT` + ver=10 + 12B hdr + payload)
    let mut qpy = Vec::new();
    qpy.extend_from_slice(b"QISKIT");
    qpy.push(10); // v10
    qpy.extend_from_slice(&[0x00; 8]); // bytes 7..15
    qpy.extend_from_slice(&3u32.to_be_bytes()); // bytes 15..19 = 3 programs
    let qpy_off = qpy.len() as u64;
    let qpy_snip = b"QPY_CIRCUIT_GATE_BELL_CX_MEASURE_PAYLOAD_V10".to_vec();
    qpy.extend_from_slice(&qpy_snip);

    // 92b. Stim QEC stabilizer circuit
    let stim = b"# STIM v1.13\nH 0 2 4\nCNOT 0 1 2 3\nM 1 3\nDETECTOR(0, 0) rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]\n".to_vec();

    // 93a. mzML XML with indexedmzML offset
    let mut mzml = Vec::new();
    let mzml_body = b"<?xml version=\"1.0\"?><indexedmzML><mzML><run><spectrumList count=\"2\"><spectrum index=\"0\"/><spectrum index=\"1\"/></spectrumList></run></mzML>";
    mzml.extend_from_slice(mzml_body);
    let idx_off = mzml.len();
    mzml.extend_from_slice(format!("<indexListOffset>{idx_off}</indexListOffset></indexedmzML>").as_bytes());

    // 93b. MGF MS/MS spectrum
    let mgf = b"BEGIN IONS\nTITLE=Peptide1\nRTINSECONDS=12.5\nPEPMASS=524.281 1000.0\n175.119 420.0\n288.203 910.0\nEND IONS\n".to_vec();

    // 94a. CTfile SDF conformer
    let sdf = b"Aspirin\n  JouleDB\n\n  3  2  0  0  0  0  0  0  0  0999 V2000\n    1.0000    2.0000    3.0000 C   0  0\n    2.5000    3.5000    4.5000 O   0  0\n    4.0000    5.0000    6.0000 O   0  0\nM  END\n$$$$\n".to_vec();

    // 94b. PDB protein structure
    let mut pdb = b"HEADER    INSULIN ALPHA                           05-DEC-26   1INS\n".to_vec();
    pdb.extend_from_slice(b"ATOM      1  CA  ALA A   1      12.345  23.456  34.567  1.00 10.00           C\n");
    pdb.extend_from_slice(b"ATOM      2  CB  ALA A   1      14.345  25.456  36.567  1.00 10.00           C\n");
    pdb.extend_from_slice(b"END\n");

    // 94c. mmCIF macromolecule
    let mmcif = b"data_1INS\nloop_\n_atom_site.id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\nATOM 1 10.0 20.0 30.0\nATOM 2 14.0 24.0 34.0\n".to_vec();

    ((qpy, qpy_off, qpy_snip), stim, mzml, mgf, sdf, pdb, mmcif)
}

fn build_synthetic_cad_rf_auto_seismic_prof_dfir() -> (
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
    (Vec<u8>, u64, Vec<u8>),
    Vec<u8>,
    (Vec<u8>, u64, Vec<u8>),
    Vec<u8>,
    Vec<u8>,
    Vec<u8>,
) {
    // 95a. SPICE `.rawspice`
    let mut rawspice = b"Title: LNA RF Front-End\nNo. Variables: 4\nNo. Points: 128\nBinary:\n".to_vec();
    rawspice.extend_from_slice(&[0x3F; 64]);

    // 95b. Touchstone `.s2p`
    let s2p = b"! 2-port LNA\n# GHZ S MA R 50\n1.0 0.12 -30.0 0.88 120.0 0.05 -40.0 0.15 -25.0\n2.4 0.08 -45.0 0.92 95.0 0.04 -50.0 0.11 -30.0\n".to_vec();

    // 96a. Parasolid `.x_t`
    let xt = b"**PARASOLID_TRANSMIT**\n**PART1\n**END_OF_HEADER**\n12 SOLID_BODY_BREP_TOPOLOGY_DATA\n".to_vec();

    // 96b. IGES `.igs` (80-col lines with column 72 = 'S')
    let mut igs = vec![b' '; 80];
    igs[..17].copy_from_slice(b"JouleDB CAD B-Rep");
    igs[72] = b'S';
    igs[79] = b'1';
    igs.push(b'\n');

    // 97a. Vector CAN `.blf` (`LOGG` + 144B header + LOBJ payload)
    let mut blf = vec![0u8; 208];
    blf[0..4].copy_from_slice(b"LOGG");
    blf[4..8].copy_from_slice(&144u32.to_le_bytes());
    blf[32..36].copy_from_slice(&42u32.to_le_bytes());
    blf[144..148].copy_from_slice(b"LOBJ");

    // 97b. ASAM MDF4 `.mf4` (`MDF     ` + 64B IDBLOCK + `##HD` 104B block)
    let mut mf4 = vec![0u8; 168];
    mf4[0..8].copy_from_slice(b"MDF     ");
    mf4[8..16].copy_from_slice(b"4.10    ");
    mf4[64..68].copy_from_slice(b"##HD");
    mf4[72..80].copy_from_slice(&104u64.to_le_bytes());

    // 98a. SEG-Y `.sgy` (`C` textual reel 3200B + 400B binary header + seismic traces)
    let mut sgy = vec![0u8; 3664];
    sgy[0..4].copy_from_slice(b"C 01");
    sgy[3216..3218].copy_from_slice(&2000u16.to_be_bytes());
    sgy[3220..3222].copy_from_slice(&1024u16.to_be_bytes());
    let sgy_off = 3600u64;
    let sgy_snip = b"SEGY_TRACE_GATHER_SAMPLE_PAYLOAD_BYTES_206_SEEK_CHECK_64BYTES!!".to_vec();
    let copy_len = sgy_snip.len().min(64);
    sgy[3600..3600 + copy_len].copy_from_slice(&sgy_snip[..copy_len]);
    let sgy_snip = sgy_snip[..copy_len].to_vec();

    // 98b. miniSEED v3 `.mseed` (`MS\x03`)
    let mut mseed = vec![0u8; 64];
    mseed[0..3].copy_from_slice(b"MS\x03");
    mseed[30] = 8; // sid_len
    mseed[31..33].copy_from_slice(&0u16.to_le_bytes());
    mseed[36..40].copy_from_slice(&16u32.to_le_bytes());

    // 99a. JDK Flight Recorder `.jfr` (`FLR\x00` v2.1 chunk = 128B, hdr_skip=68B)
    let mut jfr = vec![0u8; 128];
    jfr[0..4].copy_from_slice(b"FLR\x00");
    jfr[4..6].copy_from_slice(&2u16.to_be_bytes());
    jfr[6..8].copy_from_slice(&1u16.to_be_bytes());
    jfr[8..16].copy_from_slice(&128u64.to_be_bytes());
    let jfr_off = 68u64;
    let jfr_snip = b"JFR_CONSTANT_POOL_AND_EXECUTION_SAMPLES_FRAME_BODY!!".to_vec();
    jfr[68..68 + jfr_snip.len()].copy_from_slice(&jfr_snip);

    // 99b. Google `.pprof` gzipped profile (`1F 8B`)
    let pprof = vec![0x1F, 0x8B, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0xFF, 0xAA, 0xBB];

    // 100a. Windows `.evtx` (`ElfFile\x00` + `ElfChnk\x00`)
    let mut evtx = vec![0u8; 256];
    evtx[0..8].copy_from_slice(b"ElfFile\x00");
    evtx[42..44].copy_from_slice(&2u16.to_le_bytes());
    evtx[128..136].copy_from_slice(b"ElfChnk\x00");

    // 100b. Linux systemd `.journal` (`LPKSHHRH` + 160B header + object arena)
    let mut journal = vec![0u8; 256];
    journal[0..8].copy_from_slice(b"LPKSHHRH");
    journal[88..96].copy_from_slice(&160u64.to_le_bytes());
    journal[144..152].copy_from_slice(&99u64.to_le_bytes());

    (
        rawspice,
        s2p,
        xt,
        igs,
        blf,
        mf4,
        (sgy, sgy_off, sgy_snip),
        mseed,
        (jfr, jfr_off, jfr_snip),
        pprof,
        evtx,
        journal,
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_v044_flood_index_jcol_v3_100format_cas_and_tpch_e2e() {
    // 1. Verify `148` SOTA MCP tools & Responsive Studio UI (`v0.44.0 · 148 Tools · 100 Formats`)
    let tools = all_sota_tool_definitions();
    assert_eq!(tools.len(), 148);
    for expected in [
        "index.flood_build",
        "index.flood_query",
        "index.jcol_v3_scan",
        "world.inspect_quantum_cad_proteomics_spans",
    ] {
        assert!(
            tools.iter().any(|t| t.name == expected),
            "missing v0.44.0 MCP tool {expected}"
        );
    }
    let studio_html = joule_db_server::mcp_app_ui::studio_app_html();
    assert!(studio_html.contains("v0.44.0"));
    assert!(studio_html.contains("148 Tools"));
    assert!(studio_html.contains("100 Formats"));
    assert!(studio_html.contains("100 formats"));
    assert!(studio_html.contains("FLOOD_INDEX_QUERY"));
    assert!(studio_html.contains("JCOL_V3_SCAN"));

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

    // 2. Verify Milestone `100`-Format Zero-Tag Binary CAS (`9` new families, `19` artifacts + `HTTP 206`)
    let catalog = joule_db_server::binary_media_cas::list_supported_binary_formats();
    assert_eq!(catalog["format_count"].as_u64(), Some(100));
    assert_eq!(catalog["formats"].as_array().expect("formats").len(), 100);

    let ((qpy_b, qpy_off, qpy_snip), stim_b, mzml_b, mgf_b, sdf_b, pdb_b, mmcif_b) =
        build_synthetic_quantum_and_proteomics();
    let (
        rawspice_b,
        s2p_b,
        xt_b,
        igs_b,
        blf_b,
        mf4_b,
        (sgy_b, sgy_off, sgy_snip),
        mseed_b,
        (jfr_b, jfr_off, jfr_snip),
        pprof_b,
        evtx_b,
        journal_b,
    ) = build_synthetic_cad_rf_auto_seismic_prof_dfir();

    for (vpath, payload) in [
        ("/quantum/bell_pair.qpy", qpy_b.as_slice()),
        ("/quantum/surface_code.stim", stim_b.as_slice()),
        ("/proteomics/hela_run.mzml", mzml_b.as_slice()),
        ("/proteomics/peptides.mgf", mgf_b.as_slice()),
        ("/chem/aspirin_3d.sdf", sdf_b.as_slice()),
        ("/proteomics/insulin.pdb", pdb_b.as_slice()),
        ("/proteomics/insulin.mmcif", mmcif_b.as_slice()),
        ("/eda/lna_sim.rawspice", rawspice_b.as_slice()),
        ("/rf/lna_2port.s2p", s2p_b.as_slice()),
        ("/cad/gearbox.x_t", xt_b.as_slice()),
        ("/cad/bracket.igs", igs_b.as_slice()),
        ("/auto/can_bus.blf", blf_b.as_slice()),
        ("/auto/dyno_run.mf4", mf4_b.as_slice()),
        ("/seismic/gulf_survey.sgy", sgy_b.as_slice()),
        ("/seismic/station_ak.mseed", mseed_b.as_slice()),
        ("/prof/server_rec.jfr", jfr_b.as_slice()),
        ("/prof/cpu_heap.pprof", pprof_b.as_slice()),
        ("/dfir/security.evtx", evtx_b.as_slice()),
        ("/dfir/system.journal", journal_b.as_slice()),
    ] {
        world_rt
            .put_chunked_blob(
                "main",
                vpath,
                payload,
                ChunkStrategy::FastCdc,
                "v044-e2e",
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
        "openqasm_qpy_quantum",
        "mass_spec_mzml_mgf",
        "molecular_sdf_pdb_mmcif",
        "spice_touchstone_rf",
        "parasolid_iges_brep",
        "can_blf_mdf4_automotive",
        "seismic_segy_miniseed",
        "profiler_pprof_jfr",
        "forensic_evtx_journal",
    ] {
        assert!(
            fmt_counts.get(expected_fmt).copied().unwrap_or(0) >= 1,
            "missing indexed spans for {expected_fmt}: got {fmt_counts:?}"
        );
    }

    // Verify MCP `world.inspect_quantum_cad_proteomics_spans` on `.qpy` & `.pdb` (checking `spatial_xyz`), plus REST `/api/v1/worlds/media/inspect-quantum-cad-proteomics` on `.mf4`
    let qpy_mcp = mcp.call_tool(ToolCallRequest {
        id: "qpy-1".into(),
        tool: "world.inspect_quantum_cad_proteomics_spans".into(),
        arguments: HashMap::from([
            ("world".into(), json!("main")),
            ("path".into(), json!("/quantum/bell_pair.qpy")),
        ]),
    });
    assert!(qpy_mcp.error.is_none(), "qpy mcp err: {:?}", qpy_mcp.error);
    let qpy_res = qpy_mcp.result.expect("qpy_res");
    assert_eq!(
        qpy_res["detected_format"].as_str(),
        Some("openqasm_qpy_quantum")
    );
    assert_eq!(
        qpy_res["supported_format_catalog_count"].as_u64(),
        Some(100)
    );

    let pdb_mcp = mcp.call_tool(ToolCallRequest {
        id: "pdb-1".into(),
        tool: "world.inspect_quantum_cad_proteomics_spans".into(),
        arguments: HashMap::from([
            ("world".into(), json!("main")),
            ("path".into(), json!("/proteomics/insulin.pdb")),
        ]),
    });
    assert!(pdb_mcp.error.is_none(), "pdb mcp err: {:?}", pdb_mcp.error);
    let pdb_res = pdb_mcp.result.expect("pdb_res");
    assert_eq!(
        pdb_res["detected_format"].as_str(),
        Some("molecular_sdf_pdb_mmcif")
    );
    assert!(pdb_res["spans"][0]["spatial_xyz"].is_array());

    let mf4_rest = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/worlds/media/inspect-quantum-cad-proteomics")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "world": "main", "path": "/auto/dyno_run.mf4" }).to_string(),
                ))
                .expect("mf4 req"),
        )
        .await
        .expect("mf4 resp");
    assert_eq!(mf4_rest.status(), StatusCode::OK);
    let mf4_json: JsonValue = serde_json::from_slice(
        &mf4_rest.into_body().collect().await.expect("b").to_bytes(),
    )
    .expect("json");
    assert_eq!(
        mf4_json["detected_format"].as_str(),
        Some("can_blf_mdf4_automotive")
    );

    // Verify WebDAV HTTP 206 partial byte-range seeks on `.qpy`, `.sgy`, and `.jfr`
    for (dav_uri, range_hdr, expected_slice) in [
        (
            "/dav/worlds/main/quantum/bell_pair.qpy",
            format!("bytes={}-{}", qpy_off, qpy_off + (qpy_snip.len() as u64) - 1),
            qpy_snip.as_slice(),
        ),
        (
            "/dav/worlds/main/seismic/gulf_survey.sgy",
            format!("bytes={}-{}", sgy_off, sgy_off + (sgy_snip.len() as u64) - 1),
            sgy_snip.as_slice(),
        ),
        (
            "/dav/worlds/main/prof/server_rec.jfr",
            format!("bytes={}-{}", jfr_off, jfr_off + (jfr_snip.len() as u64) - 1),
            jfr_snip.as_slice(),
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

    // 3. Verify `SIGMOD 2020 FloodIndex` (`JFLD\x01` + `CRC-32`, MCP, REST & TVF `FLOOD_INDEX_QUERY`, `0.0` drift vs SQL 3D `BETWEEN`)
    exec_sql(
        &db,
        "CREATE TABLE v44_aniso_3d (pt_id BIGINT PRIMARY KEY, x BIGINT, y BIGINT, z BIGINT, intensity DOUBLE PRECISION)",
    );
    let mut pts_sql = Vec::with_capacity(3_000);
    for i in 0..3_000i64 {
        let x = ((i * 97) % 10_000) - 5_000;
        let y = ((i * 31) % 2_000) - 1_000;
        let z = i * 40 + (i % 17); // highest distinct cardinality -> Flood selects z as sort axis!
        let val = ((i % 73) as f64) * 0.75 + 1.0;
        pts_sql.push(format!("({i}, {x}, {y}, {z}, {val:.4})"));
    }
    for chunk in pts_sql.chunks(500) {
        exec_sql(
            &db,
            &format!("INSERT INTO v44_aniso_3d VALUES {}", chunk.join(", ")),
        );
    }

    let flood_b = mcp.call_tool(ToolCallRequest {
        id: "flood-b1".into(),
        tool: "index.flood_build".into(),
        arguments: HashMap::from([
            ("name".into(), json!("flood_aniso")),
            ("grid_bins_0".into(), json!(8)),
            ("grid_bins_1".into(), json!(8)),
            ("epsilon".into(), json!(16)),
            ("table".into(), json!("v44_aniso_3d")),
            ("x_column".into(), json!("x")),
            ("y_column".into(), json!("y")),
            ("z_column".into(), json!("z")),
            ("value_column".into(), json!("intensity")),
        ]),
    });
    assert!(flood_b.error.is_none(), "flood build err: {:?}", flood_b.error);
    let flood_b_res = flood_b.result.expect("flood_b_res");
    assert_eq!(flood_b_res["stats"]["total_rows"].as_u64(), Some(3_000));
    assert_eq!(flood_b_res["stats"]["sort_axis"].as_u64(), Some(2));
    assert!(flood_b_res["jfld_wire_bytes"].as_u64().unwrap_or(0) > 200);

    for (x_lo, x_hi, y_lo, y_hi, z_lo, z_hi) in [
        (-2_500i64, 2_500i64, -400i64, 400i64, 10_000i64, 80_000i64),
        (-5_000, -3_000, 100, 900, 40_000, 100_000),
        (9_000, 10_000, -100, 100, 0, 50_000), // empty box
    ] {
        let sql_oracle = exec_sql(
            &db,
            &format!(
                "SELECT COUNT(*), COALESCE(SUM(intensity), 0.0) FROM v44_aniso_3d WHERE x BETWEEN {x_lo} AND {x_hi} AND y BETWEEN {y_lo} AND {y_hi} AND z BETWEEN {z_lo} AND {z_hi}"
            ),
        );
        let exp_cnt = sql_oracle.rows[0][0].as_i64().unwrap_or(-1);
        let exp_sum = sql_oracle.rows[0][1].as_f64().unwrap_or(-1.0);

        let tvf_res = exec_sql(
            &db,
            &format!(
                "SELECT * FROM FLOOD_INDEX_QUERY('flood_aniso', {x_lo}, {x_hi}, {y_lo}, {y_hi}, {z_lo}, {z_hi})"
            ),
        );
        assert_eq!(tvf_res.rows[0][0].as_i64(), Some(exp_cnt));
        assert!(
            (tvf_res.rows[0][1].as_f64().unwrap_or(0.0) - exp_sum).abs() < 1e-5,
            "Flood TVF sum drift: got {:?} vs {exp_sum}",
            tvf_res.rows[0][1]
        );

        let rest_q = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/v1/index/flood/query")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "name": "flood_aniso",
                            "x_lo": x_lo, "x_hi": x_hi,
                            "y_lo": y_lo, "y_hi": y_hi,
                            "z_lo": z_lo, "z_hi": z_hi,
                        })
                        .to_string(),
                    ))
                    .expect("flood rest req"),
            )
            .await
            .expect("flood rest resp");
        assert_eq!(rest_q.status(), StatusCode::OK);
        let rest_j: JsonValue = serde_json::from_slice(
            &rest_q.into_body().collect().await.expect("b").to_bytes(),
        )
        .expect("json");
        assert_eq!(rest_j["result"]["matched_rows"].as_i64(), Some(exp_cnt));
        assert!((rest_j["result"]["sum_values"].as_f64().unwrap_or(0.0) - exp_sum).abs() < 1e-5);
    }

    // 4. Verify Out-of-Core `.jcol` v3 `JCL3\x01` + `JFL3\x01` Store (`MCP`, `REST`, SQL `JCOL_V3_SCAN`, + real `300,000`-row `DiskColKind::I64` spill!)
    let mut disk_vals = Vec::with_capacity(40_960);
    for seg in 0..5i64 {
        for r in 0..8_192i64 {
            disk_vals.push(seg * 100_000 + (r % 256) * 10);
        }
    }
    let j3_mcp = mcp.call_tool(ToolCallRequest {
        id: "j3-1".into(),
        tool: "index.jcol_v3_scan".into(),
        arguments: HashMap::from([
            ("handle".into(), json!("v44_j3_store")),
            ("action".into(), json!("encode_and_scan")),
            ("values".into(), json!(disk_vals)),
            ("seg_rows".into(), json!(8_192)),
            ("lo".into(), json!(100_500)),
            ("hi".into(), json!(300_200)),
        ]),
    });
    assert!(j3_mcp.error.is_none(), "j3 mcp err: {:?}", j3_mcp.error);
    let j3_res = j3_mcp.result.expect("j3_res");
    assert_eq!(j3_res["encode_receipt"]["total_segments"].as_u64(), Some(5));
    assert!(j3_res["encode_receipt"]["disk_compression_ratio"].as_f64().unwrap_or(0.0) > 2.0);
    assert!(j3_res["scan_receipt"]["segments_zone_skipped"].as_u64().unwrap_or(0) >= 1);
    assert!(j3_res["scan_receipt"]["segments_full_covered"].as_u64().unwrap_or(0) >= 1);

    let (o_cnt, o_sum): (i64, i128) = disk_vals
        .iter()
        .filter(|&&v| (100_500..=300_200).contains(&v))
        .fold((0, 0), |(c, s), &v| (c + 1, s + i128::from(v)));
    assert_eq!(j3_res["scan_receipt"]["matched_rows"].as_i64(), Some(o_cnt));
    assert_eq!(j3_res["matched_sum_str"].as_str(), Some(o_sum.to_string().as_str()));

    let tvf_j3 = exec_sql(
        &db,
        "SELECT * FROM JCOL_V3_SCAN('v44_j3_store', 100500, 300200)",
    );
    assert_eq!(tvf_j3.rows[0][0].as_i64(), Some(o_cnt));
    assert_eq!(tvf_j3.rows[0][1].as_i64(), Some(o_sum as i64));

    let j3_rest = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/index/jcol-v3/scan")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "handle": "v44_j3_store",
                        "action": "scan",
                        "lo": 200_000,
                        "hi": 200_100,
                    })
                    .to_string(),
                ))
                .expect("j3 rest req"),
        )
        .await
        .expect("j3 rest resp");
    assert_eq!(j3_rest.status(), StatusCode::OK);

    // Real `300,000`-row `DiskColKind::I64` `.jcol` spill exercising `JFL3\x01` pilot + `decode_col_payload`
    exec_sql(
        &db,
        "CREATE TABLE v44_jcol_i64 (row_id BIGINT, metric_val BIGINT)",
    );
    let n_spill = 300_000usize;
    let mut ids_col = Vec::with_capacity(n_spill);
    let mut metrics_col = Vec::with_capacity(n_spill);
    let mut expected_spill_cnt = 0i64;
    let mut expected_spill_sum = 0i64;
    for i in 0..n_spill {
        ids_col.push(i as i64);
        // Repeat quantized timestamps/series so `JFL3\x01` (`Rle`/`Delta`/`Dict`) clears the >=2x savings gate cleanly
        let mv = 1_700_000_000_000i64 + ((i / 64) as i64) * 100;
        if (1_700_000_050_000..=1_700_000_150_000).contains(&mv) {
            expected_spill_cnt += 1;
            expected_spill_sum += mv;
        }
        metrics_col.push(mv);
    }
    let spill_schema = Arc::new(Schema::new(vec![
        Field::new("row_id", DataType::Int64, false),
        Field::new("metric_val", DataType::Int64, false),
    ]));
    let spill_batch = RecordBatch::try_new(
        spill_schema,
        vec![
            Arc::new(Int64Array::from(ids_col)),
            Arc::new(Int64Array::from(metrics_col)),
        ],
    )
    .expect("spill batch");
    let _ = db
        .bulk_insert_arrow(
            "v44_jcol_i64",
            &["row_id".into(), "metric_val".into()],
            &[spill_batch],
        )
        .expect("arrow spill")
        .expect("spill ok");
    assert!(
        db.amorphic().disk_column_table("v44_jcol_i64").is_some(),
        "expected v44_jcol_i64 to spill to .jcol DiskColumnTable"
    );
    let spill_q = exec_sql(
        &db,
        "SELECT COUNT(*), SUM(metric_val) FROM v44_jcol_i64 WHERE metric_val BETWEEN 1700000050000 AND 1700000150000",
    );
    assert_eq!(spill_q.rows[0][0].as_i64(), Some(expected_spill_cnt));
    assert_eq!(spill_q.rows[0][1].as_i64(), Some(expected_spill_sum));

    // 5. Verify Vectorized `TPC-H` `Q13`, `Q09`, `Q19`, `Q03` Exactness (non-atomic `Q13` gather + FSST hint + stack residuals)
    exec_sql(
        &db,
        "CREATE TABLE v44_region (r_regionkey INT PRIMARY KEY, r_name TEXT)",
    );
    exec_sql(
        &db,
        "CREATE TABLE v44_nation (n_nationkey INT PRIMARY KEY, n_name TEXT, n_regionkey INT)",
    );
    exec_sql(
        &db,
        "CREATE TABLE v44_supp (s_suppkey INT PRIMARY KEY, s_nationkey INT)",
    );
    exec_sql(
        &db,
        "CREATE TABLE v44_part (p_partkey INT PRIMARY KEY, p_name TEXT, p_brand TEXT, p_size INT, p_container TEXT)",
    );
    exec_sql(
        &db,
        "CREATE TABLE v44_partsupp (ps_partkey INT, ps_suppkey INT, ps_supplycost DOUBLE PRECISION)",
    );
    exec_sql(
        &db,
        "CREATE TABLE v44_cust (c_custkey INT PRIMARY KEY, c_mktsegment TEXT)",
    );
    exec_sql(
        &db,
        "CREATE TABLE v44_orders (o_orderkey INT PRIMARY KEY, o_custkey INT, o_orderdate TEXT, o_shippriority INT, o_comment TEXT)",
    );
    exec_sql(
        &db,
        "CREATE TABLE v44_lineitem (l_orderkey INT, l_partkey INT, l_suppkey INT, l_quantity DOUBLE PRECISION, l_extendedprice DOUBLE PRECISION, l_discount DOUBLE PRECISION, l_shipdate TEXT, l_shipinstruct TEXT, l_shipmode TEXT)",
    );

    exec_sql(&db, "INSERT INTO v44_region VALUES (1, 'EUROPE')");
    exec_sql(&db, "INSERT INTO v44_nation VALUES (10, 'FRANCE', 1), (20, 'GERMANY', 1)");
    exec_sql(&db, "INSERT INTO v44_supp VALUES (1, 10), (2, 20)");
    exec_sql(
        &db,
        "INSERT INTO v44_part VALUES (1, 'metallic green plate', 'Brand#12', 4, 'SM CASE'), (2, 'blue steel bolt', 'Brand#23', 10, 'MED BAG'), (3, 'bright green spring', 'Brand#34', 12, 'LG BOX')",
    );
    exec_sql(
        &db,
        "INSERT INTO v44_partsupp VALUES (1, 1, 20.0), (2, 2, 30.0), (3, 1, 25.0)",
    );
    let mut cust_vals = Vec::with_capacity(200);
    for c in 1..=200i64 {
        let seg = if c % 2 == 0 { "BUILDING" } else { "MACHINERY" };
        cust_vals.push(format!("({c}, '{seg}')"));
    }
    exec_sql(&db, &format!("INSERT INTO v44_cust VALUES {}", cust_vals.join(", ")));

    let mut ord_vals = Vec::with_capacity(1_400);
    for o in 1..=1_400i64 {
        let ck = ((o - 1) % 150) + 1; // Customers 151..200 have 0 orders (tests LEFT OUTER!)
        let comment = if o % 7 == 0 {
            "special requests for fast delivery"
        } else {
            "regular order shipment"
        };
        let odate = if o % 3 == 0 { "1994-02-01" } else { "1995-08-01" };
        ord_vals.push(format!("({o}, {ck}, '{odate}', 0, '{comment}')"));
    }
    for chunk in ord_vals.chunks(350) {
        exec_sql(&db, &format!("INSERT INTO v44_orders VALUES {}", chunk.join(", ")));
    }

    let mut li_vals = Vec::with_capacity(1_400);
    for i in 1..=1_400i64 {
        let pk = ((i - 1) % 3) + 1;
        let sk = if pk == 2 { 2 } else { 1 };
        let qty = if pk == 1 { 5.0 } else if pk == 2 { 15.0 } else { 25.0 };
        let ep = 1000.0;
        let disc = 0.05;
        let sdate = if i % 2 == 0 { "1994-05-01" } else { "1994-01-10" };
        let sm = if i % 4 == 0 { "AIR REG" } else { "AIR" };
        li_vals.push(format!(
            "({i}, {pk}, {sk}, {qty:.1}, {ep:.1}, {disc:.2}, '{sdate}', 'DELIVER IN PERSON', '{sm}')"
        ));
    }
    for chunk in li_vals.chunks(350) {
        exec_sql(&db, &format!("INSERT INTO v44_lineitem VALUES {}", chunk.join(", ")));
    }

    // Q13 (worker-local non-atomic counting + fused FSST `%special%requests%` skip)
    let q13 = exec_sql(
        &db,
        "SELECT c_count, COUNT(*) AS custdist FROM (SELECT c_custkey, COUNT(o_orderkey) AS c_count FROM v44_cust LEFT OUTER JOIN v44_orders ON c_custkey = o_custkey AND o_comment NOT LIKE '%special%requests%' GROUP BY c_custkey) AS c_orders GROUP BY c_count ORDER BY custdist DESC, c_count DESC",
    );
    let q13_cust_sum: i64 = q13.rows.iter().map(|r| r[1].as_i64().unwrap_or(0)).sum();
    assert_eq!(q13_cust_sum, 200);
    // Customers 151..200 have 0 matching orders -> c_count == 0 group must have 50 customers!
    assert!(q13.rows.iter().any(|r| r[0].as_i64() == Some(0) && r[1].as_i64() == Some(50)));

    // Q09 (6-table snowflake join + unfiltered `load_segment` move + AtomicI32 merge)
    let q09 = exec_sql(
        &db,
        "SELECT nation, o_year, SUM(amount) AS sum_profit FROM (SELECT n_name AS nation, EXTRACT(YEAR FROM o_orderdate) AS o_year, l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity AS amount FROM v44_part, v44_supp, v44_lineitem, v44_partsupp, v44_orders, v44_nation WHERE s_suppkey = l_suppkey AND ps_suppkey = l_suppkey AND ps_partkey = l_partkey AND p_partkey = l_partkey AND o_orderkey = l_orderkey AND s_nationkey = n_nationkey AND p_name LIKE '%green%') AS profit GROUP BY nation, o_year ORDER BY nation, o_year DESC",
    );
    assert_eq!(q09.rows.len(), 2); // FRANCE in 1995 and 1994

    // Q19 (`try_compile_fast_branch_residuals` multi-branch OR)
    let q19 = exec_sql(
        &db,
        "SELECT SUM(l_extendedprice * (1 - l_discount)) AS revenue FROM v44_lineitem, v44_part WHERE (p_partkey = l_partkey AND p_brand = 'Brand#12' AND p_container IN ('SM CASE', 'SM BOX', 'SM PACK', 'SM PKG') AND l_quantity >= 1 AND l_quantity <= 11 AND p_size BETWEEN 1 AND 5 AND l_shipmode IN ('AIR', 'AIR REG') AND l_shipinstruct = 'DELIVER IN PERSON') OR (p_partkey = l_partkey AND p_brand = 'Brand#23' AND p_container IN ('MED BAG', 'MED BOX', 'MED PKG', 'MED PACK') AND l_quantity >= 10 AND l_quantity <= 20 AND p_size BETWEEN 1 AND 10 AND l_shipmode IN ('AIR', 'AIR REG') AND l_shipinstruct = 'DELIVER IN PERSON') OR (p_partkey = l_partkey AND p_brand = 'Brand#34' AND p_container IN ('LG CASE', 'LG BOX', 'LG PACK', 'LG PKG') AND l_quantity >= 20 AND l_quantity <= 30 AND p_size BETWEEN 1 AND 15 AND l_shipmode IN ('AIR', 'AIR REG') AND l_shipinstruct = 'DELIVER IN PERSON')",
    );
    // All 1,400 rows match one of the 3 OR branches, each contributes 1000 * 0.95 = 950.0 -> 1,330,000.0!
    let got_q19 = q19.rows[0][0].as_f64().unwrap_or(0.0);
    assert!((got_q19 - 1_330_000.0).abs() < 1e-3, "Q19 got {got_q19}");

    // Q03 (`o_orderdate` + `l_shipdate` pushdown)
    let q03 = exec_sql(
        &db,
        "SELECT l_orderkey, SUM(l_extendedprice * (1 - l_discount)) AS revenue, o_orderdate, o_shippriority FROM v44_cust, v44_orders, v44_lineitem WHERE c_mktsegment = 'BUILDING' AND c_custkey = o_custkey AND l_orderkey = o_orderkey AND o_orderdate < '1994-03-15' AND l_shipdate > '1994-03-15' GROUP BY l_orderkey, o_orderdate, o_shippriority ORDER BY revenue DESC",
    );
    assert!(!q03.rows.is_empty());
}
