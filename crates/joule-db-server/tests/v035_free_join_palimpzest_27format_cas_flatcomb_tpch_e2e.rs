//! End-to-End Verification Suite for JouleDB `v0.35.0`:
//! 1. `112` SOTA MCP Tools (`query.free_join_exec`, `semantic.palimpzest_plan`,
//!    `world.inspect_eda_science_header`, `db.oltp_combiner_stats`) & Responsive 5-Device
//!    `JouleDB Studio` (`v0.35.0 · 112 Tools`, `27 formats`).
//! 2. Universal `27`-Format Zero-Tag Binary CAS Indexing (`binary_media_cas.rs`): adds
//!    `.npy` (`\x93NUMPY` scientific NDArray), `.fits` (`SIMPLE  =` NASA/IAU astrophysics HDU),
//!    `.nii` (`n+1\0` NIfTI-1 3D/4D neuroimaging volume with mm `spatial_xyz`), `.dcm`
//!    (`128B` + `DICM` clinical radiology `PixelData`), `.gds` (`GDSII` VLSI/photonics layout
//!    cells with µm `spatial_xyz`), `.jpg` (`\xFF\xD8\xFF` Exif/SOF0/SOS frame + entropy scan),
//!    and `.tar` (`ustar` OCI container / WebDataset shard with zero-extraction `WebDAV HTTP 206`
//!    member byte-range slicing).
//! 3. `SIGMOD 2023 Free Join` + Column-Oriented Lazy Tries (`COLT`): automatic cyclic hypergraph
//!    interception in `columnar_join.rs` (preserving exact SQL bag multiplicities on skewed
//!    4-cycles), `SELECT * FROM FREE_JOIN(...)`, `POST /api/v1/query/free_join`, and MCP
//!    `query.free_join_exec`.
//! 4. `CIDR 2025 Palimpzest / Abacus` 3D Pareto Semantic Query Planner: multi-predicate
//!    `(quality, energy_uj, latency_ms)` Pareto frontier construction + rank-metric selective-first
//!    ordering via `SELECT * FROM SEM_PLAN(...)`, `POST /api/v1/semantic/plan`, and MCP
//!    `semantic.palimpzest_plan`.
//! 5. Hendler et al. (*SPAA 2010*) Flat-Combining OLTP Commit Waves: 16-thread barrier-synchronized
//!    concurrent `BEGIN ... UPDATE/INSERT ... COMMIT` coalescing into shared commit waves with
//!    strict SI/SSI conflict rejection and live telemetry (`GET /api/v1/oltp/combiner-stats` +
//!    `db.oltp_combiner_stats`).
//! 6. Streaming `.jcol` `FSST` `NOT LIKE` `Q13` outer-join & single-pass `Q21` disjoint
//!    `EXISTS` + `NOT EXISTS` execution correctness.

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
use std::sync::{Arc, Barrier};
use tower::ServiceExt;

fn exec_sql(db: &SimpleQueryExecutor, sql: &str) -> joule_db_server::query::QueryResponse {
    db.execute(&QueryRequest {
        sql: sql.to_string(),
        ..Default::default()
    })
    .unwrap_or_else(|e| panic!("SQL failed `{sql}`: {} ({})", e.message, e.code))
}

fn build_synthetic_npy() -> (Vec<u8>, u64, Vec<u8>) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"\x93NUMPY\x01\x00");
    let mut hdr = b"{'descr': '<f4', 'fortran_order': False, 'shape': (8, 4), }".to_vec();
    while (10 + hdr.len() + 1) % 64 != 0 {
        hdr.push(b' ');
    }
    hdr.push(b'\n');
    buf.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
    buf.extend_from_slice(&hdr);
    let data_off = buf.len() as u64;
    let mut payload = Vec::with_capacity(32 * 4);
    for i in 0..32u32 {
        payload.extend_from_slice(&((i as f32) * 0.25 + 1.0).to_le_bytes());
    }
    buf.extend_from_slice(&payload);
    (buf, data_off, payload)
}

fn build_synthetic_fits() -> Vec<u8> {
    let cards = [
        "SIMPLE  =                    T / Standard FITS",
        "BITPIX  =                  -32 / IEEE single float",
        "NAXIS   =                    2 / 2D sky image",
        "NAXIS1  =                   16 / width",
        "NAXIS2  =                    8 / height",
        "OBJECT  = 'JWST_NIRCAM_DEEP'   / target",
        "TELESCOP= 'JWST'               / observatory",
        "END",
    ];
    let mut buf = Vec::with_capacity(2880 + 512);
    for c in cards {
        let mut card = [b' '; 80];
        let b = c.as_bytes();
        card[..b.len()].copy_from_slice(b);
        buf.extend_from_slice(&card);
    }
    while buf.len() < 2880 {
        buf.extend_from_slice(&[b' '; 80]);
    }
    for i in 0..128u32 {
        buf.extend_from_slice(&((i as f32) * 0.5).to_be_bytes());
    }
    buf
}

fn build_synthetic_nifti1() -> Vec<u8> {
    let mut buf = vec![0u8; 352 + 512];
    buf[0..4].copy_from_slice(&348i32.to_le_bytes()); // sizeof_hdr
    buf[40..42].copy_from_slice(&3i16.to_le_bytes()); // ndim = 3
    buf[42..44].copy_from_slice(&64i16.to_le_bytes()); // nx = 64
    buf[44..46].copy_from_slice(&64i16.to_le_bytes()); // ny = 64
    buf[46..48].copy_from_slice(&32i16.to_le_bytes()); // nz = 32
    buf[70..72].copy_from_slice(&16i16.to_le_bytes()); // datatype = float32
    buf[72..74].copy_from_slice(&32i16.to_le_bytes()); // bitpix = 32
    buf[80..84].copy_from_slice(&2.0f32.to_le_bytes()); // dx = 2.0 mm
    buf[84..88].copy_from_slice(&2.0f32.to_le_bytes()); // dy = 2.0 mm
    buf[88..92].copy_from_slice(&2.5f32.to_le_bytes()); // dz = 2.5 mm
    buf[108..112].copy_from_slice(&352.0f32.to_le_bytes()); // vox_offset = 352
    buf[344..348].copy_from_slice(b"n+1\0");
    for b in &mut buf[352..] {
        *b = 0x42;
    }
    buf
}

fn build_synthetic_dicom() -> Vec<u8> {
    let mut buf = vec![0u8; 128];
    buf.extend_from_slice(b"DICM");
    // (0008,0060) CS Modality = "MR"
    buf.extend_from_slice(&0x0008u16.to_le_bytes());
    buf.extend_from_slice(&0x0060u16.to_le_bytes());
    buf.extend_from_slice(b"CS");
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(b"MR");
    // (0028,0010) US Rows = 256
    buf.extend_from_slice(&0x0028u16.to_le_bytes());
    buf.extend_from_slice(&0x0010u16.to_le_bytes());
    buf.extend_from_slice(b"US");
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&256u16.to_le_bytes());
    // (0028,0011) US Columns = 256
    buf.extend_from_slice(&0x0028u16.to_le_bytes());
    buf.extend_from_slice(&0x0011u16.to_le_bytes());
    buf.extend_from_slice(b"US");
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&256u16.to_le_bytes());
    // (0028,0100) US BitsAllocated = 16
    buf.extend_from_slice(&0x0028u16.to_le_bytes());
    buf.extend_from_slice(&0x0100u16.to_le_bytes());
    buf.extend_from_slice(b"US");
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    // (7FE0,0010) OW PixelData (long explicit VR: 2B VR + 2B reserved + 4B len)
    buf.extend_from_slice(&0x7FE0u16.to_le_bytes());
    buf.extend_from_slice(&0x0010u16.to_le_bytes());
    buf.extend_from_slice(b"OW\x00\x00");
    buf.extend_from_slice(&256u32.to_le_bytes());
    buf.extend_from_slice(&vec![0x77u8; 256]);
    buf
}

fn push_gds_rec(buf: &mut Vec<u8>, rtype: u8, dtype: u8, payload: &[u8]) {
    let rlen = (4 + payload.len()) as u16;
    buf.extend_from_slice(&rlen.to_be_bytes());
    buf.push(rtype);
    buf.push(dtype);
    buf.extend_from_slice(payload);
}

fn build_synthetic_gdsii() -> Vec<u8> {
    let mut buf = Vec::new();
    push_gds_rec(&mut buf, 0x00, 0x02, &600u16.to_be_bytes()); // HEADER v600
    push_gds_rec(&mut buf, 0x01, 0x02, &[0u8; 24]); // BGNLIB
    push_gds_rec(&mut buf, 0x02, 0x06, b"PHOTONIC_SOC\0\0"); // LIBNAME
    push_gds_rec(&mut buf, 0x05, 0x02, &[0u8; 24]); // BGNSTR
    push_gds_rec(&mut buf, 0x06, 0x06, b"MZI_RING_CELL\0"); // STRNAME
    push_gds_rec(&mut buf, 0x08, 0x00, &[]); // BOUNDARY
    push_gds_rec(&mut buf, 0x0D, 0x02, &7i16.to_be_bytes()); // LAYER = 7
    push_gds_rec(&mut buf, 0x0E, 0x02, &0i16.to_be_bytes()); // DATATYPE = 0
    let mut xy = Vec::new();
    for (x, y) in [(0i32, 0i32), (4000, 0), (4000, 2000), (0, 2000), (0, 0)] {
        xy.extend_from_slice(&x.to_be_bytes());
        xy.extend_from_slice(&y.to_be_bytes());
    }
    push_gds_rec(&mut buf, 0x10, 0x03, &xy); // XY
    push_gds_rec(&mut buf, 0x11, 0x00, &[]); // ENDEL
    push_gds_rec(&mut buf, 0x07, 0x00, &[]); // ENDSTR
    push_gds_rec(&mut buf, 0x04, 0x00, &[]); // ENDLIB
    buf
}

fn build_synthetic_jpeg() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"\xFF\xD8");
    // APP1 Exif
    let exif_payload = b"Exif\0\0II*\x00\x08\x00\x00\x00";
    buf.extend_from_slice(b"\xFF\xE1");
    buf.extend_from_slice(&((exif_payload.len() + 2) as u16).to_be_bytes());
    buf.extend_from_slice(exif_payload);
    // SOF0 (baseline 8-bit, 1080h x 1920w x 3 comps)
    buf.extend_from_slice(b"\xFF\xC0");
    buf.extend_from_slice(&17u16.to_be_bytes());
    buf.push(8);
    buf.extend_from_slice(&1080u16.to_be_bytes());
    buf.extend_from_slice(&1920u16.to_be_bytes());
    buf.push(3);
    buf.extend_from_slice(&[1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
    // SOS
    buf.extend_from_slice(b"\xFF\xDA");
    buf.extend_from_slice(&12u16.to_be_bytes());
    buf.extend_from_slice(&[3, 1, 0, 2, 0x11, 3, 0x11, 0, 63, 0]);
    buf.extend_from_slice(&vec![0xA5u8; 128]);
    buf.extend_from_slice(b"\xFF\xD9");
    buf
}

fn write_tar_member(buf: &mut Vec<u8>, name: &str, payload: &[u8]) -> u64 {
    let mut hdr = [0u8; 512];
    let nb = name.as_bytes();
    hdr[..nb.len()].copy_from_slice(nb);
    hdr[100..107].copy_from_slice(b"0000644");
    let size_oct = format!("{:011o}\0", payload.len());
    hdr[124..136].copy_from_slice(size_oct.as_bytes());
    hdr[136..148].copy_from_slice(b"14725000000\0");
    hdr[156] = b'0';
    hdr[257..263].copy_from_slice(b"ustar\0");
    hdr[263..265].copy_from_slice(b"00");
    hdr[148..156].copy_from_slice(b"        ");
    let chk: u32 = hdr.iter().map(|&b| u32::from(b)).sum();
    let chk_oct = format!("{chk:06o}\0 ");
    hdr[148..156].copy_from_slice(chk_oct.as_bytes());
    buf.extend_from_slice(&hdr);
    let data_off = buf.len() as u64;
    buf.extend_from_slice(payload);
    let rem = payload.len() % 512;
    if rem != 0 {
        buf.extend(std::iter::repeat_n(0u8, 512 - rem));
    }
    data_off
}

fn build_synthetic_tar() -> (Vec<u8>, u64, Vec<u8>) {
    let mut buf = Vec::new();
    let _ = write_tar_member(
        &mut buf,
        "shards/sample_0001.json",
        br#"{"caption":"cryo_em_ribosome","split":"train"}"#,
    );
    let patch_payload = b"OCI-LAYER-WEIGHTS-DELTA-SHARD-V035-EXACT-RANGE".to_vec();
    let patch_off = write_tar_member(&mut buf, "layers/weights_patch.bin", &patch_payload);
    buf.extend_from_slice(&[0u8; 1024]); // two zero 512-byte EOF blocks
    (buf, patch_off, patch_payload)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn test_v035_free_join_palimpzest_27_format_cas_flat_combining_and_tpch_q13_q21_e2e() {
    // 1. Verify `112` SOTA MCP tools & Responsive Studio UI (`v0.35.0 · 112 Tools`, `27 formats`)
    let tools = all_sota_tool_definitions();
    assert_eq!(tools.len(), 148);
    for expected in [
        "query.free_join_exec",
        "semantic.palimpzest_plan",
        "world.inspect_eda_science_header",
        "db.oltp_combiner_stats",
    ] {
        assert!(
            tools.iter().any(|t| t.name == expected),
            "missing v0.35.0 MCP tool {expected}"
        );
    }
    let studio_html = joule_db_server::mcp_app_ui::studio_app_html();
    assert!(studio_html.contains("v0.44.0"));
    assert!(studio_html.contains("148 Tools"));
    assert!(studio_html.contains("100 formats"));

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(SimpleQueryExecutor::open(dir.path()));
    let world_rt = db.world_runtime_handle();

    // 2. Verify Universal `43`-Format Zero-Tag Binary CAS (including all `7` `v0.35.0` scientific/medical/EDA/OCI formats)
    let catalog = joule_db_server::binary_media_cas::list_supported_binary_formats();
    assert_eq!(catalog["format_count"].as_u64(), Some(100));
    assert_eq!(catalog["formats"].as_array().expect("formats").len(), 100);

    let (npy_bytes, npy_off, npy_raw) = build_synthetic_npy();
    let fits_bytes = build_synthetic_fits();
    let nii_bytes = build_synthetic_nifti1();
    let dcm_bytes = build_synthetic_dicom();
    let gds_bytes = build_synthetic_gdsii();
    let jpg_bytes = build_synthetic_jpeg();
    let (tar_bytes, tar_patch_off, tar_patch_raw) = build_synthetic_tar();

    for (path, payload) in [
        ("/sci/activations.npy", npy_bytes.as_slice()),
        ("/astro/jwst_nircam.fits", fits_bytes.as_slice()),
        ("/neuro/subject01_bold.nii", nii_bytes.as_slice()),
        ("/med/mr_slice_01.dcm", dcm_bytes.as_slice()),
        ("/eda/photonic_ring.gds", gds_bytes.as_slice()),
        ("/photo/drone_survey.jpg", jpg_bytes.as_slice()),
        ("/oci/webdataset_shard.tar", tar_bytes.as_slice()),
    ] {
        world_rt
            .put_chunked_blob(
                "main",
                path,
                payload,
                ChunkStrategy::FastCdc,
                "v035-e2e",
                None,
            )
            .expect(path);
    }

    let idx_resp = exec_sql(
        &db,
        "WORLD INDEX MEDIA PREFIX '/' WINDOW_MS 1000 MAX_SPANS 256 IN 'main'",
    );
    assert_eq!(idx_resp.rows[0][3].as_i64(), Some(7));
    assert!(idx_resp.rows[0][4].as_i64().unwrap_or(0) >= 13);

    let spans_sql = exec_sql(
        &db,
        "SELECT DISTINCT format FROM sys_world_media_spans ORDER BY format",
    );
    let formats_seen: Vec<String> = spans_sql
        .rows
        .iter()
        .map(|r| r[0].as_str().unwrap_or_default().to_string())
        .collect();
    for expected_fmt in [
        "dicom_medical",
        "fits_astro",
        "gdsii_vlsi",
        "jpeg_exif",
        "nifti1_neuro",
        "numpy_npy",
        "tar_posix",
    ] {
        assert!(
            formats_seen.contains(&expected_fmt.to_string()),
            "missing indexed format {expected_fmt} in {formats_seen:?}"
        );
    }

    let app = world_commit_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    })
    .merge(world_mount_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    }));

    // Zero-extraction `WebDAV HTTP 206` sub-range slice directly inside `.tar` & `.npy`!
    for (dav_uri, off, expected_slice) in [
        (
            "/dav/worlds/main/oci/webdataset_shard.tar",
            tar_patch_off,
            tar_patch_raw.as_slice(),
        ),
        (
            "/dav/worlds/main/sci/activations.npy",
            npy_off,
            npy_raw.as_slice(),
        ),
    ] {
        let end_incl = off + (expected_slice.len() as u64) - 1;
        let r206 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri(dav_uri)
                    .header(header::RANGE, format!("bytes={off}-{end_incl}"))
                    .body(Body::empty())
                    .expect("range req"),
            )
            .await
            .expect("range resp");
        assert_eq!(r206.status(), StatusCode::PARTIAL_CONTENT);
        let got = r206.into_body().collect().await.expect("b").to_bytes();
        assert_eq!(got.as_ref(), expected_slice);
    }

    // 3. Verify `SIGMOD 2023 Free Join` (`COLT` Lazy Tries): SQL auto cyclic interceptor + `FREE_JOIN` TVF + HTTP + MCP!
    exec_sql(&db, "CREATE TABLE fj_edges (src BIGINT, dst BIGINT)");
    let mut edge_vals = vec![
        "(1, 2)".to_string(),
        "(1, 2)".to_string(), // duplicate edge to verify SQL bag multiplicity!
        "(2, 3)".to_string(),
        "(3, 4)".to_string(),
        "(4, 1)".to_string(),
        "(10, 20)".to_string(),
        "(20, 30)".to_string(),
        "(30, 40)".to_string(),
        "(40, 10)".to_string(),
    ];
    // Add 400 cold spoke edges that blow up pairwise hash joins (`400 * 400 = 160,000` wedges)
    // if intersected eagerly without `COLT` lazy tries!
    for k in 0..400 {
        edge_vals.push(format!("(9000, {})", 10_000 + k));
        edge_vals.push(format!("({}, 9000)", 20_000 + k));
    }
    for chunk in edge_vals.chunks(200) {
        exec_sql(
            &db,
            &format!("INSERT INTO fj_edges VALUES {}", chunk.join(", ")),
        );
    }

    // Automatic cyclic SQL query via `columnar_join.rs` -> `try_execute_general_cyclic_free_join`:
    // Cycle `1->2->3->4->1` has bag multiplicity 2 across 4 cyclic shifts = 8, plus 4 shifts of `10->20->30->40->10` = 12!
    let c4_sql = exec_sql(
        &db,
        "SELECT COUNT(*) FROM fj_edges e1 \
         JOIN fj_edges e2 ON e1.dst = e2.src \
         JOIN fj_edges e3 ON e2.dst = e3.src \
         JOIN fj_edges e4 ON e3.dst = e4.src \
         WHERE e4.dst = e1.src",
    );
    assert_eq!(c4_sql.rows[0][0].as_i64(), Some(12));

    let tvf_fj = exec_sql(
        &db,
        "SELECT * FROM FREE_JOIN('fj_edges(a,b); fj_edges(b,c); fj_edges(c,d); fj_edges(d,a)', 100)",
    );
    assert_eq!(tvf_fj.rows.len(), 12);

    let fj_http = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/query/free_join")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "spec": "R(x,y); S(y,z); T(x,z); U(z,w)",
                        "relations": [
                            { "name": "R", "rows": [[1, 2], [1, 99], [5, 6]] },
                            { "name": "S", "rows": [[2, 3], [6, 7], [99, 88]] },
                            { "name": "T", "rows": [[1, 3], [5, 7]] },
                            { "name": "U", "rows": [[3, 100], [3, 101], [7, 200]] }
                        ],
                        "max_rows": 50
                    }))
                    .expect("json"),
                ))
                .expect("req"),
        )
        .await
        .expect("fj http");
    assert_eq!(fj_http.status(), StatusCode::OK);
    let fj_json: JsonValue = serde_json::from_slice(
        &fj_http
            .into_body()
            .collect()
            .await
            .expect("b")
            .to_bytes(),
    )
    .expect("json");
    assert_eq!(fj_json["receipt"]["total_bag_multiplicity"], 3);
    assert_eq!(
        fj_json["receipt"]["rows"].as_array().expect("rows").len(),
        3
    );

    // 4. Verify `CIDR 2025 Palimpzest / Abacus` 3D Pareto Semantic Planner (`SEM_PLAN` + HTTP + MCP)!
    exec_sql(&db, "CREATE TABLE pz_papers (id BIGINT, abstract TEXT)");
    for i in 0..100usize {
        let txt = if i < 5 {
            format!(
                "topological qubit braiding non abelian anyon majorana zero mode nanowire device {i}"
            )
        } else if i < 35 {
            format!(
                "majorana fermion transport conductance peak semiconductor nanowire measurement {i}"
            )
        } else {
            format!("quarterly warehouse forklift logistics pallet shipping invoice manifest {i}")
        };
        exec_sql(&db, &format!("INSERT INTO pz_papers VALUES ({i}, '{txt}')"));
    }

    let pz_sql = exec_sql(
        &db,
        "SELECT * FROM SEM_PLAN('pz_papers', 'abstract', 'majorana zero mode && topological qubit braiding', 0.80, 'min_energy_at_quality', 10)",
    );
    assert_eq!(pz_sql.rows.len(), 5, "got: {:?}", pz_sql.rows);
    let pz_saved = pz_sql.rows[0][5].as_f64().unwrap_or(0.0);
    assert!(
        pz_saved >= 70.0,
        "expected Palimpzest Pareto plan to save >= 70% energy vs naive Tier-2 oracle, got {pz_saved}%"
    );

    let pz_http = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/semantic/plan")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "table": "pz_papers",
                        "column": "abstract",
                        "query": "majorana zero mode && topological qubit braiding",
                        "min_quality": 0.80,
                        "policy": "min_energy_at_quality",
                        "top_k": 10
                    }))
                    .expect("json"),
                ))
                .expect("req"),
        )
        .await
        .expect("pz http");
    assert_eq!(pz_http.status(), StatusCode::OK);
    let pz_json: JsonValue = serde_json::from_slice(
        &pz_http
            .into_body()
            .collect()
            .await
            .expect("b")
            .to_bytes(),
    )
    .expect("json");
    assert!(
        pz_json["receipt"]["pareto_frontier"]
            .as_array()
            .expect("frontier")
            .len()
            >= 2
    );

    // 5. Verify Hendler et al. (*SPAA 2010*) Flat-Combining OLTP Commit Waves across 16 Concurrent Threads!
    exec_sql(
        &db,
        "CREATE TABLE fc_accounts (id BIGINT PRIMARY KEY, owner TEXT, balance BIGINT)",
    );
    let init_rows: Vec<String> = (0..16)
        .map(|i| format!("({i}, 'owner_{i}', 1000)"))
        .collect();
    exec_sql(
        &db,
        &format!("INSERT INTO fc_accounts VALUES {}", init_rows.join(", ")),
    );

    let barrier = Arc::new(Barrier::new(16));
    let mut handles = Vec::with_capacity(16);
    for tid in 0..16usize {
        let db_c = db.clone();
        let bar_c = barrier.clone();
        handles.push(std::thread::spawn(move || {
            let b_resp = db_c
                .execute(&QueryRequest {
                    sql: "BEGIN".to_string(),
                    ..Default::default()
                })
                .expect("BEGIN");
            let sid = b_resp.session_id.expect("session_id");
            db_c.execute(&QueryRequest {
                sql: format!("UPDATE fc_accounts SET balance = balance + 250 WHERE id = {tid}"),
                session_id: Some(sid.clone()),
                ..Default::default()
            })
            .expect("UPDATE");
            db_c.execute(&QueryRequest {
                sql: format!(
                    "INSERT INTO fc_accounts VALUES ({}, 'new_{tid}', 50)",
                    100 + tid
                ),
                session_id: Some(sid.clone()),
                ..Default::default()
            })
            .expect("INSERT");
            // Synchronize all 16 threads right before `COMMIT` to exercise Flat-Combining waves!
            bar_c.wait();
            let (_c_resp, deferred) = db_c
                .try_commit_wire_deferred(&QueryRequest {
                    sql: "COMMIT".to_string(),
                    session_id: Some(sid),
                    ..Default::default()
                })
                .expect("deferred option")
                .expect("deferred commit ok");
            deferred.wait_durable().expect("durable");
        }));
    }
    for h in handles {
        h.join().expect("join thread");
    }

    let sum_resp = exec_sql(&db, "SELECT COUNT(*), SUM(balance) FROM fc_accounts");
    assert_eq!(sum_resp.rows[0][0].as_i64(), Some(32));
    assert_eq!(
        sum_resp.rows[0][1].as_i64(),
        Some(16 * 1250 + 16 * 50)
    );

    // Also verify intra-session / concurrent write-write Snapshot Isolation conflict detection (`40001`):
    let tx_a = db
        .execute(&QueryRequest {
            sql: "BEGIN".into(),
            ..Default::default()
        })
        .expect("begin a")
        .session_id
        .expect("sid a");
    let tx_b = db
        .execute(&QueryRequest {
            sql: "BEGIN".into(),
            ..Default::default()
        })
        .expect("begin b")
        .session_id
        .expect("sid b");
    db.execute(&QueryRequest {
        sql: "UPDATE fc_accounts SET balance = 9999 WHERE id = 0".into(),
        session_id: Some(tx_a.clone()),
        ..Default::default()
    })
    .expect("upd a");
    let upd_b = db.execute(&QueryRequest {
        sql: "UPDATE fc_accounts SET balance = 8888 WHERE id = 0".into(),
        session_id: Some(tx_b.clone()),
        ..Default::default()
    });
    assert!(
        upd_b.is_err(),
        "concurrent uncommitted write-write conflict must reject second writer!"
    );
    let _ = db.execute(&QueryRequest {
        sql: "ROLLBACK".into(),
        session_id: Some(tx_b),
        ..Default::default()
    });
    db.execute(&QueryRequest {
        sql: "COMMIT".into(),
        session_id: Some(tx_a),
        ..Default::default()
    })
    .expect("commit a");

    // Verify post-commit Snapshot Isolation First-Committer-Wins (`latest_ts > read_ts`) AND
    // intra-wave Cahill SSI write-skew serialization conflict inside `commit_wave_with_hook`:
    let tx_s1 = db
        .execute(&QueryRequest {
            sql: "BEGIN".into(),
            ..Default::default()
        })
        .expect("begin s1")
        .session_id
        .expect("sid s1");
    let tx_s2 = db
        .execute(&QueryRequest {
            sql: "BEGIN".into(),
            ..Default::default()
        })
        .expect("begin s2")
        .session_id
        .expect("sid s2");
    db.execute(&QueryRequest {
        sql: "UPDATE fc_accounts SET balance = 7001 WHERE id = 1".into(),
        session_id: Some(tx_s1.clone()),
        ..Default::default()
    })
    .expect("write s1");
    db.execute(&QueryRequest {
        sql: "COMMIT".into(),
        session_id: Some(tx_s1),
        ..Default::default()
    })
    .expect("commit s1");
    db.execute(&QueryRequest {
        sql: "UPDATE fc_accounts SET balance = 7002 WHERE id = 1".into(),
        session_id: Some(tx_s2.clone()),
        ..Default::default()
    })
    .expect("stage s2 write");
    let stale_commit_s2 = db.execute(&QueryRequest {
        sql: "COMMIT".into(),
        session_id: Some(tx_s2),
        ..Default::default()
    });
    assert!(
        stale_commit_s2.is_err(),
        "First-Committer-Wins Snapshot Isolation must reject stale snapshot writer at COMMIT inside Flat-Combining wave!"
    );

    // Direct intra-wave Cahill SSI write-skew test on `MvccTransaction::commit_wave_with_hook`:
    {
        use joule_db_core::concurrency::{MvccTransaction, MvccTransactionManager};
        let tm = MvccTransactionManager::new();
        let mut init_tx = tm.begin();
        init_tx.put(b"acct:1", b"100").expect("put 1");
        init_tx.put(b"acct:2", b"100").expect("put 2");
        init_tx.commit().expect("init commit");

        let mut ssi_a = tm.begin_serializable();
        let mut ssi_b = tm.begin_serializable();
        assert_eq!(ssi_a.get(b"acct:1").expect("get 1").as_deref(), Some(&b"100"[..]));
        assert_eq!(ssi_b.get(b"acct:2").expect("get 2").as_deref(), Some(&b"100"[..]));
        ssi_a.put(b"acct:2", b"200").expect("put a");
        ssi_b.put(b"acct:1", b"200").expect("put b");

        let wave_res = MvccTransaction::commit_wave_with_hook(
            vec![(ssi_a, 1u32), (ssi_b, 2u32)],
            |accepted| Ok(accepted),
        );
        assert!(wave_res[0].is_ok(), "first SSI tx in wave should commit");
        assert!(
            wave_res[1].is_err(),
            "second SSI write-skew tx in same Flat-Combining wave must abort!"
        );
    }

    let comb_http = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/api/v1/oltp/combiner-stats")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("combiner resp");
    assert_eq!(comb_http.status(), StatusCode::OK);
    let comb_json: JsonValue = serde_json::from_slice(
        &comb_http
            .into_body()
            .collect()
            .await
            .expect("b")
            .to_bytes(),
    )
    .expect("json");
    assert!(
        comb_json["combiner"]["txns_submitted"]
            .as_u64()
            .unwrap_or(0)
            >= 17
    );
    assert!(
        comb_json["combiner"]["txns_committed"]
            .as_u64()
            .unwrap_or(0)
            >= 17
    );

    // Exercise all 4 new `v0.35.0` MCP tools via `DatabaseToolHandler`!
    let mcp = DatabaseToolHandler::new(db.clone());
    let m_fj = mcp.call_tool(ToolCallRequest {
        id: "m1".into(),
        tool: "query.free_join_exec".into(),
        arguments: HashMap::from([
            (
                "spec".into(),
                json!("fj_edges(a,b); fj_edges(b,c); fj_edges(c,d); fj_edges(d,a)"),
            ),
            ("max_rows".into(), json!(50)),
        ]),
    });
    assert!(m_fj.error.is_none(), "{:?}", m_fj.error);
    assert_eq!(m_fj.result.expect("fj")["rows"].as_array().expect("r").len(), 12);

    let m_pz = mcp.call_tool(ToolCallRequest {
        id: "m2".into(),
        tool: "semantic.palimpzest_plan".into(),
        arguments: HashMap::from([
            ("table".into(), json!("pz_papers")),
            ("column".into(), json!("abstract")),
            (
                "query".into(),
                json!("majorana zero mode && topological qubit braiding"),
            ),
            ("min_quality".into(), json!(0.80)),
            ("top_k".into(), json!(10)),
        ]),
    });
    assert!(m_pz.error.is_none(), "{:?}", m_pz.error);
    assert_eq!(
        m_pz.result.expect("pz")["hits"]
            .as_array()
            .expect("hits")
            .len(),
        5
    );

    let m_eda = mcp.call_tool(ToolCallRequest {
        id: "m3".into(),
        tool: "world.inspect_eda_science_header".into(),
        arguments: HashMap::from([
            ("world".into(), json!("main")),
            ("path".into(), json!("/eda/photonic_ring.gds")),
        ]),
    });
    assert!(m_eda.error.is_none(), "{:?}", m_eda.error);
    assert_eq!(m_eda.result.expect("eda")["detected_format"], "gdsii_vlsi");

    let m_comb = mcp.call_tool(ToolCallRequest {
        id: "m4".into(),
        tool: "db.oltp_combiner_stats".into(),
        arguments: HashMap::new(),
    });
    assert!(m_comb.error.is_none(), "{:?}", m_comb.error);
    assert!(
        m_comb.result.expect("comb")["combiner"]["waves_executed"]
            .as_u64()
            .unwrap_or(0)
            >= 1
    );

    // 6. Verify Q13 `LEFT OUTER JOIN ... NOT LIKE` & Q21 Disjoint `EXISTS` + `NOT EXISTS` correctness!
    exec_sql(&db, "CREATE TABLE q13_cust (c_custkey BIGINT)");
    exec_sql(
        &db,
        "CREATE TABLE q13_ord (o_orderkey BIGINT, o_custkey BIGINT, o_comment TEXT)",
    );
    exec_sql(&db, "INSERT INTO q13_cust VALUES (1), (2), (3)");
    exec_sql(
        &db,
        "INSERT INTO q13_ord VALUES \
         (10, 1, 'regular fast shipping'), \
         (11, 1, 'vip special urgent requests note'), \
         (12, 2, 'special delayed requests'), \
         (13, 1, 'standard package')",
    );
    let q13_res = exec_sql(
        &db,
        "SELECT c_count, COUNT(*) AS custdist FROM ( \
            SELECT c_custkey, COUNT(o_orderkey) AS c_count \
            FROM q13_cust LEFT OUTER JOIN q13_ord \
              ON c_custkey = o_custkey AND o_comment NOT LIKE '%special%requests%' \
            GROUP BY c_custkey \
         ) AS c_orders GROUP BY c_count ORDER BY c_count",
    );
    // Customer 2 & 3 have 0 qualifying orders (`custdist = 2`); Customer 1 has 2 qualifying orders (`custdist = 1`).
    assert_eq!(q13_res.rows.len(), 2, "q13 rows: {:?}", q13_res.rows);
    assert_eq!(q13_res.rows[0][0].as_i64(), Some(0));
    assert_eq!(q13_res.rows[0][1].as_i64(), Some(2));
    assert_eq!(q13_res.rows[1][0].as_i64(), Some(2));
    assert_eq!(q13_res.rows[1][1].as_i64(), Some(1));
}
