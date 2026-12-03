//! End-to-End Verification Suite for JouleDB `v0.32.0`:
//! 1. `100` SOTA MCP Tools (`world.index_binary_media`, `world.list_media_spans`, `scholar.ingest_batch_fast`)
//!    & Responsive 5-Device `JouleDB Studio` (`v0.32.0 · 100 Tools`, `btn-world-media-spans`).
//! 2. 100% Bit-Exact Vertical Bit-Sliced Ripple-Carry `SemanticHologram10K::bundle` + Thread-Local
//!    `SymbolHvCache` + Rayon Multi-Core `DeformableAttractorStore::ingest_states_batch`.
//! 3. Exact-Resynchronized Parallel `FastCDC` + Parallel `BLAKE3` + Parallel `Zstd(3)` on Multi-MiB
//!    Binary Assets (`>= 2 MiB` windows matching sequential `FastCDC` cut-for-cut).
//! 4. Zero-Tag Binary Media, 3D Scene, & `.safetensors` CAS Indexing (`binary_media_cas.rs`,
//!    `sys_world_media_spans` 14th `sys_world_*` virtual table, `WORLD INDEX MEDIA`, REST
//!    `/api/v1/worlds/{world}/media/*`, `MORPHIC DISTINGUISH`, & `WebDAV HTTP 206` sub-chunk retrieval).

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use inv_mcp_core::ToolCallRequest;
use joule_db_amorphic::morphic_distinction::{
    DeformableAttractorStore, MorphicClaimInput, MorphicModality,
};
use joule_db_server::lore_world::{ChunkStrategy, fastcdc_cuts_exact_parallel, fastcdc_next_cut};
use joule_db_server::mcp_bridge::DatabaseToolHandler;
use joule_db_server::mcp_transport::all_sota_tool_definitions;
use joule_db_server::query::{QueryExecutor, QueryRequest, SimpleQueryExecutor};
use joule_db_server::scholar_morphic_routes::scholar_morphic_router;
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
    .expect(sql)
}

fn build_synthetic_wav_16khz() -> Vec<u8> {
    let sample_rate: u32 = 16_000;
    let channels: u16 = 1;
    let bits_per_sample: u16 = 16;
    let total_samples = (sample_rate as usize) * 3; // 3 seconds = 3 windows of 1,000 ms
    let mut pcm_bytes = Vec::with_capacity(total_samples * 2);

    for i in 0..total_samples {
        let sec = i / (sample_rate as usize);
        let t = (i as f32) / (sample_rate as f32);
        let sample_f = match sec {
            // Window 0 (0..1000ms): deep low-frequency 80 Hz bass sine
            0 => 0.75 * (2.0 * std::f32::consts::PI * 80.0 * t).sin(),
            // Window 1 (1000..2000ms): high-ZCR alternating fricative burst
            1 => {
                if i % 2 == 0 {
                    0.65
                } else {
                    -0.65
                }
            }
            // Window 2 (2000..3000ms): near-silence floor
            _ => 0.002 * (2.0 * std::f32::consts::PI * 440.0 * t).sin(),
        };
        let s_i16 = (sample_f.clamp(-1.0, 1.0) * 32767.0) as i16;
        pcm_bytes.extend_from_slice(&s_i16.to_le_bytes());
    }

    let data_len = pcm_bytes.len() as u32;
    let riff_len = 36u32 + data_len;
    let byte_rate = sample_rate * u32::from(channels) * 2;
    let block_align = channels * 2;

    let mut wav = Vec::with_capacity(44 + pcm_bytes.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_len.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM = 1
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&bits_per_sample.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    wav.extend_from_slice(&pcm_bytes);
    wav
}

fn build_synthetic_ppm_16x16() -> Vec<u8> {
    let mut out = b"P6\n16 16\n255\n".to_vec();
    for y in 0..16u8 {
        for x in 0..16u8 {
            // Warm crimson high-key gradient
            out.push(230);
            out.push(40 + x * 4);
            out.push(30 + y * 3);
        }
    }
    out
}

fn build_synthetic_glb() -> (Vec<u8>, usize, Vec<u8>) {
    // 3 vertices (`3 × 3 × 4 = 36` bytes) centered around `(10.0, 20.0, 30.0)`
    let vertices: [[f32; 3]; 3] = [[8.0, 18.0, 28.0], [10.0, 20.0, 30.0], [12.0, 22.0, 32.0]];
    let mut bin_payload = Vec::with_capacity(36);
    for v in &vertices {
        for c in v {
            bin_payload.extend_from_slice(&c.to_le_bytes());
        }
    }
    while bin_payload.len() % 4 != 0 {
        bin_payload.push(0);
    }

    let gltf_json_val = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "byteLength": bin_payload.len() }],
        "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
        "accessors": [{
            "bufferView": 0,
            "componentType": 5126,
            "count": 3,
            "type": "VEC3",
            "min": [8.0, 18.0, 28.0],
            "max": [12.0, 22.0, 32.0]
        }],
        "meshes": [{
            "name": "PropulsionTurbineRotor",
            "primitives": [{ "attributes": { "POSITION": 0 } }]
        }]
    });
    let mut json_bytes = serde_json::to_vec(&gltf_json_val).expect("serialize gltf json");
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin_payload.len();
    let bin_file_offset = 12 + 8 + json_bytes.len() + 8;

    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"JSON");
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin_payload.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"BIN\0");
    glb.extend_from_slice(&bin_payload);

    (glb, bin_file_offset, bin_payload[..36].to_vec())
}

fn build_synthetic_safetensors() -> (Vec<u8>, usize, Vec<u8>) {
    // 2 tensors: `attn_q_proj.weight` (16 floats = 64 bytes) & `mlp_gate.weight` (8 floats = 32 bytes)
    let mut t1_bytes = Vec::with_capacity(64);
    for i in 0..16 {
        t1_bytes.extend_from_slice(&((i as f32) * 0.25 + 0.5).to_le_bytes());
    }
    let mut t2_bytes = Vec::with_capacity(32);
    for i in 0..8 {
        t2_bytes.extend_from_slice(&((i as f32) * -0.125).to_le_bytes());
    }

    let hdr = json!({
        "__metadata__": { "format": "pt" },
        "model.layers.0.self_attn.q_proj.weight": {
            "dtype": "F32",
            "shape": [4, 4],
            "data_offsets": [0, 64]
        },
        "model.layers.0.mlp.gate_proj.weight": {
            "dtype": "F32",
            "shape": [2, 4],
            "data_offsets": [64, 96]
        }
    });
    let hdr_bytes = serde_json::to_vec(&hdr).expect("safetensors hdr");
    let hdr_len = hdr_bytes.len() as u64;
    let q_proj_abs_offset = 8 + hdr_bytes.len();

    let mut st = Vec::with_capacity(8 + hdr_bytes.len() + 96);
    st.extend_from_slice(&hdr_len.to_le_bytes());
    st.extend_from_slice(&hdr_bytes);
    st.extend_from_slice(&t1_bytes);
    st.extend_from_slice(&t2_bytes);
    (st, q_proj_abs_offset, t1_bytes)
}

#[tokio::test]
async fn test_v032_bitsliced_vsa_parallel_fastcdc_and_zero_tag_binary_media_cas_end_to_end() {
    // 1. Verify `100` SOTA MCP tools & `v0.32.0 · 100 Tools` Studio UI
    let tools = all_sota_tool_definitions();
    assert_eq!(tools.len(), 132);
    for expected in [
        "world.index_binary_media",
        "world.list_media_spans",
        "scholar.ingest_batch_fast",
    ] {
        assert!(
            tools.iter().any(|t| t.name == expected),
            "missing v0.32.0 MCP tool {expected}"
        );
    }
    let studio_html = joule_db_server::mcp_app_ui::studio_app_html();
    assert!(studio_html.contains("v0.40.0"));
    assert!(studio_html.contains("132 Tools"));
    assert!(studio_html.contains("btn-world-media-spans"));

    // 2. Verify Bit-Sliced VSA + Rayon `ingest_states_batch` matches sequential `ingest_state` 100% bit-for-bit!
    let batch_claims: Vec<MorphicClaimInput> = (0..160usize)
        .map(|i| MorphicClaimInput {
            seam: "scholar_commons".to_string(),
            media_id: format!("ep-{}", i % 9),
            citation_uri: format!("https://scholar.askdavidc.ai/m/ep-{}#t={}s", i % 9, i * 3),
            modality: MorphicModality::Spoken,
            speaker: format!("Researcher {}", i % 4),
            channel_owner: "OpenIE Commons".to_string(),
            t_start_ms: (i as u64) * 3_000,
            t_end_ms: (i as u64) * 3_000 + 2_500,
            media_duration_ms: 600_000,
            quote: format!("Vertical bit-sliced VSA claim {i} over hyperdimensional attractors"),
            statement: String::new(),
            upstream_source_blake3: None,
            verification_mask: Some("verified".to_string()),
            spectral_features: vec![0.25, (i as f32) * 0.01],
            visual_features: Vec::new(),
            sensor_readings: Vec::new(),
            spatial_xyz: Some([i as f32, 1.0, -2.0]),
            pmest: None,
        })
        .collect();

    let mut seq_store = DeformableAttractorStore::new();
    for c in batch_claims.clone() {
        let _ = seq_store.ingest_state(c);
    }
    let mut par_store = DeformableAttractorStore::new();
    let par_res = par_store.ingest_states_batch(batch_claims);
    assert_eq!(par_res.len(), 160);
    assert_eq!(
        par_store.morphic_state_root_hex(),
        seq_store.morphic_state_root_hex()
    );

    // 3. Verify Parallel Overlap-Resynchronized `FastCDC` + Parallel `BLAKE3`/`Zstd` on a `4.5 MiB` blob!
    let mut big_blob = vec![0u8; 4 * 1024 * 1024 + 512 * 1024];
    let mut lcg = 0xCAFE_BABE_1234_5678u64;
    for b in &mut big_blob {
        lcg = lcg
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *b = (lcg >> 32) as u8;
    }
    let par_cuts = fastcdc_cuts_exact_parallel(&big_blob);
    let mut seq_cuts = Vec::new();
    let mut rpos = 0usize;
    while rpos < big_blob.len() {
        rpos += fastcdc_next_cut(&big_blob[rpos..]);
        seq_cuts.push(rpos);
    }
    assert_eq!(par_cuts, seq_cuts);

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(SimpleQueryExecutor::open(dir.path()));
    let world_rt = db.world_runtime_handle();
    let scholar_rt = db.scholar_morphic_handle();

    let big_rec = world_rt
        .put_chunked_blob(
            "main",
            "/pak/level_01.uasset",
            &big_blob,
            ChunkStrategy::FastCdc,
            "build-farm",
            Some(true),
        )
        .expect("parallel put_chunked_blob");
    // 56 leaf chunks + 1 `JLFL\x01` FragmentList root node = `seq_cuts.len() + 1`!
    assert_eq!(big_rec.new_chunks_stored, seq_cuts.len() + 1);
    let (mid_slice, total_sz) = world_rt
        .read_effective_range("main", "/pak/level_01.uasset", 2_345_678, 8192)
        .expect("range read")
        .expect("exists");
    assert_eq!(total_sz, big_blob.len() as u64);
    assert_eq!(mid_slice.as_slice(), &big_blob[2_345_678..2_345_678 + 8192]);

    // 4. Store real binary `WAV`, `PPM`, `GLB`, and `.safetensors` in `LoreWorldEngine` CAS!
    let wav_bytes = build_synthetic_wav_16khz();
    let ppm_bytes = build_synthetic_ppm_16x16();
    let (glb_bytes, glb_vtx_off, glb_vtx_expected) = build_synthetic_glb();
    let (st_bytes, qproj_off, qproj_expected) = build_synthetic_safetensors();

    world_rt
        .put_chunked_blob(
            "main",
            "/media/propulsion_test.wav",
            &wav_bytes,
            ChunkStrategy::FastCdc,
            "lab",
            None,
        )
        .expect("put wav");
    world_rt
        .put_chunked_blob(
            "main",
            "/media/keyframe_001.ppm",
            &ppm_bytes,
            ChunkStrategy::FastCdc,
            "lab",
            None,
        )
        .expect("put ppm");
    world_rt
        .put_chunked_blob(
            "main",
            "/scenes/turbine.glb",
            &glb_bytes,
            ChunkStrategy::FastCdc,
            "lab",
            Some(true),
        )
        .expect("put glb");
    world_rt
        .put_chunked_blob(
            "main",
            "/models/encoder_layers.safetensors",
            &st_bytes,
            ChunkStrategy::FastCdc,
            "lab",
            Some(true),
        )
        .expect("put safetensors");

    // 5. Run `WORLD INDEX MEDIA IN main` via SQL and query `sys_world_media_spans`!
    let idx_resp = exec_sql(&db, "WORLD INDEX MEDIA WINDOW_MS 1000 IN main");
    assert_eq!(idx_resp.rows.len(), 1);
    let files_indexed = idx_resp.rows[0][3].as_i64().unwrap_or(0);
    let spans_extracted = idx_resp.rows[0][4].as_i64().unwrap_or(0);
    let morphic_ingested = idx_resp.rows[0][5].as_i64().unwrap_or(0);
    assert_eq!(files_indexed, 4);
    // 3 WAV windows + 1 PPM frame + 1 GLB mesh + 2 safetensors tensors = 7 spans!
    assert_eq!(spans_extracted, 7);
    assert_eq!(morphic_ingested, 7);

    let spans_sql = exec_sql(
        &db,
        "SELECT format, modality, label, byte_start, byte_end, citation_uri FROM sys_world_media_spans ORDER BY path, byte_start",
    );
    assert_eq!(spans_sql.rows.len(), 7);

    // 6. Query via `MORPHIC DISTINGUISH` (SQL & HTTP) and verify seekable `#bytes=` citations + `COSE_Sign1`!
    let app = world_commit_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    })
    .merge(world_mount_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    }))
    .merge(scholar_morphic_router(scholar_rt.clone()));

    let dist_req = Request::builder()
        .method("POST")
        .uri("/api/v1/scholar/distinguish")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "query_text": "safetensors tensor q_proj F32",
                "limit": 4
            })
            .to_string(),
        ))
        .expect("dist req");
    let dist_resp = app.clone().oneshot(dist_req).await.expect("dist resp");
    assert_eq!(dist_resp.status(), StatusCode::OK);
    let dist_body: JsonValue = serde_json::from_slice(
        &dist_resp
            .into_body()
            .collect()
            .await
            .expect("collect")
            .to_bytes(),
    )
    .expect("json");
    assert_eq!(dist_body["cose_envelope"]["non_arbiter"], true);
    let top_cite = dist_body["hits"][0]["citation_uri"]
        .as_str()
        .expect("citation_uri");
    assert!(
        top_cite.contains("/dav/worlds/main/models/encoder_layers.safetensors#bytes="),
        "unexpected citation_uri: {top_cite}"
    );

    // 7. Fetch the exact `q_proj.weight` tensor slice & `PropulsionTurbineRotor` GLB vertex buffer via `WebDAV HTTP 206`!
    let dav_st_req = Request::builder()
        .method("GET")
        .uri("/dav/worlds/main/models/encoder_layers.safetensors")
        .header(
            "Range",
            format!("bytes={}-{}", qproj_off, qproj_off + 64 - 1),
        )
        .body(Body::empty())
        .expect("dav st req");
    let dav_st_resp = app.clone().oneshot(dav_st_req).await.expect("dav st resp");
    assert_eq!(dav_st_resp.status(), StatusCode::PARTIAL_CONTENT);
    let dav_st_bytes = dav_st_resp
        .into_body()
        .collect()
        .await
        .expect("collect")
        .to_bytes();
    assert_eq!(dav_st_bytes.as_ref(), qproj_expected.as_slice());

    let dav_glb_req = Request::builder()
        .method("GET")
        .uri("/dav/worlds/main/scenes/turbine.glb")
        .header(
            "Range",
            format!("bytes={}-{}", glb_vtx_off, glb_vtx_off + 36 - 1),
        )
        .body(Body::empty())
        .expect("dav glb req");
    let dav_glb_resp = app
        .clone()
        .oneshot(dav_glb_req)
        .await
        .expect("dav glb resp");
    assert_eq!(dav_glb_resp.status(), StatusCode::PARTIAL_CONTENT);
    let dav_glb_bytes = dav_glb_resp
        .into_body()
        .collect()
        .await
        .expect("collect")
        .to_bytes();
    assert_eq!(dav_glb_bytes.as_ref(), glb_vtx_expected.as_slice());

    // 8. Exercise MCP `world.list_media_spans`, `world.index_binary_media`, and `scholar.ingest_batch_fast`!
    let mcp_handler = DatabaseToolHandler::new(db.clone());
    let list_mcp = mcp_handler.call_tool(ToolCallRequest {
        id: "mcp-1".into(),
        tool: "world.list_media_spans".into(),
        arguments: HashMap::from([("world".into(), json!("main"))]),
    });
    assert!(list_mcp.error.is_none(), "{:?}", list_mcp.error);
    let mcp_rows = list_mcp.result.expect("mcp result")["rows"]
        .as_array()
        .expect("rows")
        .len();
    assert_eq!(mcp_rows, 7);

    let batch_mcp = mcp_handler.call_tool(ToolCallRequest {
        id: "mcp-2".into(),
        tool: "scholar.ingest_batch_fast".into(),
        arguments: HashMap::from([(
            "claims".into(),
            json!([{
                "seam": "scholar_commons",
                "media_id": "mcp-fast-batch-1",
                "citation_uri": "https://scholar.askdavidc.ai/m/mcp-fast-batch-1#t=10s",
                "modality": "spoken",
                "speaker": "Dr. MCP Batch",
                "channel_owner": "OpenIE",
                "t_start_ms": 10_000,
                "t_end_ms": 15_000,
                "media_duration_ms": 60_000,
                "quote": "Fast batch MCP ingestion verified end-to-end.",
                "statement": ""
            }]),
        )]),
    });
    assert!(batch_mcp.error.is_none(), "{:?}", batch_mcp.error);
    assert_eq!(
        batch_mcp.result.expect("batch mcp")["ingested_new"]
            .as_u64()
            .unwrap_or(0),
        1
    );
}
