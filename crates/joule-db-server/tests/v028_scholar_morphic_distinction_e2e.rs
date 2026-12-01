//! End-to-end verification suite for JouleDB v0.28.0 (`Scholar × JouleDB` Morphic Distinction Substrate):
//! 1. Locally Deformable Attractor Landscapes (`DeformableAttractorStore`) scaling past the `~300`-record
//!    global hologram saturation wall (`1,520+` distinct timestamped states across plastic `[i16; 256]`
//!    basins with `0` secondary B-trees or posting lists).
//! 2. 4-Axis Cross-Domain Separability (`Semantic` $\Pi_0$, `Multi-Scale Temporal` $\Pi_{41}$,
//!    `Spectral/Visual/Sensor` $\Pi_{83}$, `Spatial/Source-Root` $\Pi_{127}$) across Spoken -> Audio ->
//!    Video/Image -> Physical Sensors.
//! 3. Absolute Non-Arbiter Contradiction Surfacing (`ContradictionDipole` + spin-glass `frustration_index`
//!    with `resolution_stance == "non_arbiter_preserved"`).
//! 4. Gravity-Well Seam Mapping (`scholar_ask`, `podcast_rss`, `<v Speaker>` `webvtt`, `bilibili`) onto
//!    `cid:blake3:<hex>` content identity $\perp$ Joule currency + `PricePerDistinctionReceipt` (`pmest.energy`),
//!    REST (`/api/v1/scholar/*`), SQL (`MORPHIC INGEST`, `MORPHIC DISTINGUISH`, `sys_morphic_*`,
//!    `sys_distinction_receipts`), and `86` SOTA MCP Tools.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use inv_mcp_core::ToolCallRequest;
use joule_db_server::mcp_bridge::DatabaseToolHandler;
use joule_db_server::mcp_transport::all_sota_tool_definitions;
use joule_db_server::query::{QueryExecutor, QueryRequest, SimpleQueryExecutor};
use joule_db_server::scholar_morphic_routes::scholar_morphic_router;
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

async fn post_json(app: &axum::Router, uri: &str, body: JsonValue) -> (StatusCode, JsonValue) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .expect("build POST req");
    let resp = app.clone().oneshot(req).await.expect("oneshot POST");
    let status = resp.status();
    let bytes = resp
        .into_body()
        .collect()
        .await
        .expect("body bytes")
        .to_bytes();
    let parsed: JsonValue = serde_json::from_slice(&bytes).expect("json body");
    (status, parsed)
}

async fn get_json(app: &axum::Router, uri: &str) -> (StatusCode, JsonValue) {
    let req = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .expect("build GET req");
    let resp = app.clone().oneshot(req).await.expect("oneshot GET");
    let status = resp.status();
    let bytes = resp
        .into_body()
        .collect()
        .await
        .expect("body bytes")
        .to_bytes();
    let parsed: JsonValue = serde_json::from_slice(&bytes).expect("json body");
    (status, parsed)
}

#[tokio::test]
async fn test_v028_scholar_morphic_seams_scale_multimodal_contradictions_sql_rest_and_mcp() {
    let tools = all_sota_tool_definitions();
    assert_eq!(tools.len(), 104);
    assert!(tools.iter().any(|t| t.name == "scholar.ingest_seam"));
    assert!(tools.iter().any(|t| t.name == "scholar.distinguish"));
    assert!(tools.iter().any(|t| t.name == "scholar.list_receipts"));
    assert!(tools.iter().any(|t| t.name == "scholar.verify_receipt"));

    let studio_html = joule_db_server::mcp_app_ui::studio_app_html();
    assert!(studio_html.contains("v0.33.0"));
    assert!(studio_html.contains("104 Tools"));
    assert!(studio_html.contains("btn-scholar-checkpoint"));
    assert!(studio_html.contains("btn-scholar-status"));
    assert!(studio_html.contains("viewport-fit=cover"));
    assert!(studio_html.contains("data-tab=\"scholar\""));
    assert!(studio_html.contains("scholar-jouledb-ppd/1"));

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(SimpleQueryExecutor::open(dir.path()));
    let scholar_rt = db.scholar_morphic_handle();
    let app = scholar_morphic_router(scholar_rt.clone());

    // 1. Ingest Scholar `/api/ask` JSON with Ranganathan `pmest.energy: []` and opposing claims
    let scholar_payload = json!({
        "query": "sub-180 MB enwik9 lossless archival",
        "claims": [
            {
                "video_id": "OjhZYx1FbhI",
                "citation": "https://youtu.be/OjhZYx1FbhI?t=551",
                "speaker": "Dr. Elena Rostova",
                "channel_owner": "Commons Archive Lab",
                "t_start": 551.0,
                "t_end": 564.5,
                "duration": 1800.0,
                "quote": "Sub-180 MB enwik9 compression achieves deterministic lossless archival on commodity silicon.",
                "statement": "Sub-180 MB enwik9 compression achieves deterministic lossless archival.",
                "source_blake3": "1111111111111111111111111111111111111111111111111111111111111111",
                "seven_axes": { "mask": "verified_verbatim" },
                "pmest": {
                    "personality": ["Dr. Elena Rostova"],
                    "matter": ["enwik9", "cm7"],
                    "energy": [],
                    "space": ["Zurich"],
                    "time": ["2026-11"]
                }
            },
            {
                "video_id": "X9kLm22QpRt",
                "citation": "https://youtu.be/X9kLm22QpRt?t=210",
                "speaker": "Prof. Marcus Vance",
                "channel_owner": "Independent Verification Guild",
                "t_start": 210.0,
                "t_end": 225.0,
                "duration": 1400.0,
                "quote": "Sub-180 MB enwik9 compression is refuted and does not achieve deterministic lossless archival without external dictionaries.",
                "statement": "Sub-180 MB enwik9 compression does not achieve deterministic lossless archival.",
                "source_blake3": "2222222222222222222222222222222222222222222222222222222222222222",
                "seven_axes": { "mask": "contested" },
                "pmest": {
                    "personality": ["Prof. Marcus Vance"],
                    "matter": ["enwik9"],
                    "energy": [],
                    "space": ["Boston"],
                    "time": ["2026-11"]
                }
            }
        ]
    });

    let (st, ing_scholar) = post_json(
        &app,
        "/api/v1/scholar/ingest",
        json!({
            "seam": "scholar_ask",
            "payload": scholar_payload,
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(ing_scholar["report"]["ingested_new"], 2);
    let sample_cid = ing_scholar["report"]["sample_content_cids"][0]
        .as_str()
        .expect("cid");
    assert!(sample_cid.starts_with("cid:blake3:"));
    assert_eq!(sample_cid.len(), "cid:blake3:".len() + 64);

    // Re-ingesting the identical content is idempotently deduplicated by BLAKE3 CID!
    let (st_dup, ing_dup) = post_json(
        &app,
        "/api/v1/scholar/ingest",
        json!({
            "seam": "scholar_ask",
            "payload": scholar_payload,
        }),
    )
    .await;
    assert_eq!(st_dup, StatusCode::OK);
    assert_eq!(ing_dup["report"]["ingested_new"], 0);
    assert_eq!(ing_dup["report"]["deduplicated_existing"], 2);

    // 2. Ingest Podcasting 2.0 RSS (`OpenIE Research Radio`), `<v Speaker>` WebVTT, and Bilibili wild subtitles
    let rss_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd" xmlns:podcast="https://podcastindex.org/namespace/1.0">
  <channel>
    <title>OpenIE Research Radio</title>
    <item>
      <title>Ep 19: Sub-180 MB enwik9, Zero-Lock-In Standards &amp; 26-PD seL4</title>
      <description>Multi-voice synthesis of deterministic archival and capability microkernels.</description>
      <enclosure url="https://research.openie.dev/media/radio/ep19-ltcb-cm7-standards-sel4-h56.m4a" type="audio/mp4" length="8421000" />
      <itunes:duration>08:44</itunes:duration>
      <podcast:transcript url="https://research.openie.dev/media/radio/captions/ep19-ltcb-cm7-standards-sel4-h56.vtt" type="text/vtt" />
    </item>
  </channel>
</rss>"#;

    let (st_rss, ing_rss) = post_json(
        &app,
        "/api/v1/scholar/ingest",
        json!({
            "seam": "podcast_rss",
            "raw_text": rss_xml,
        }),
    )
    .await;
    assert_eq!(st_rss, StatusCode::OK);
    assert_eq!(ing_rss["report"]["ingested_new"], 1);

    let vtt_text = "WEBVTT\n\n00:01:12.000 --> 00:01:21.500\n<v Amara>Notice how Landauer bounds price each resolved bit of distinction in physical joules rather than platform policy.</v>\n\n00:01:22.000 --> 00:01:31.000\n<v Devon>And when two spoken claims collide in the same attractor valley, the frustration index lights up without erasing either speaker.</v>\n";
    let (st_vtt, ing_vtt) = post_json(
        &app,
        "/api/v1/scholar/ingest",
        json!({
            "seam": "webvtt",
            "media_id": "ep19-ltcb-cm7-standards-sel4-h56",
            "base_uri": "https://research.openie.dev/radio/ep19",
            "channel_owner": "OpenIE Research Radio",
            "media_duration_ms": 524_000,
            "raw_text": vtt_text,
        }),
    )
    .await;
    assert_eq!(st_vtt, StatusCode::OK);
    assert_eq!(ing_vtt["report"]["ingested_new"], 2);

    let bilibili_json = json!({
        "bvid": "BV1xx411c7mD",
        "owner": "Shenzhen Hardware Lab",
        "duration_ms": 600_000,
        "body": [
            {
                "from": 42.5,
                "to": 48.0,
                "content": "LUT6 reversible ternary synthesis cuts dynamic switching capacitance by 4.3× (9µJ) — 中文多语字幕验证."
            }
        ]
    });
    let (st_bili, ing_bili) = post_json(
        &app,
        "/api/v1/scholar/ingest",
        json!({
            "seam": "bilibili",
            "payload": bilibili_json,
        }),
    )
    .await;
    assert_eq!(st_bili, StatusCode::OK);
    assert_eq!(ing_bili["report"]["ingested_new"], 1);

    // 3. Ingest 4-axis cross-modal states (Audio spectral, Video/Image patch, PhysicalSensor shunt/IMU)
    //    PLUS 1,520 distinct background states to prove scaling >5x past the old ~300-record saturation wall!
    let mut bulk_claims = Vec::with_capacity(1523);
    bulk_claims.push(json!({
        "seam": "acoustic_hydrophone",
        "media_id": "hydro-pacific-01",
        "citation_uri": "https://sensors.openie.dev/hydro-pacific-01#t=120s",
        "modality": "audio",
        "speaker": "Hydrophone Array A7",
        "channel_owner": "Oceanic Telemetry Commons",
        "t_start_ms": 120_000,
        "t_end_ms": 125_000,
        "media_duration_ms": 3_600_000,
        "quote": "22 Hz blue whale harmonic cadence in Monterey canyon acoustic channel",
        "spectral_features": [0.92, -0.41, 0.77, 0.15, -0.63, 0.88, 0.34, -0.22],
        "spatial_xyz": [-122.05, 36.78, -950.0]
    }));
    bulk_claims.push(json!({
        "seam": "openie_tv_frames",
        "media_id": "tv-film-jouleos-9x16",
        "citation_uri": "https://research.openie.dev/tv/jouleos#t=33s",
        "modality": "video",
        "speaker": "Visual Keyframe",
        "channel_owner": "OpenIE Research TV",
        "t_start_ms": 33_000,
        "t_end_ms": 34_000,
        "media_duration_ms": 90_000,
        "quote": "Infrared die thermal map showing 64-shard Cold-WAL silicon hotspot dissipation",
        "visual_features": [0.81, 0.64, -0.55, 0.29, 0.94, -0.31, 0.12, 0.73],
        "spatial_xyz": [1.0, 2.0, 0.5]
    }));
    bulk_claims.push(json!({
        "seam": "ina226_shunt_bus",
        "media_id": "rack04-rail12v",
        "citation_uri": "https://telemetry.openie.dev/rack04/rail12v#t=900s",
        "modality": "physical_sensor",
        "speaker": "INA226 Shunt #4",
        "channel_owner": "Framework Bare-Metal Lab",
        "t_start_ms": 900_000,
        "t_end_ms": 901_000,
        "media_duration_ms": 86_400_000,
        "quote": "12.04 V rail transient droop during NVMe io_uring batch fsync",
        "sensor_readings": [12.04, 8.75, 105.35, 62.4, 0.998, 0.012],
        "spatial_xyz": [4.0, 1.2, 0.8]
    }));

    for i in 0..1520usize {
        bulk_claims.push(json!({
            "seam": "synthetic_scale_corpus",
            "media_id": format!("archive-lecture-{:04}", i / 8),
            "citation_uri": format!("https://commons.openie.dev/lectures/{:04}#t={}s", i / 8, (i % 8) * 45),
            "modality": "spoken",
            "speaker": format!("Lecturer_{:02}", i % 19),
            "channel_owner": "Global Open Seminar",
            "t_start_ms": ((i % 8) * 45_000) as u64,
            "t_end_ms": (((i % 8) * 45_000) + 12_000) as u64,
            "media_duration_ms": 600_000,
            "quote": format!(
                "Topic_{:04} discipline_{} theorem_{} establishes algebraic invariance across modular manifold lattice node {}",
                i,
                i % 23,
                (i * 7) % 97,
                i * 13
            )
        }));
    }

    let (st_bulk, ing_bulk) = post_json(
        &app,
        "/api/v1/scholar/ingest",
        json!({
            "seam": "claims",
            "claims": bulk_claims,
        }),
    )
    .await;
    assert_eq!(st_bulk, StatusCode::OK);
    assert_eq!(ing_bulk["report"]["ingested_new"], 1523);
    let total_states = ing_bulk["report"]["total_states_in_store"]
        .as_u64()
        .expect("total_states");
    assert_eq!(total_states, 1529);
    let active_basins = ing_bulk["report"]["active_basins"]
        .as_u64()
        .expect("active_basins");
    assert!(
        active_basins >= 64,
        "expected self-organizing spread across >=64 deformable basins, got {active_basins}"
    );

    // 4. Distinguish the contested `enwik9` claim out of 1,529 states!
    //    Verify:
    //    - Both opposing speakers surface in top hits
    //    - Non-arbiter `ContradictionDipole` is emitted (`resolution_stance == "non_arbiter_preserved"`)
    //    - `PricePerDistinctionReceipt` populates `pmest.energy` and prices each distinguished state in joules!
    let (st_dist, dist_out) = post_json(
        &app,
        "/api/v1/scholar/distinguish",
        json!({
            "query_text": "Sub-180 MB enwik9 compression deterministic lossless archival",
            "limit": 6,
            "calibrate_iters": 4
        }),
    )
    .await;
    assert_eq!(st_dist, StatusCode::OK);
    let hits = dist_out["hits"].as_array().expect("hits array");
    assert!(!hits.is_empty());
    let top_cids: Vec<&str> = hits
        .iter()
        .filter_map(|h| h["content_cid"].as_str())
        .collect();
    assert!(
        hits.iter().any(|h| h["speaker"] == "Dr. Elena Rostova"),
        "affirmative claim must surface at 1,529-state scale: {top_cids:?}"
    );
    assert!(
        hits.iter().any(|h| h["speaker"] == "Prof. Marcus Vance"),
        "opposing claim must ALSO surface side-by-side (non-arbiter): {top_cids:?}"
    );

    // Check Ranganathan `pmest.energy` was populated on the distinguished Scholar hits!
    let pmest_energy = hits[0]["pmest"]["energy"]
        .as_array()
        .expect("pmest.energy array");
    assert!(
        pmest_energy.len() >= 3,
        "expected populated pmest.energy tags, got {pmest_energy:?}"
    );

    let receipt = &dist_out["receipt"];
    assert_eq!(receipt["non_arbiter"], true);
    assert_eq!(receipt["pool_states_total"], 1529);
    assert!(
        receipt["distinction_bits"].as_f64().unwrap_or(0.0) > 10.0,
        "expected >10 bits of resolved state+timestamp distinction"
    );
    assert!(
        receipt["joules_per_state_distinguished"]
            .as_f64()
            .unwrap_or(0.0)
            > 0.0
    );
    assert!(receipt["landauer_multiple"].as_f64().unwrap_or(0.0) > 1.0);
    assert!(receipt["refusal_visibility_ratio"].as_f64().unwrap_or(0.0) > 0.0);
    let ev = receipt["energy_evidence"].as_str().unwrap_or("");
    assert!(
        ev == "reported_j" || ev == "est_j",
        "unexpected energy_evidence: {ev}"
    );
    let dipoles = receipt["contradiction_dipoles"]
        .as_array()
        .expect("contradiction_dipoles");
    assert!(
        !dipoles.is_empty(),
        "expected non-arbiter ContradictionDipole on enwik9 disagreement"
    );
    assert_eq!(dipoles[0]["resolution_stance"], "non_arbiter_preserved");

    // 5. Verify 4-axis cross-modal distinction for PhysicalSensor (`ina226_shunt_bus`) & Audio (`hydrophone`)
    let (st_sens, sens_out) = post_json(
        &app,
        "/api/v1/scholar/distinguish",
        json!({
            "query_text": "12.04 V rail transient droop NVMe io_uring",
            "modality_filter": "physical_sensor",
            "sensor_probe": [12.04, 8.75, 105.35, 62.4, 0.998, 0.012],
            "spatial_probe": [4.0, 1.2, 0.8],
            "limit": 3
        }),
    )
    .await;
    assert_eq!(st_sens, StatusCode::OK);
    assert_eq!(sens_out["hits"][0]["media_id"], "rack04-rail12v");

    // 6. Verify SQL surface (`MORPHIC DISTINGUISH`, `SHOW DISTINCTION RECEIPTS`, `SHOW MORPHIC BASINS`,
    //    and virtual tables `sys_morphic_claims`, `sys_distinction_receipts`, `sys_morphic_basins`)
    let sql_dist = exec_sql(
        &db,
        "MORPHIC DISTINGUISH 'Landauer bounds price each resolved bit of distinction' LIMIT 4 CALIBRATE 2",
    );
    assert!(!sql_dist.rows.is_empty());
    assert!(
        sql_dist
            .rows
            .iter()
            .any(|r| r[3] == json!("Amara") || r[8].as_str().unwrap_or("").contains("Landauer")),
        "WebVTT <v Amara> cue must resolve via SQL MORPHIC DISTINGUISH"
    );

    let sql_receipts = exec_sql(&db, "SELECT * FROM sys_distinction_receipts");
    assert_eq!(sql_receipts.rows.len(), 3);

    let sql_basins = exec_sql(&db, "SELECT * FROM sys_morphic_basins");
    assert!(sql_basins.rows.len() >= 64);

    let sql_claims = exec_sql(&db, "SELECT * FROM sys_morphic_claims");
    assert_eq!(sql_claims.rows.len(), 1529);

    let show_rec = exec_sql(&db, "SHOW DISTINCTION RECEIPTS");
    assert_eq!(show_rec.rows.len(), 3);

    // 7. Verify MCP `DatabaseToolHandler` (`scholar.ingest_seam`, `scholar.distinguish`, `scholar.list_receipts`)
    let mcp = DatabaseToolHandler::new(db.clone());
    let mcp_ing = mcp.call_tool(ToolCallRequest {
        id: "mcp-1".into(),
        tool: "scholar.ingest_seam".into(),
        arguments: HashMap::from([
            ("seam".into(), json!("webvtt")),
            (
                "media_id".into(),
                json!("ep16-unsiloeing-planetary-wai-commons"),
            ),
            (
                "raw_text".into(),
                json!(
                    "WEBVTT\n\n00:02:10.000 --> 00:02:19.000\n<v Tariq>One canonical WAI1 artifact lets audio, Braille HTML, and spoken claims share a single content hash.</v>\n"
                ),
            ),
        ]),
    });
    assert!(
        mcp_ing.error.is_none(),
        "mcp ingest err: {:?}",
        mcp_ing.error
    );

    let mcp_dist = mcp.call_tool(ToolCallRequest {
        id: "mcp-2".into(),
        tool: "scholar.distinguish".into(),
        arguments: HashMap::from([
            (
                "query_text".into(),
                json!("canonical WAI1 artifact Braille HTML single content hash"),
            ),
            ("limit".into(), json!(3)),
        ]),
    });
    assert!(
        mcp_dist.error.is_none(),
        "mcp dist err: {:?}",
        mcp_dist.error
    );

    let mcp_list = mcp.call_tool(ToolCallRequest {
        id: "mcp-3".into(),
        tool: "scholar.list_receipts".into(),
        arguments: HashMap::new(),
    });
    assert!(
        mcp_list.error.is_none(),
        "mcp list err: {:?}",
        mcp_list.error
    );

    let (st_rec_http, rec_http) = get_json(&app, "/api/v1/scholar/receipts").await;
    assert_eq!(st_rec_http, StatusCode::OK);
    assert_eq!(rec_http["count"], 4);
    assert_eq!(rec_http["total_states_in_store"], 1530);
    assert_eq!(rec_http["ppd_receipt_tag"], "scholar-jouledb-ppd/1");
    assert_eq!(
        rec_http["provenance_posture"],
        "Signed Provenance · Self-Checked"
    );

    // 8. Verify v0.28.1 `morphic.distinguish_claims` (5-axis MorphicClaimStore) & `ledger.verify_ppd_receipt` + HTTP routes
    assert!(tools.iter().any(|t| t.name == "morphic.distinguish_claims"));
    assert!(tools.iter().any(|t| t.name == "ledger.verify_ppd_receipt"));

    let five_axis_mcp = mcp.call_tool(ToolCallRequest {
        id: "mcp-4".into(),
        tool: "morphic.distinguish_claims".into(),
        arguments: HashMap::from([
            ("query".into(), json!("room temperature flux pinning superconductivity")),
            ("top_k".into(), json!(4)),
            (
                "claims".into(),
                json!([
                    {
                        "claim_id": "claim:5ax:pro",
                        "modality": "audio",
                        "media_url": "https://scholar.askdavidc.ai/watch?v=lk99-a",
                        "t_start_ms": 12000,
                        "t_end_ms": 18000,
                        "quote": "Room temperature flux pinning superconductivity observed in copper-substituted apatite.",
                        "speaker": "Speaker A",
                        "frequency_band_hz": [120, 3400],
                        "saliency_score": 0.91,
                        "spatial": { "page": 2, "region": "fig-1" },
                        "stance_polarity": "support",
                        "stance_group": "lk99-pinning",
                        "retracted": true
                    },
                    {
                        "claim_id": "claim:5ax:con",
                        "modality": "document",
                        "media_url": "https://scholar.askdavidc.ai/watch?v=lk99-b",
                        "t_start_ms": 45000,
                        "t_end_ms": 52000,
                        "quote": "Ferromagnetic Cu2S impurity phases reproduce the apparent levitation without superconductivity.",
                        "speaker": "Speaker B",
                        "stance_polarity": "challenge",
                        "stance_group": "lk99-pinning",
                        "contradicts": ["claim:5ax:pro"]
                    }
                ]),
            ),
        ]),
    });
    assert!(
        five_axis_mcp.error.is_none(),
        "five_axis err: {:?}",
        five_axis_mcp.error
    );
    let fa_res = five_axis_mcp.result.expect("five_axis result");
    assert_eq!(fa_res["non_arbiter"], true);
    assert!(fa_res["states_distinguished"].as_u64().unwrap_or(0) >= 1);
    assert!(
        fa_res["contradictions_surfaced_count"]
            .as_u64()
            .unwrap_or(0)
            >= 1
    );
    assert_eq!(fa_res["retracted_count"], 1);
    assert!(
        fa_res["basin_id"]
            .as_str()
            .unwrap_or("")
            .starts_with("attractor:")
    );
    assert!(fa_res["footprint"]["hologram_bytes"].as_u64().unwrap_or(0) >= 1280);
    assert!(fa_res["footprint"]["codebook_bytes"].as_u64().unwrap_or(0) > 0);
    assert!(
        fa_res["footprint"]["materialized_leaf_bytes"]
            .as_u64()
            .unwrap_or(0)
            > 0
    );

    let (st_fa_http, fa_http) = post_json(
        &app,
        "/api/v1/morphic/distinguish",
        json!({
            "query": "levitation impurity phases superconductivity",
            "top_k": 4,
            "claims": [
                {
                    "claim_id": "claim:http:1",
                    "modality": "video",
                    "media_url": "https://scholar.askdavidc.ai/watch?v=lk99-c",
                    "t_start_ms": 5000,
                    "t_end_ms": 9000,
                    "quote": "Single-crystal X-ray diffraction isolates Cu2S phase transition near 385 K.",
                    "stance_polarity": "observation",
                    "stance_group": "lk99-pinning"
                }
            ]
        }),
    )
    .await;
    assert_eq!(st_fa_http, StatusCode::OK);
    assert_eq!(fa_http["non_arbiter"], true);
    assert!(fa_http["footprint"]["hologram_bytes"].as_u64().unwrap_or(0) >= 1280);

    let sk = ed25519_dalek::SigningKey::from_bytes(&[23u8; 32]);
    let vk_hex = hex::encode(sk.verifying_key().to_bytes());
    let cose_hex = hex::encode(
        joule_db_ledger::golden_conformance_receipt_v1()
            .sign_cose(&sk, "ed25519:e2e-v0281")
            .expect("sign golden ppd"),
    );

    let mcp_ppd = mcp.call_tool(ToolCallRequest {
        id: "mcp-5".into(),
        tool: "ledger.verify_ppd_receipt".into(),
        arguments: HashMap::from([
            ("cose_sign1_hex".into(), json!(cose_hex)),
            ("verifying_key_hex".into(), json!(vk_hex)),
        ]),
    });
    assert!(mcp_ppd.error.is_none(), "mcp ppd err: {:?}", mcp_ppd.error);
    let ppd_res = mcp_ppd.result.expect("ppd result");
    assert_eq!(ppd_res["verified"], true);
    assert_eq!(ppd_res["kid"], "ed25519:e2e-v0281");
    assert_eq!(
        ppd_res["provenance_label"],
        "Signed Provenance · Self-Checked"
    );
    assert_eq!(ppd_res["non_arbiter"], true);
    assert_eq!(ppd_res["unmetered"], false);
    assert!(ppd_res["measured_j"].is_null());
    assert!((ppd_res["reported_j"].as_f64().unwrap() - 0.000_280).abs() < 1e-12);

    let ppd_app = joule_db_ledger::http::ppd_verify_routes();
    let (st_ppd_http, ppd_http) = post_json(
        &ppd_app,
        "/api/v1/ledger/ppd/verify",
        json!({
            "cose_sign1_hex": cose_hex,
            "verifying_key_hex": vk_hex,
        }),
    )
    .await;
    assert_eq!(st_ppd_http, StatusCode::OK);
    assert_eq!(ppd_http["verified"], true);
    assert_eq!(
        ppd_http["provenance_label"],
        "Signed Provenance · Self-Checked"
    );

    // 9. Verify v0.29.0 live RFC 9052 COSE_Sign1 (`scholar-jouledb-ppd/1`) signing, HTTP `/verify`,
    //    `/conformance`, SQL `MORPHIC VERIFY` + `SHOW SCHOLAR CONFORMANCE`, and MCP `scholar.verify_receipt`
    let live_cose_hex = dist_out["cose_envelope"]["cose_sign1_hex"]
        .as_str()
        .expect("cose_sign1_hex on distinguish response");
    assert_eq!(
        dist_out["cose_envelope"]["ppd_receipt_tag"],
        "scholar-jouledb-ppd/1"
    );
    assert_eq!(
        dist_out["cose_envelope"]["provenance_posture"],
        "Signed Provenance · Self-Checked"
    );

    let (st_ver, ver_out) = post_json(
        &app,
        "/api/v1/scholar/verify",
        json!({ "cose_sign1_hex": live_cose_hex }),
    )
    .await;
    assert_eq!(st_ver, StatusCode::OK);
    assert_eq!(ver_out["valid"], true);
    assert_eq!(ver_out["non_arbiter"], true);
    assert_eq!(
        ver_out["provenance_posture"],
        "Signed Provenance · Self-Checked"
    );

    // Tampered signature byte must fail verification (`400 Bad Request`, `valid = false`)
    let mut bad_hex = live_cose_hex.to_string();
    let last_ch = if bad_hex.ends_with('0') { '1' } else { '0' };
    bad_hex.pop();
    bad_hex.push(last_ch);
    let (st_bad, bad_out) = post_json(
        &app,
        "/api/v1/scholar/verify",
        json!({ "cose_sign1_hex": bad_hex }),
    )
    .await;
    assert_eq!(st_bad, StatusCode::BAD_REQUEST);
    assert_eq!(bad_out["valid"], false);

    // Cross-repo golden conformance vector (`/api/v1/scholar/conformance` & `SHOW SCHOLAR CONFORMANCE`)
    let (st_conf, conf_out) = get_json(&app, "/api/v1/scholar/conformance").await;
    assert_eq!(st_conf, StatusCode::OK);
    assert_eq!(conf_out["self_verified"], true);
    assert_eq!(conf_out["cose_byte_len"], 579);
    assert_eq!(
        conf_out["cose_blake3_hex"],
        "b362d29ac9b0a57f88f3b6e8dd49304e8d46feb6e0dc662a898ea12a2851f5c3"
    );

    let sql_conf = exec_sql(&db, "SHOW SCHOLAR CONFORMANCE");
    assert_eq!(sql_conf.rows.len(), 1);
    assert_eq!(sql_conf.rows[0][7], json!(true));

    let mcp_ver = mcp.call_tool(ToolCallRequest {
        id: "mcp-6".into(),
        tool: "scholar.verify_receipt".into(),
        arguments: HashMap::from([("cose_sign1_hex".into(), json!(live_cose_hex))]),
    });
    assert!(
        mcp_ver.error.is_none(),
        "mcp verify err: {:?}",
        mcp_ver.error
    );

    // 10. Verify v0.30.0 OpenIE Research TV (`openie_tv`) WAI-1 accessibility seam, mitotic sub-basins,
    //     5th-sort `WorldCommit` Morphic branching (`FORK/DIFF/MERGE WORLD`), & durable `JMS1` checkpoint/recovery!
    assert!(tools.iter().any(|t| t.name == "scholar.ingest_tv_seam"));
    assert!(tools.iter().any(|t| t.name == "scholar.checkpoint_status"));

    let mcp_tv = mcp.call_tool(ToolCallRequest {
        id: "mcp-7".into(),
        tool: "scholar.ingest_tv_seam".into(),
        arguments: HashMap::from([(
            "films".into(),
            json!([{
                "film_id": "tv-031-reality-code-engine",
                "study": "Reality Code Engine & JouleOS",
                "cut": "9:16",
                "duration_ms": 45000,
                "voice_ensemble": "ElevenLabs Multi-Voice (Amara & Nia)",
                "accessibility": {
                    "wcag": "WCAG-2.2-AA",
                    "eu_accessibility_act": true,
                    "eu_ai_act_art50_synthetic_speech": true,
                    "audio_description": "Vertical split-screen comparing ambient POSIX filesystems against capability-scoped WorldCommit commits.",
                    "braille_html": "<p>Reality Code Engine compiles world invariants into deterministic sandboxes.</p>"
                },
                "cues": [{
                    "t_start_ms": 1500,
                    "t_end_ms": 7200,
                    "speaker": "Nia",
                    "quote": "Reality Code Engine compiles world invariants into deterministic sandboxes with Braille and AD parity."
                }]
            }]),
        )]),
    });
    assert!(mcp_tv.error.is_none(), "mcp tv err: {:?}", mcp_tv.error);

    // Fork isolated world `w_morphic_exp`, ingest a contested branch claim ONLY inside `w_morphic_exp`,
    // verify `main` stays untouched until 5th-sort `MERGE WORLD`!
    let main_count_before = exec_sql(&db, "SELECT * FROM sys_morphic_claims").rows.len();
    let _ = exec_sql(&db, "FORK WORLD w_morphic_exp FROM main");
    let _ = exec_sql(
        &db,
        r#"MORPHIC INGEST TV '{"film_id":"tv-branch-hypothesis","study":"Branch Hypothesis","cut":"15s","quote":"Speculative branch TV claim isolated inside w_morphic_exp before 5th-sort merge."}' IN WORLD w_morphic_exp"#,
    );
    assert_eq!(
        exec_sql(&db, "SELECT * FROM sys_morphic_claims").rows.len(),
        main_count_before,
        "main morphic store must remain isolated from child world ingest"
    );

    let world_rt = db.world_runtime_handle();
    let w_diff = world_rt
        .diff_world(&db, "w_morphic_exp")
        .expect("diff world");
    assert_eq!(w_diff.morphic_states_added, 1);

    let w_merge = world_rt
        .merge_world(&db, "w_morphic_exp", Some("main"), false, true)
        .expect("5th-sort merge world");
    assert_eq!(w_merge.morphic_states_merged, 1);
    assert_eq!(
        exec_sql(&db, "SELECT * FROM sys_morphic_claims").rows.len(),
        main_count_before + 1
    );

    // Ingest a dense 52-cue time-coded hotspot seminar into `main` (> MITOSIS_THRESHOLD = 48)
    // to exercise local O(MITOSIS_THRESHOLD) mitotic sub-basin division over REST + cold JMS1 reload!
    let mut hotspot_cues = Vec::with_capacity(52);
    for k in 0..52u64 {
        hotspot_cues.push(json!({
            "seam": "hotspot_seminar",
            "media_id": "adiabatic-clocking-symposium-2026",
            "citation_uri": format!("https://research.openie.dev/symposium/adiabatic#t={}s", 500 + k),
            "modality": "spoken",
            "speaker": "Dr. K. Landauer",
            "channel_owner": "Thermodynamic Computing Colloquium",
            "t_start_ms": 500_000 + k * 1_000,
            "t_end_ms": 500_800 + k * 1_000,
            "media_duration_ms": 1_200_000,
            "quote": "Adiabatic reversible resonant clocking recycles charge across superconducting inductor networks"
        }));
    }
    let (st_hot, ing_hot) = post_json(
        &app,
        "/api/v1/scholar/ingest",
        json!({
            "seam": "claims",
            "claims": hotspot_cues,
        }),
    )
    .await;
    assert_eq!(st_hot, StatusCode::OK);
    assert_eq!(ing_hot["report"]["ingested_new"], 52);

    // Verify `/api/v1/scholar/status`, `sys_morphic_status`, `/api/v1/scholar/checkpoint`, and cold `JMS1` reload!
    let (st_stat, stat_json) = get_json(&app, "/api/v1/scholar/status").await;
    assert_eq!(st_stat, StatusCode::OK);
    assert_eq!(stat_json["durable"], true);
    assert!(
        stat_json["status"]["mitotic_splits_total"]
            .as_u64()
            .unwrap_or(0)
            >= 1
    );
    assert!(
        stat_json["status"]["accessible_tv_states"]
            .as_u64()
            .unwrap_or(0)
            >= 4
    );

    let sql_stat = exec_sql(&db, "SELECT * FROM sys_morphic_status");
    assert_eq!(sql_stat.rows.len(), 1);

    let mcp_ck = mcp.call_tool(ToolCallRequest {
        id: "mcp-8".into(),
        tool: "scholar.checkpoint_status".into(),
        arguments: HashMap::from([("checkpoint".into(), json!(true))]),
    });
    assert!(
        mcp_ck.error.is_none(),
        "mcp checkpoint err: {:?}",
        mcp_ck.error
    );

    let expected_total = stat_json["status"]["total_states"].as_u64().unwrap_or(0) as usize;
    let expected_root = stat_json["status"]["morphic_state_root_hex"]
        .as_str()
        .unwrap_or("")
        .to_string();
    drop(db);

    let reopened = SimpleQueryExecutor::open(dir.path());
    let re_stat = reopened
        .scholar_morphic_handle()
        .status_json()
        .expect("reopened status");
    assert_eq!(re_stat["status"]["total_states"], expected_total);
    assert_eq!(re_stat["status"]["morphic_state_root_hex"], expected_root);
}
