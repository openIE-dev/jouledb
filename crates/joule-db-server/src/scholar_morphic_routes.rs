//! Scholar × JouleDB HTTP Routes, SQL Commands, & Virtual Catalog Tables (`scholar_morphic_routes`).
//!
//! Exposes [`DeformableAttractorStore`] and [`PricePerDistinctionReceipt`] across:
//! - **REST**:
//!   - `POST /api/v1/scholar/ingest` (zero-DDL seam ingestion: Commons Scholar `/api/ask` JSON,
//!     OpenIE Research Radio / Podcasting 2.0 RSS XML, `<v Speaker>` WebVTT captions, Bilibili
//!     wild subtitle/danmaku JSON, or raw `MorphicClaimInput` arrays)
//!   - `POST /api/v1/scholar/distinguish` (4-axis morphic retrieval + non-arbiter contradiction
//!     dipoles + hardware RAPL `reported_j` / `est_j` `PricePerDistinctionReceipt`)
//!   - `GET /api/v1/scholar/receipts` (Merkle-chained `PricePerDistinctionReceipt` log)
//!   - `GET /api/v1/scholar/basins` (live deformable attractor basin telemetry & frustration)
//! - **SQL & Virtual Catalog Tables**:
//!   - `MORPHIC INGEST SCHOLAR '<json>' | RSS '<xml>' | BILIBILI '<json>' | STATE '<json>'`
//!   - `MORPHIC DISTINGUISH '<query>' [LIMIT <k>] [CALIBRATE <iters>]`
//!   - `SHOW DISTINCTION RECEIPTS` / `SHOW MORPHIC BASINS`
//!   - `SELECT * FROM sys_morphic_claims`
//!   - `SELECT * FROM sys_distinction_receipts`
//!   - `SELECT * FROM sys_morphic_basins`

use crate::query::{QueryErrorResponse, QueryResponse};
use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
};
use ed25519_dalek::{SigningKey, VerifyingKey};
use joule_db_amorphic::morphic_distinction::{
    DeformableAttractorStore, MorphicClaimInput, MorphicDistinctionOutcome,
    MorphicDistinctionQuery, SeamIngestReport,
};
use joule_db_ledger::distinction_receipt::{
    PPD_RECEIPT_TAG, PricePerDistinctionReceipt as CosePpdReceipt, SELF_CHECKED_PROVENANCE_LABEL,
    golden_conformance_receipt_v1, verify_ppd_cose_sign1_with_kid,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value as JsonValue, json};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::Instant;

/// Signed cross-repo RFC 9052 `COSE_Sign1` (`scholar-jouledb-ppd/1`) envelope paired with a distinction receipt.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedDistinctionEnvelope {
    pub receipt_id: String,
    pub ppd_receipt_tag: String,
    pub provenance_posture: String,
    pub kid: String,
    pub verifying_key_hex: String,
    pub claim_root_hex: String,
    pub core_blake3_hex: String,
    pub cose_blake3_hex: String,
    pub cose_sign1_hex: String,
    pub non_arbiter: bool,
    pub unmetered: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub measured_pj: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reported_pj: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub est_pj: Option<u64>,
}

/// Pure-Rust Linux `/sys/class/powercap/intel-rapl` package energy reader (`0` `unsafe`).
#[derive(Debug, Clone)]
struct RaplSysfsChannel {
    energy_uj_path: PathBuf,
    max_range_uj: u64,
}

impl RaplSysfsChannel {
    fn discover() -> Vec<Self> {
        let mut out = Vec::new();
        let mut seen_canon = Vec::new();
        for base in [
            "/sys/class/powercap/intel-rapl:0",
            "/sys/class/powercap/intel-rapl/intel-rapl:0",
            "/sys/class/powercap/intel-rapl:1",
            "/sys/class/powercap/intel-rapl/intel-rapl:1",
        ] {
            let ep = PathBuf::from(base).join("energy_uj");
            if std::fs::read_to_string(&ep)
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .is_some()
            {
                let canon = std::fs::canonicalize(&ep).unwrap_or_else(|_| ep.clone());
                if !seen_canon.contains(&canon) {
                    let max_p = PathBuf::from(base).join("max_energy_range_uj");
                    let max_range_uj = std::fs::read_to_string(&max_p)
                        .ok()
                        .and_then(|s| s.trim().parse::<u64>().ok())
                        .unwrap_or(u64::MAX);
                    seen_canon.push(canon);
                    out.push(Self {
                        energy_uj_path: ep,
                        max_range_uj,
                    });
                }
            }
        }
        out
    }

    fn read_uj(&self) -> Option<u64> {
        std::fs::read_to_string(&self.energy_uj_path)
            .ok()?
            .trim()
            .parse::<u64>()
            .ok()
    }
}

/// Shared runtime backing `/api/v1/scholar/*`, `MORPHIC ...` SQL, MCP `scholar.*`, and `sys_morphic_*`.
#[derive(Clone)]
pub struct ScholarMorphicRuntime {
    store: Arc<RwLock<DeformableAttractorStore>>,
    world_branches: Arc<RwLock<HashMap<String, DeformableAttractorStore>>>,
    jms1_path: Option<PathBuf>,
    five_axis_claims: Arc<RwLock<joule_db_amorphic::scholar_morphic::MorphicClaimStore>>,
    rapl_channels: Arc<Vec<RaplSysfsChannel>>,
    signing_key: Arc<SigningKey>,
    signing_kid: Arc<String>,
    cose_envelopes: Arc<RwLock<HashMap<String, SignedDistinctionEnvelope>>>,
}

impl Default for ScholarMorphicRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl ScholarMorphicRuntime {
    pub fn new() -> Self {
        Self::with_optional_jms1(None)
    }

    /// Open a persistent `ScholarMorphicRuntime` backed by `<data_dir>/morphic_distinction.jms1`.
    #[must_use]
    pub fn open_durable(data_dir: &std::path::Path) -> Self {
        let jms1 = data_dir.join("morphic_distinction.jms1");
        Self::with_optional_jms1(Some(jms1))
    }

    fn with_optional_jms1(jms1_path: Option<PathBuf>) -> Self {
        let seed_bytes: [u8; 32] = std::env::var("JOULEDB_PPD_SIGNING_SEED_HEX")
            .ok()
            .and_then(|s| hex::decode(s.trim()).ok())
            .and_then(|v| <[u8; 32]>::try_from(v.as_slice()).ok())
            .unwrap_or_else(|| {
                *blake3::hash(b"jouledb-scholar-ppd-self-checked-node-v1").as_bytes()
            });
        let kid = std::env::var("JOULEDB_PPD_SIGNING_KID")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "jouledb-scholar-ppd-node-v1".to_string());
        let loaded_store = match jms1_path.as_deref() {
            Some(p) if p.exists() => match DeformableAttractorStore::load_jms1_file(p) {
                Ok(s) => s,
                Err(e) => {
                    tracing::warn!("failed to load {}: {e} (starting empty)", p.display());
                    DeformableAttractorStore::new()
                }
            },
            _ => DeformableAttractorStore::new(),
        };
        let rt = Self {
            store: Arc::new(RwLock::new(loaded_store)),
            world_branches: Arc::new(RwLock::new(HashMap::new())),
            jms1_path,
            five_axis_claims: Arc::new(RwLock::new(
                joule_db_amorphic::scholar_morphic::MorphicClaimStore::new(),
            )),
            rapl_channels: Arc::new(RaplSysfsChannel::discover()),
            signing_key: Arc::new(SigningKey::from_bytes(&seed_bytes)),
            signing_kid: Arc::new(kid),
            cose_envelopes: Arc::new(RwLock::new(HashMap::new())),
        };
        rt
    }

    /// Lazy 5th-sort `FORK WORLD` hook: `0 ns` fast-path when parent morphic store is empty!
    pub fn fork_world_morphic(&self, parent: &str, child: &str) {
        if child.eq_ignore_ascii_case("main") {
            return;
        }
        let parent_snap = if parent.eq_ignore_ascii_case("main") {
            self.store
                .read()
                .ok()
                .filter(|g| g.state_count() > 0)
                .map(|g| g.clone())
        } else {
            self.world_branches
                .read()
                .ok()
                .and_then(|m| m.get(parent).cloned())
                .or_else(|| {
                    self.store
                        .read()
                        .ok()
                        .filter(|g| g.state_count() > 0)
                        .map(|g| g.clone())
                })
        };
        if let Some(snap) = parent_snap
            && let Ok(mut wmap) = self.world_branches.write()
        {
            wmap.insert(child.to_string(), snap);
        }
    }

    pub fn morphic_root_for_world(&self, world: &str) -> String {
        if !world.eq_ignore_ascii_case("main")
            && let Ok(wmap) = self.world_branches.read()
            && let Some(ws) = wmap.get(world)
        {
            return ws.morphic_state_root_hex();
        }
        self.store
            .read()
            .map(|g| g.morphic_state_root_hex())
            .unwrap_or_else(|_| "0".repeat(64))
    }

    pub fn diff_world_morphic(&self, world: &str, parent: &str) -> (usize, String) {
        let cur_root = self.morphic_root_for_world(world);
        let Ok(wmap) = self.world_branches.read() else {
            return (0, cur_root);
        };
        let Some(ws) = wmap.get(world) else {
            return (0, cur_root);
        };
        let parent_count = if parent.eq_ignore_ascii_case("main") {
            self.store.read().map(|g| g.state_count()).unwrap_or(0)
        } else {
            wmap.get(parent).map(|p| p.state_count()).unwrap_or(0)
        };
        (ws.state_count().saturating_sub(parent_count), cur_root)
    }

    /// Commutative 5th-sort `MERGE WORLD` hook (`non_arbiter = true`, content-addressed set union).
    pub fn merge_world_morphic(&self, source_world: &str, target_world: &str) -> (usize, String) {
        let src_opt = self
            .world_branches
            .read()
            .ok()
            .and_then(|m| m.get(source_world).cloned());
        let Some(src_store) = src_opt else {
            return (0, self.morphic_root_for_world(target_world));
        };
        if target_world.eq_ignore_ascii_case("main") {
            if let Ok(mut main_g) = self.store.write() {
                let rep = main_g.merge_from(&src_store);
                if let Some(ref p) = self.jms1_path {
                    let _ = main_g.save_jms1_file(p);
                }
                return (rep.merged_new_states, rep.target_morphic_root_hex);
            }
        } else if let Ok(mut wmap) = self.world_branches.write() {
            let base = self.store.read().map(|g| g.clone()).unwrap_or_default();
            let tgt = wmap.entry(target_world.to_string()).or_insert(base);
            let rep = tgt.merge_from(&src_store);
            return (rep.merged_new_states, rep.target_morphic_root_hex);
        }
        (0, self.morphic_root_for_world(target_world))
    }

    pub fn drop_world_morphic(&self, world: &str) {
        if !world.eq_ignore_ascii_case("main")
            && let Ok(mut wmap) = self.world_branches.write()
        {
            wmap.remove(world);
        }
    }

    /// Atomically checkpoint `main` into `morphic_distinction.jms1` (or an explicit override path).
    pub fn checkpoint_jms1(
        &self,
        custom_path: Option<&std::path::Path>,
    ) -> Result<JsonValue, String> {
        let guard = self
            .store
            .read()
            .map_err(|_| "ScholarMorphicRuntime lock poisoned".to_string())?;
        let target_path = custom_path
            .map(PathBuf::from)
            .or_else(|| self.jms1_path.clone())
            .unwrap_or_else(|| std::env::temp_dir().join("jouledb_morphic_distinction.jms1"));
        let bytes = guard.save_jms1_file(&target_path)?;
        let st = guard.status_snapshot();
        Ok(json!({
            "ok": true,
            "jms1_path": target_path.to_string_lossy(),
            "bytes_written": bytes,
            "status": st,
            "ppd_receipt_tag": PPD_RECEIPT_TAG,
            "provenance_posture": SELF_CHECKED_PROVENANCE_LABEL,
        }))
    }

    pub fn status_json(&self) -> Result<JsonValue, String> {
        let guard = self
            .store
            .read()
            .map_err(|_| "ScholarMorphicRuntime lock poisoned".to_string())?;
        let st = guard.status_snapshot();
        let branched_worlds = self.world_branches.read().map(|m| m.len()).unwrap_or(0);
        Ok(json!({
            "ok": true,
            "durable": self.jms1_path.is_some(),
            "jms1_path": self.jms1_path.as_ref().map(|p| p.to_string_lossy().to_string()),
            "branched_worlds": branched_worlds,
            "ppd_receipt_tag": PPD_RECEIPT_TAG,
            "provenance_posture": SELF_CHECKED_PROVENANCE_LABEL,
            "verifying_key_hex": self.verifying_key_hex(),
            "status": st,
        }))
    }

    #[must_use]
    pub fn five_axis_claims_handle(
        &self,
    ) -> Arc<RwLock<joule_db_amorphic::scholar_morphic::MorphicClaimStore>> {
        self.five_axis_claims.clone()
    }

    pub fn verifying_key_hex(&self) -> String {
        hex::encode(self.signing_key.verifying_key().to_bytes())
    }

    fn read_total_rapl_uj(&self) -> Option<Vec<u64>> {
        if self.rapl_channels.is_empty() {
            return None;
        }
        let mut vals = Vec::with_capacity(self.rapl_channels.len());
        for ch in self.rapl_channels.iter() {
            vals.push(ch.read_uj()?);
        }
        Some(vals)
    }

    fn diff_rapl_joules(&self, before: &[u64], after: &[u64]) -> f64 {
        let mut total_uj = 0u128;
        for ((ch, &b), &a) in self
            .rapl_channels
            .iter()
            .zip(before.iter())
            .zip(after.iter())
        {
            let d = if a >= b {
                a - b
            } else if ch.max_range_uj > b {
                (ch.max_range_uj - b).saturating_add(a)
            } else {
                0
            };
            total_uj += d as u128;
        }
        (total_uj as f64) * 1e-6
    }

    /// Execute a morphic distinction query, measuring physical RAPL package joules (`reported_j`)
    /// when readable on bare-metal Linux (optionally averaging across `calibrate_iters` `1..=256`
    /// passes when a single sub-millisecond pass falls below RAPL's ~`61 µJ` counter quantum),
    /// and sign an RFC 9052 `COSE_Sign1` (`scholar-jouledb-ppd/1`) receipt envelope.
    pub fn distinguish_metered(
        &self,
        query: &MorphicDistinctionQuery,
        calibrate_iters: usize,
    ) -> Result<MorphicDistinctionOutcome, String> {
        let (outcome, _env) = self.distinguish_metered_signed(query, calibrate_iters)?;
        Ok(outcome)
    }

    pub fn distinguish_metered_signed(
        &self,
        query: &MorphicDistinctionQuery,
        calibrate_iters: usize,
    ) -> Result<(MorphicDistinctionOutcome, SignedDistinctionEnvelope), String> {
        let iters = calibrate_iters.clamp(1, 256);
        let outcome = {
            let mut guard = self
                .store
                .write()
                .map_err(|_| "ScholarMorphicRuntime lock poisoned".to_string())?;

            // Measure physical RAPL package energy (`reported_j`) across pure read-only XNOR+POPCNT
            // attractor resonance passes before committing the single immutable receipt:
            let rapl_start = self.read_total_rapl_uj();
            let hw_sample: Option<(f64, &str)> = if let Some(ref b_uj) = rapl_start {
                let mut acc_bits = 0u64;
                let reps = iters.max(1);
                for _ in 0..reps {
                    acc_bits = acc_bits.wrapping_add(guard.dry_probe_resonance(query));
                }
                std::hint::black_box(acc_bits);
                if let Some(a_uj) = self.read_total_rapl_uj() {
                    let delta_j = self.diff_rapl_joules(b_uj, &a_uj) / (reps as f64);
                    if delta_j > 0.0 {
                        Some((delta_j, "rapl-package"))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            guard.distinguish(query, hw_sample)
        };

        let envelope = self.sign_outcome_cose(&outcome)?;
        if let Ok(mut map) = self.cose_envelopes.write() {
            map.insert(outcome.receipt.receipt_id.clone(), envelope.clone());
        }
        Ok((outcome, envelope))
    }

    fn sign_outcome_cose(
        &self,
        outcome: &MorphicDistinctionOutcome,
    ) -> Result<SignedDistinctionEnvelope, String> {
        let r = &outcome.receipt;
        let claim_ids: Vec<String> = outcome.hits.iter().map(|h| h.content_cid.clone()).collect();
        let basin_id = outcome
            .hits
            .first()
            .map(|h| format!("basin:{}:{}", r.attractor_kind, h.basin_id))
            .unwrap_or_else(|| format!("basin:{}:empty", r.attractor_kind));
        let tx_time = chrono::DateTime::from_timestamp_millis(r.created_at_ms as i64)
            .unwrap_or_else(chrono::Utc::now)
            .to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
        let ledger_root: [u8; 32] = hex::decode(&r.merkle_root_hex)
            .ok()
            .and_then(|v| <[u8; 32]>::try_from(v.as_slice()).ok())
            .unwrap_or_else(|| *blake3::hash(r.merkle_root_hex.as_bytes()).as_bytes());
        let hologram_bytes = (outcome.hits.len().max(1) as u64) * 1280;
        let codebook_bytes = 384u64;
        let retracted_count = outcome
            .hits
            .iter()
            .filter(|h| h.verification_mask.to_ascii_lowercase().contains("retract"))
            .count() as u64;

        let mut ppd = CosePpdReceipt::new(
            r.query_text.clone(),
            basin_id,
            tx_time,
            &claim_ids,
            ledger_root,
            hologram_bytes,
            codebook_bytes,
            r.candidates_evaluated as u64,
            r.states_distinguished as u64,
            r.contradiction_dipoles_count as u64,
            retracted_count,
        );

        let est_pj_val = ((r.candidates_evaluated.max(1) as u64).saturating_mul(180)).max(1);
        if r.energy_evidence == "reported_j" {
            let rep_pj = ((r.energy_joules.max(0.0) * 1e12).round() as u64).max(1);
            ppd = ppd
                .with_reported_pj(rep_pj, r.energy_source.clone())
                .with_est_pj(est_pj_val);
        } else {
            let est_from_j = ((r.energy_joules.max(0.0) * 1e12).round() as u64).max(est_pj_val);
            ppd = ppd.with_est_pj(est_from_j);
        }

        let core_cbor = ppd.signed_core_cbor().map_err(|e| e.to_string())?;
        let cose_bytes = ppd
            .sign_cose(&self.signing_key, &self.signing_kid)
            .map_err(|e| e.to_string())?;
        Ok(SignedDistinctionEnvelope {
            receipt_id: r.receipt_id.clone(),
            ppd_receipt_tag: PPD_RECEIPT_TAG.to_string(),
            provenance_posture: SELF_CHECKED_PROVENANCE_LABEL.to_string(),
            kid: (*self.signing_kid).clone(),
            verifying_key_hex: self.verifying_key_hex(),
            claim_root_hex: hex::encode(ppd.claim_root),
            core_blake3_hex: hex::encode(blake3::hash(&core_cbor).as_bytes()),
            cose_blake3_hex: hex::encode(blake3::hash(&cose_bytes).as_bytes()),
            cose_sign1_hex: hex::encode(&cose_bytes),
            non_arbiter: ppd.non_arbiter,
            unmetered: ppd.unmetered,
            measured_pj: ppd.measured_pj,
            reported_pj: ppd.reported_pj,
            est_pj: ppd.est_pj,
        })
    }

    pub fn verify_cose_hex(
        &self,
        cose_sign1_hex: &str,
        verifying_key_hex: Option<&str>,
    ) -> Result<JsonValue, String> {
        let cose_bytes = hex::decode(cose_sign1_hex.trim())
            .map_err(|e| format!("invalid cose_sign1_hex: {e}"))?;
        let vk: VerifyingKey = match verifying_key_hex.map(str::trim).filter(|s| !s.is_empty()) {
            Some(vk_hex) => {
                let raw =
                    hex::decode(vk_hex).map_err(|e| format!("invalid verifying_key_hex: {e}"))?;
                let arr: [u8; 32] = raw
                    .as_slice()
                    .try_into()
                    .map_err(|_| "verifying_key_hex must decode to 32 Ed25519 bytes".to_string())?;
                VerifyingKey::from_bytes(&arr)
                    .map_err(|e| format!("invalid Ed25519 public key: {e}"))?
            }
            None => self.signing_key.verifying_key(),
        };
        let (decoded, kid) =
            verify_ppd_cose_sign1_with_kid(&cose_bytes, &vk).map_err(|e| e.to_string())?;
        Ok(json!({
            "ok": true,
            "valid": true,
            "ppd_receipt_tag": PPD_RECEIPT_TAG,
            "provenance_posture": SELF_CHECKED_PROVENANCE_LABEL,
            "kid": kid,
            "verifying_key_hex": hex::encode(vk.to_bytes()),
            "claim_root_hex": hex::encode(decoded.claim_root),
            "ledger_root_hex": hex::encode(decoded.ledger_root),
            "non_arbiter": decoded.non_arbiter,
            "unmetered": decoded.unmetered,
            "measured_j": decoded.measured_j(),
            "reported_j": decoded.reported_j(),
            "est_j": decoded.est_j(),
            "reported_uj_per_distinction": decoded.reported_uj_per_distinction(),
            "est_uj_per_distinction": decoded.est_uj_per_distinction(),
            "decoded_receipt": decoded,
        }))
    }

    pub fn conformance_vector_json() -> Result<JsonValue, String> {
        let sk = SigningKey::from_bytes(&[7u8; 32]);
        let vk = sk.verifying_key();
        let kid = "scholar-jouledb-conformance-v1";
        let receipt = golden_conformance_receipt_v1();
        let core_cbor = receipt.signed_core_cbor().map_err(|e| e.to_string())?;
        let cose_bytes = receipt.sign_cose(&sk, kid).map_err(|e| e.to_string())?;
        let (verified, verified_kid) =
            verify_ppd_cose_sign1_with_kid(&cose_bytes, &vk).map_err(|e| e.to_string())?;
        Ok(json!({
            "ok": true,
            "ppd_receipt_tag": PPD_RECEIPT_TAG,
            "provenance_posture": SELF_CHECKED_PROVENANCE_LABEL,
            "kid": verified_kid,
            "verifying_key_hex": hex::encode(vk.to_bytes()),
            "claim_root_hex": hex::encode(receipt.claim_root),
            "core_blake3_hex": hex::encode(blake3::hash(&core_cbor).as_bytes()),
            "cose_blake3_hex": hex::encode(blake3::hash(&cose_bytes).as_bytes()),
            "cose_byte_len": cose_bytes.len(),
            "cose_sign1_hex": hex::encode(&cose_bytes),
            "self_verified": verified == receipt,
            "non_arbiter": receipt.non_arbiter,
            "receipt": receipt,
        }))
    }

    pub fn ingest_json_dispatch(
        &self,
        req: &ScholarIngestHttpRequest,
    ) -> Result<SeamIngestReport, String> {
        let apply_on_store =
            |guard: &mut DeformableAttractorStore| -> Result<SeamIngestReport, String> {
                match req.seam.trim().to_ascii_lowercase().as_str() {
                    "scholar_ask" | "scholar" | "commons" => {
                        let payload = req.payload.as_ref().ok_or_else(|| {
                            "missing `payload` JSON for `scholar_ask` seam".to_string()
                        })?;
                        Ok(guard.ingest_scholar_ask_json(payload))
                    }
                    "podcast_rss" | "rss" | "radio_rss" => {
                        let xml = req.raw_text.as_deref().ok_or_else(|| {
                            "missing `raw_text` XML for `podcast_rss` seam".to_string()
                        })?;
                        Ok(guard.ingest_podcast_rss_xml(xml))
                    }
                    "webvtt" | "vtt" => {
                        let vtt = req
                            .raw_text
                            .as_deref()
                            .ok_or_else(|| "missing `raw_text` for `webvtt` seam".to_string())?;
                        let media_id = req.media_id.as_deref().unwrap_or("webvtt_stream");
                        let base_uri = req
                            .base_uri
                            .as_deref()
                            .unwrap_or("https://research.openie.dev/radio/");
                        let owner = req
                            .channel_owner
                            .as_deref()
                            .unwrap_or("OpenIE Research Radio");
                        let dur_ms = req.media_duration_ms.unwrap_or(0);
                        Ok(guard.ingest_webvtt_transcript(media_id, base_uri, owner, dur_ms, vtt))
                    }
                    "bilibili" | "bilibili_wild" => {
                        let payload = req.payload.as_ref().ok_or_else(|| {
                            "missing `payload` JSON for `bilibili` seam".to_string()
                        })?;
                        Ok(guard.ingest_bilibili_seam_json(payload))
                    }
                    "openie_tv" | "tv" | "wai_tv" => {
                        let payload = req.payload.as_ref().ok_or_else(|| {
                            "missing `payload` JSON for `openie_tv` seam".to_string()
                        })?;
                        Ok(guard.ingest_openie_tv_seam_json(payload))
                    }
                    "claims" | "raw" | "" => {
                        let mut ingested_new = 0usize;
                        let mut dedup = 0usize;
                        let mut sample_cids = Vec::new();
                        for c in &req.claims {
                            let (cid, is_new, _) = guard.ingest_state(c.clone());
                            if is_new {
                                ingested_new += 1;
                            } else {
                                dedup += 1;
                            }
                            if sample_cids.len() < 5 {
                                sample_cids.push(cid);
                            }
                        }
                        let frustrated_basins = guard
                            .basin_summaries()
                            .iter()
                            .filter(|b| b.frustration_index > 0.0)
                            .count();
                        Ok(SeamIngestReport {
                            seam: "claims".to_string(),
                            ingested_new,
                            deduplicated_existing: dedup,
                            total_states_in_store: guard.state_count(),
                            active_basins: guard.active_basin_count(),
                            frustrated_basins,
                            sample_content_cids: sample_cids,
                        })
                    }
                    other => Err(format!(
                        "unsupported seam `{other}` (expected `scholar_ask`, `podcast_rss`, `webvtt`, `bilibili`, `openie_tv`, or `claims`)"
                    )),
                }
            };

        if let Some(w) = req
            .world
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("main"))
        {
            let base_snap = self
                .store
                .read()
                .map(|g| g.clone())
                .map_err(|_| "ScholarMorphicRuntime lock poisoned".to_string())?;
            let mut wmap = self
                .world_branches
                .write()
                .map_err(|_| "ScholarMorphicRuntime world_branches lock poisoned".to_string())?;
            let ws = wmap.entry(w.to_string()).or_insert(base_snap);
            return apply_on_store(ws);
        }

        let mut guard = self
            .store
            .write()
            .map_err(|_| "ScholarMorphicRuntime lock poisoned".to_string())?;
        apply_on_store(&mut guard)
    }

    /// Expose `sys_morphic_claims`, `sys_distinction_receipts`, `sys_morphic_basins`, and `sys_morphic_status` directly to SQL!
    pub fn try_virtual_table(&self, name: &str) -> Option<(Vec<String>, Vec<Vec<JsonValue>>)> {
        let clean = name
            .trim()
            .trim_matches('"')
            .strip_prefix("public.")
            .unwrap_or(name.trim().trim_matches('"'))
            .to_ascii_lowercase();
        match clean.as_str() {
            "sys_morphic_claims" => Some(self.virtual_table_claims()),
            "sys_distinction_receipts" => Some(self.virtual_table_receipts()),
            "sys_morphic_basins" => Some(self.virtual_table_basins()),
            "sys_morphic_status" => Some(self.virtual_table_status()),
            _ => None,
        }
    }

    pub fn virtual_table_status(&self) -> (Vec<String>, Vec<Vec<JsonValue>>) {
        let cols = vec![
            "durable".into(),
            "total_states".into(),
            "active_basins".into(),
            "coarse_roots_active".into(),
            "mitotic_roots_split".into(),
            "mitotic_splits_total".into(),
            "frustrated_basins".into(),
            "receipts_total".into(),
            "accessible_tv_states".into(),
            "eu_ai_act_art50_states".into(),
            "branched_worlds".into(),
            "morphic_state_root_hex".into(),
            "receipt_merkle_root_hex".into(),
        ];
        let branched = self.world_branches.read().map(|m| m.len()).unwrap_or(0);
        let rows = match self.store.read() {
            Ok(g) => {
                let st = g.status_snapshot();
                vec![vec![
                    json!(self.jms1_path.is_some()),
                    json!(st.total_states),
                    json!(st.active_basins),
                    json!(st.coarse_roots_active),
                    json!(st.mitotic_roots_split),
                    json!(st.mitotic_splits_total),
                    json!(st.frustrated_basins),
                    json!(st.receipts_total),
                    json!(st.accessible_tv_states),
                    json!(st.eu_ai_act_art50_states),
                    json!(branched),
                    json!(st.morphic_state_root_hex),
                    json!(st.receipt_merkle_root_hex),
                ]]
            }
            Err(_) => Vec::new(),
        };
        (cols, rows)
    }

    pub fn virtual_table_claims(&self) -> (Vec<String>, Vec<Vec<JsonValue>>) {
        let cols = vec![
            "content_cid".into(),
            "basin_id".into(),
            "seam".into(),
            "media_id".into(),
            "modality".into(),
            "speaker".into(),
            "channel_owner".into(),
            "t_start_ms".into(),
            "t_end_ms".into(),
            "polarity".into(),
            "verification_mask".into(),
            "citation_uri".into(),
            "quote".into(),
        ];
        let rows = match self.store.read() {
            Ok(g) => g
                .states()
                .iter()
                .map(|s| {
                    vec![
                        json!(s.content_cid),
                        json!(s.basin_id),
                        json!(s.seam),
                        json!(s.media_id),
                        json!(s.modality.as_str()),
                        json!(s.speaker),
                        json!(s.channel_owner),
                        json!(s.t_start_ms),
                        json!(s.t_end_ms),
                        json!(format!("{:?}", s.polarity)),
                        json!(s.verification_mask),
                        json!(s.citation_uri),
                        json!(s.quote),
                    ]
                })
                .collect(),
            Err(_) => Vec::new(),
        };
        (cols, rows)
    }

    pub fn virtual_table_receipts(&self) -> (Vec<String>, Vec<Vec<JsonValue>>) {
        let cols = vec![
            "receipt_id".into(),
            "query_text".into(),
            "attractor_kind".into(),
            "pool_states_total".into(),
            "basins_probed".into(),
            "candidates_evaluated".into(),
            "states_distinguished".into(),
            "states_eliminated".into(),
            "distinction_bits".into(),
            "energy_evidence".into(),
            "energy_source".into(),
            "energy_joules".into(),
            "joules_per_state_distinguished".into(),
            "joules_per_distinction_bit".into(),
            "landauer_multiple".into(),
            "refusal_visibility_ratio".into(),
            "contradiction_dipoles_count".into(),
            "receipt_blake3".into(),
            "merkle_root_hex".into(),
            "created_at_ms".into(),
            "ppd_receipt_tag".into(),
            "provenance_posture".into(),
            "cose_blake3_hex".into(),
            "cose_sign1_hex".into(),
        ];
        let env_map = self
            .cose_envelopes
            .read()
            .map(|m| m.clone())
            .unwrap_or_default();
        let rows = match self.store.read() {
            Ok(g) => g
                .receipts()
                .iter()
                .map(|r| {
                    let env = env_map.get(&r.receipt_id);
                    vec![
                        json!(r.receipt_id),
                        json!(r.query_text),
                        json!(r.attractor_kind),
                        json!(r.pool_states_total),
                        json!(r.basins_probed),
                        json!(r.candidates_evaluated),
                        json!(r.states_distinguished),
                        json!(r.states_eliminated),
                        json!(r.distinction_bits),
                        json!(r.energy_evidence),
                        json!(r.energy_source),
                        json!(r.energy_joules),
                        json!(r.joules_per_state_distinguished),
                        json!(r.joules_per_distinction_bit),
                        json!(r.landauer_multiple),
                        json!(r.refusal_visibility_ratio),
                        json!(r.contradiction_dipoles_count),
                        json!(r.receipt_blake3),
                        json!(r.merkle_root_hex),
                        json!(r.created_at_ms),
                        json!(PPD_RECEIPT_TAG),
                        json!(SELF_CHECKED_PROVENANCE_LABEL),
                        json!(env.map(|e| e.cose_blake3_hex.as_str())),
                        json!(env.map(|e| e.cose_sign1_hex.as_str())),
                    ]
                })
                .collect(),
            Err(_) => Vec::new(),
        };
        (cols, rows)
    }

    pub fn virtual_table_basins(&self) -> (Vec<String>, Vec<Vec<JsonValue>>) {
        let cols = vec![
            "basin_id".into(),
            "member_count".into(),
            "mean_well_depth".into(),
            "frustration_index".into(),
            "affirmative_count".into(),
            "negative_count".into(),
            "contested_count".into(),
            "sketch_popcnt".into(),
            "total_deformations".into(),
        ];
        let rows = match self.store.read() {
            Ok(g) => g
                .basin_summaries()
                .into_iter()
                .map(|b| {
                    vec![
                        json!(b.basin_id),
                        json!(b.member_count),
                        json!(b.mean_well_depth),
                        json!(b.frustration_index),
                        json!(b.affirmative_count),
                        json!(b.negative_count),
                        json!(b.contested_count),
                        json!(b.sketch_popcnt),
                        json!(b.total_deformations),
                    ]
                })
                .collect(),
            Err(_) => Vec::new(),
        };
        (cols, rows)
    }
}

// ============================================================================
// Native SQL Surface (`MORPHIC INGEST ...`, `MORPHIC DISTINGUISH ...`, `SHOW DISTINCTION RECEIPTS`)
// ============================================================================

pub fn is_morphic_sql(sql: &str) -> bool {
    let trimmed = sql.trim_start();
    let up: String = trimmed
        .chars()
        .take(32)
        .collect::<String>()
        .to_ascii_uppercase();
    up.starts_with("MORPHIC ")
        || up.starts_with("SHOW DISTINCTION RECEIPTS")
        || up.starts_with("SHOW MORPHIC BASINS")
        || up.starts_with("SHOW MORPHIC STATUS")
        || up.starts_with("SHOW SCHOLAR CONFORMANCE")
}

pub fn execute_morphic_sql(
    rt: &ScholarMorphicRuntime,
    sql: &str,
    start: Instant,
) -> Result<QueryResponse, QueryErrorResponse> {
    let trimmed = sql.trim().trim_end_matches(';').trim();
    let upper = trimmed.to_ascii_uppercase();

    if upper.starts_with("SHOW DISTINCTION RECEIPTS") {
        let (columns, rows) = rt.virtual_table_receipts();
        return Ok(ok_query_resp(
            columns,
            rows,
            None,
            start.elapsed().as_millis() as u64,
            None,
        ));
    }
    if upper.starts_with("SHOW MORPHIC BASINS") {
        let (columns, rows) = rt.virtual_table_basins();
        return Ok(ok_query_resp(
            columns,
            rows,
            None,
            start.elapsed().as_millis() as u64,
            None,
        ));
    }
    if upper.starts_with("SHOW MORPHIC STATUS") {
        let (columns, rows) = rt.virtual_table_status();
        return Ok(ok_query_resp(
            columns,
            rows,
            None,
            start.elapsed().as_millis() as u64,
            None,
        ));
    }
    if upper.starts_with("MORPHIC CHECKPOINT") {
        let tail = trimmed
            .get("MORPHIC CHECKPOINT".len()..)
            .unwrap_or("")
            .trim();
        let custom_p = extract_first_single_quoted(tail).map(PathBuf::from);
        let ck = rt
            .checkpoint_jms1(custom_p.as_deref())
            .map_err(|e| QueryErrorResponse::execution_error(&e))?;
        let cols = vec![
            "jms1_path".into(),
            "bytes_written".into(),
            "total_states".into(),
            "mitotic_splits_total".into(),
            "morphic_state_root_hex".into(),
        ];
        let rows = vec![vec![
            ck["jms1_path"].clone(),
            ck["bytes_written"].clone(),
            ck["status"]["total_states"].clone(),
            ck["status"]["mitotic_splits_total"].clone(),
            ck["status"]["morphic_state_root_hex"].clone(),
        ]];
        return Ok(ok_query_resp(
            cols,
            rows,
            None,
            start.elapsed().as_millis() as u64,
            None,
        ));
    }
    if upper.starts_with("SHOW SCHOLAR CONFORMANCE") {
        let v = ScholarMorphicRuntime::conformance_vector_json()
            .map_err(|e| QueryErrorResponse::execution_error(&e))?;
        let cols = vec![
            "ppd_receipt_tag".into(),
            "provenance_posture".into(),
            "verifying_key_hex".into(),
            "claim_root_hex".into(),
            "core_blake3_hex".into(),
            "cose_blake3_hex".into(),
            "cose_byte_len".into(),
            "self_verified".into(),
        ];
        let rows = vec![vec![
            v["ppd_receipt_tag"].clone(),
            v["provenance_posture"].clone(),
            v["verifying_key_hex"].clone(),
            v["claim_root_hex"].clone(),
            v["core_blake3_hex"].clone(),
            v["cose_blake3_hex"].clone(),
            v["cose_byte_len"].clone(),
            v["self_verified"].clone(),
        ]];
        return Ok(ok_query_resp(
            cols,
            rows,
            None,
            start.elapsed().as_millis() as u64,
            None,
        ));
    }

    if let Some(rest_idx) = find_prefix_ci(trimmed, "MORPHIC VERIFY ") {
        let rest = trimmed[rest_idx..].trim();
        let cose_hex = extract_first_single_quoted(rest).ok_or_else(|| {
            QueryErrorResponse::syntax_error(
                "MORPHIC VERIFY expects a single-quoted COSE_Sign1 hex string",
                1,
                1,
            )
        })?;
        let tail = after_first_single_quoted(rest);
        let key_opt = if find_prefix_ci(tail.trim_start(), "KEY ").is_some() {
            extract_first_single_quoted(&tail)
        } else {
            None
        };
        let verified = rt
            .verify_cose_hex(&cose_hex, key_opt.as_deref())
            .map_err(|e| QueryErrorResponse::execution_error(&e))?;
        let cols = vec![
            "valid".into(),
            "ppd_receipt_tag".into(),
            "provenance_posture".into(),
            "kid".into(),
            "verifying_key_hex".into(),
            "claim_root_hex".into(),
            "non_arbiter".into(),
            "unmetered".into(),
            "reported_j".into(),
            "est_j".into(),
        ];
        let rows = vec![vec![
            verified["valid"].clone(),
            verified["ppd_receipt_tag"].clone(),
            verified["provenance_posture"].clone(),
            verified["kid"].clone(),
            verified["verifying_key_hex"].clone(),
            verified["claim_root_hex"].clone(),
            verified["non_arbiter"].clone(),
            verified["unmetered"].clone(),
            verified["reported_j"].clone(),
            verified["est_j"].clone(),
        ]];
        return Ok(ok_query_resp(
            cols,
            rows,
            None,
            start.elapsed().as_millis() as u64,
            None,
        ));
    }

    if let Some(rest_idx) = find_prefix_ci(trimmed, "MORPHIC INGEST ") {
        let rest = trimmed[rest_idx..].trim();
        let (kind_tok, after_kind) = split_first_word(rest);
        let lit = extract_first_single_quoted(after_kind).ok_or_else(|| {
            QueryErrorResponse::syntax_error(
                "MORPHIC INGEST expects a single-quoted payload literal",
                1,
                1,
            )
        })?;
        let mut req = match kind_tok.to_ascii_uppercase().as_str() {
            "SCHOLAR" | "SCHOLAR_ASK" | "COMMONS" => {
                let v: JsonValue = serde_json::from_str(&lit).map_err(|e| {
                    QueryErrorResponse::syntax_error(&format!("invalid SCHOLAR JSON: {e}"), 1, 1)
                })?;
                ScholarIngestHttpRequest {
                    seam: "scholar_ask".into(),
                    payload: Some(v),
                    ..Default::default()
                }
            }
            "RSS" | "PODCAST_RSS" => ScholarIngestHttpRequest {
                seam: "podcast_rss".into(),
                raw_text: Some(lit),
                ..Default::default()
            },
            "WEBVTT" | "VTT" => ScholarIngestHttpRequest {
                seam: "webvtt".into(),
                raw_text: Some(lit),
                ..Default::default()
            },
            "BILIBILI" => {
                let v: JsonValue = serde_json::from_str(&lit).map_err(|e| {
                    QueryErrorResponse::syntax_error(&format!("invalid BILIBILI JSON: {e}"), 1, 1)
                })?;
                ScholarIngestHttpRequest {
                    seam: "bilibili".into(),
                    payload: Some(v),
                    ..Default::default()
                }
            }
            "TV" | "OPENIE_TV" | "WAI_TV" => {
                let v: JsonValue = serde_json::from_str(&lit).map_err(|e| {
                    QueryErrorResponse::syntax_error(&format!("invalid OPENIE_TV JSON: {e}"), 1, 1)
                })?;
                ScholarIngestHttpRequest {
                    seam: "openie_tv".into(),
                    payload: Some(v),
                    ..Default::default()
                }
            }
            "STATE" | "CLAIM" | "CLAIMS" => {
                if lit.trim_start().starts_with('[') {
                    let arr: Vec<MorphicClaimInput> = serde_json::from_str(&lit).map_err(|e| {
                        QueryErrorResponse::syntax_error(
                            &format!("invalid CLAIMS JSON array: {e}"),
                            1,
                            1,
                        )
                    })?;
                    ScholarIngestHttpRequest {
                        seam: "claims".into(),
                        claims: arr,
                        ..Default::default()
                    }
                } else {
                    let one: MorphicClaimInput = serde_json::from_str(&lit).map_err(|e| {
                        QueryErrorResponse::syntax_error(&format!("invalid STATE JSON: {e}"), 1, 1)
                    })?;
                    ScholarIngestHttpRequest {
                        seam: "claims".into(),
                        claims: vec![one],
                        ..Default::default()
                    }
                }
            }
            other => {
                return Err(QueryErrorResponse::syntax_error(
                    &format!("unknown MORPHIC INGEST target `{other}`"),
                    1,
                    1,
                ));
            }
        };

        let tail_after = after_first_single_quoted(after_kind);
        let tail_toks: Vec<&str> = tail_after.split_whitespace().collect();
        for win in tail_toks.windows(3) {
            if win[0].eq_ignore_ascii_case("IN") && win[1].eq_ignore_ascii_case("WORLD") {
                req.world = Some(win[2].trim_matches('\'').trim_matches('"').to_string());
                break;
            }
        }

        let rep = rt
            .ingest_json_dispatch(&req)
            .map_err(|e| QueryErrorResponse::execution_error(&e))?;
        let cols = vec![
            "seam".into(),
            "ingested_new".into(),
            "deduplicated_existing".into(),
            "total_states_in_store".into(),
            "active_basins".into(),
            "frustrated_basins".into(),
        ];
        let rows = vec![vec![
            json!(rep.seam),
            json!(rep.ingested_new),
            json!(rep.deduplicated_existing),
            json!(rep.total_states_in_store),
            json!(rep.active_basins),
            json!(rep.frustrated_basins),
        ]];
        return Ok(ok_query_resp(
            cols,
            rows,
            Some(rep.ingested_new),
            start.elapsed().as_millis() as u64,
            None,
        ));
    }

    if let Some(rest_idx) = find_prefix_ci(trimmed, "MORPHIC DISTINGUISH ") {
        let rest = trimmed[rest_idx..].trim();
        let query_text = extract_first_single_quoted(rest).ok_or_else(|| {
            QueryErrorResponse::syntax_error(
                "MORPHIC DISTINGUISH expects a single-quoted query string",
                1,
                1,
            )
        })?;
        let tail = after_first_single_quoted(rest);
        let limit = parse_uint_clause(&tail, "LIMIT").unwrap_or(8);
        let calibrate = parse_uint_clause(&tail, "CALIBRATE").unwrap_or(1);

        let out = rt
            .distinguish_metered(
                &MorphicDistinctionQuery {
                    query_text,
                    limit: Some(limit),
                    ..Default::default()
                },
                calibrate,
            )
            .map_err(|e| QueryErrorResponse::execution_error(&e))?;

        let cols = vec![
            "content_cid".into(),
            "basin_id".into(),
            "seam".into(),
            "speaker".into(),
            "t_start_ms".into(),
            "distinction_score".into(),
            "polarity".into(),
            "citation_uri".into(),
            "quote".into(),
            "receipt_id".into(),
            "joules_per_state_distinguished".into(),
            "joules_per_distinction_bit".into(),
            "energy_evidence".into(),
        ];
        let r = &out.receipt;
        let rows: Vec<Vec<JsonValue>> = out
            .hits
            .iter()
            .map(|h| {
                vec![
                    json!(h.content_cid),
                    json!(h.basin_id),
                    json!(h.seam),
                    json!(h.speaker),
                    json!(h.t_start_ms),
                    json!(h.distinction_score),
                    json!(format!("{:?}", h.polarity)),
                    json!(h.citation_uri),
                    json!(h.quote),
                    json!(r.receipt_id),
                    json!(r.joules_per_state_distinguished),
                    json!(r.joules_per_distinction_bit),
                    json!(r.energy_evidence),
                ]
            })
            .collect();
        return Ok(ok_query_resp(
            cols,
            rows,
            None,
            start.elapsed().as_millis() as u64,
            Some(r.energy_joules),
        ));
    }

    Err(QueryErrorResponse::syntax_error(
        "unrecognized MORPHIC statement (expected MORPHIC INGEST ..., MORPHIC DISTINGUISH ..., SHOW DISTINCTION RECEIPTS, or SHOW MORPHIC BASINS)",
        1,
        1,
    ))
}

fn ok_query_resp(
    columns: Vec<String>,
    rows: Vec<Vec<JsonValue>>,
    affected_rows: Option<usize>,
    execution_time_ms: u64,
    energy_joules: Option<f64>,
) -> QueryResponse {
    QueryResponse {
        columns,
        rows,
        affected_rows,
        execution_time_ms,
        truncated: false,
        warnings: Vec::new(),
        energy_joules,
        power_watts: None,
        device_target: Some("cpu_amorphic_vsa".into()),
        algorithm_type: Some("deformable_attractor_morphic".into()),
        session_id: None,
        viz_hint: None,
        energy_receipt: None,
    }
}

fn find_prefix_ci(s: &str, prefix_upper: &str) -> Option<usize> {
    if s.len() < prefix_upper.len() {
        return None;
    }
    let head: String = s.chars().take(prefix_upper.chars().count()).collect();
    if head.to_ascii_uppercase() == prefix_upper {
        Some(head.len())
    } else {
        None
    }
}

fn split_first_word(s: &str) -> (&str, &str) {
    let trimmed = s.trim_start();
    match trimmed.find(char::is_whitespace) {
        Some(pos) => (&trimmed[..pos], trimmed[pos..].trim_start()),
        None => (trimmed, ""),
    }
}

fn extract_first_single_quoted(s: &str) -> Option<String> {
    let start = s.find('\'')?;
    let mut chars = s[start + 1..].chars().peekable();
    let mut out = String::new();
    while let Some(c) = chars.next() {
        if c == '\'' {
            if chars.peek() == Some(&'\'') {
                let _ = chars.next();
                out.push('\'');
            } else {
                return Some(out);
            }
        } else {
            out.push(c);
        }
    }
    None
}

fn after_first_single_quoted(s: &str) -> String {
    let Some(start) = s.find('\'') else {
        return String::new();
    };
    let bytes = s.as_bytes();
    let mut idx = start + 1;
    while idx < bytes.len() {
        if bytes[idx] == b'\'' {
            if idx + 1 < bytes.len() && bytes[idx + 1] == b'\'' {
                idx += 2;
                continue;
            }
            return s[idx + 1..].to_string();
        }
        idx += 1;
    }
    String::new()
}

fn parse_uint_clause(tail: &str, kw_upper: &str) -> Option<usize> {
    let toks: Vec<&str> = tail.split_whitespace().collect();
    for win in toks.windows(2) {
        if win[0].eq_ignore_ascii_case(kw_upper) {
            return win[1].parse::<usize>().ok();
        }
    }
    None
}

// ============================================================================
// HTTP REST Router (`/api/v1/scholar/*`)
// ============================================================================

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ScholarIngestHttpRequest {
    /// `"scholar_ask"` | `"podcast_rss"` | `"webvtt"` | `"bilibili"` | `"openie_tv"` | `"claims"`
    #[serde(default)]
    pub seam: String,
    /// Optional isolated `WorldCommit` branch name (`None` or `"main"` targets durable `main`).
    #[serde(default)]
    pub world: Option<String>,
    #[serde(default)]
    pub payload: Option<JsonValue>,
    #[serde(default)]
    pub raw_text: Option<String>,
    #[serde(default)]
    pub media_id: Option<String>,
    #[serde(default)]
    pub base_uri: Option<String>,
    #[serde(default)]
    pub channel_owner: Option<String>,
    #[serde(default)]
    pub media_duration_ms: Option<u64>,
    #[serde(default)]
    pub claims: Vec<MorphicClaimInput>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ScholarDistinguishHttpRequest {
    #[serde(flatten)]
    pub query: MorphicDistinctionQuery,
    /// Optional calibration pass count (`1..=256`) so sub-millisecond probes register hardware RAPL ticks.
    #[serde(default)]
    pub calibrate_iters: Option<usize>,
}

async fn handle_scholar_ingest(
    State(rt): State<Arc<ScholarMorphicRuntime>>,
    Json(req): Json<ScholarIngestHttpRequest>,
) -> impl IntoResponse {
    match rt.ingest_json_dispatch(&req) {
        Ok(report) => (
            StatusCode::OK,
            Json(json!({
                "ok": true,
                "report": report,
            })),
        ),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": err,
            })),
        ),
    }
}

async fn handle_scholar_distinguish(
    State(rt): State<Arc<ScholarMorphicRuntime>>,
    Json(req): Json<ScholarDistinguishHttpRequest>,
) -> impl IntoResponse {
    let cal = req.calibrate_iters.unwrap_or(1);
    match rt.distinguish_metered_signed(&req.query, cal) {
        Ok((outcome, cose_envelope)) => (
            StatusCode::OK,
            Json(json!({
                "ok": true,
                "hits": outcome.hits,
                "receipt": outcome.receipt,
                "cose_envelope": cose_envelope,
            })),
        ),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "ok": false,
                "error": err,
            })),
        ),
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ScholarVerifyHttpRequest {
    pub cose_sign1_hex: String,
    #[serde(default)]
    pub verifying_key_hex: Option<String>,
}

async fn handle_scholar_verify(
    State(rt): State<Arc<ScholarMorphicRuntime>>,
    Json(req): Json<ScholarVerifyHttpRequest>,
) -> impl IntoResponse {
    match rt.verify_cose_hex(&req.cose_sign1_hex, req.verifying_key_hex.as_deref()) {
        Ok(val) => (StatusCode::OK, Json(val)),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "valid": false,
                "error": err,
            })),
        ),
    }
}

async fn handle_scholar_conformance() -> impl IntoResponse {
    match ScholarMorphicRuntime::conformance_vector_json() {
        Ok(val) => (StatusCode::OK, Json(val)),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "ok": false,
                "error": err,
            })),
        ),
    }
}

async fn handle_scholar_list_receipts(
    State(rt): State<Arc<ScholarMorphicRuntime>>,
) -> impl IntoResponse {
    let env_map = rt
        .cose_envelopes
        .read()
        .map(|m| m.clone())
        .unwrap_or_default();
    match rt.store.read() {
        Ok(g) => {
            let mut cose_list: Vec<SignedDistinctionEnvelope> = env_map.into_values().collect();
            cose_list.sort_by(|a, b| a.receipt_id.cmp(&b.receipt_id));
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "ppd_receipt_tag": PPD_RECEIPT_TAG,
                    "provenance_posture": SELF_CHECKED_PROVENANCE_LABEL,
                    "verifying_key_hex": rt.verifying_key_hex(),
                    "count": g.receipts().len(),
                    "total_states_in_store": g.state_count(),
                    "active_basins": g.active_basin_count(),
                    "receipts": g.receipts(),
                    "cose_envelopes": cose_list,
                })),
            )
        }
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": "lock poisoned" })),
        ),
    }
}

async fn handle_scholar_list_basins(
    State(rt): State<Arc<ScholarMorphicRuntime>>,
) -> impl IntoResponse {
    match rt.store.read() {
        Ok(g) => {
            let basins = g.basin_summaries();
            let frustrated = basins.iter().filter(|b| b.frustration_index > 0.0).count();
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "total_states": g.state_count(),
                    "active_basins": basins.len(),
                    "frustrated_basins": frustrated,
                    "basins": basins,
                })),
            )
        }
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": "lock poisoned" })),
        ),
    }
}

fn parse_modality_tag(raw: Option<&str>) -> joule_db_amorphic::scholar_morphic::ModalityTag {
    use joule_db_amorphic::scholar_morphic::ModalityTag;
    match raw
        .unwrap_or("document")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "audio" | "spoken" => ModalityTag::Audio,
        "video" => ModalityTag::Video,
        "image" => ModalityTag::Image,
        "sensor3d" | "sensor_3d" | "physical_sensor" => ModalityTag::Sensor3D,
        "danmaku" | "danmaku_seam" | "bilibili" => ModalityTag::DanmakuSeam,
        "podcast" | "podcast_seam" | "rss" => ModalityTag::PodcastSeam,
        _ => ModalityTag::Document,
    }
}

fn parse_stance_polarity(raw: Option<&str>) -> joule_db_amorphic::scholar_morphic::StancePolarity {
    use joule_db_amorphic::scholar_morphic::StancePolarity;
    match raw
        .unwrap_or("observation")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "support" | "pro" | "affirm" => StancePolarity::Support,
        "challenge" | "con" | "dispute" | "oppose" => StancePolarity::Challenge,
        "synthesis" | "compare" => StancePolarity::Synthesis,
        "question" | "open_question" => StancePolarity::Question,
        _ => StancePolarity::Observation,
    }
}

fn parse_spatial_locator(
    val: Option<&JsonValue>,
) -> joule_db_amorphic::scholar_morphic::SpatialLocator {
    use joule_db_amorphic::scholar_morphic::SpatialLocator;
    let Some(v) = val else {
        return SpatialLocator::None;
    };
    if let Ok(loc) = serde_json::from_value::<SpatialLocator>(v.clone()) {
        if !matches!(loc, SpatialLocator::None) {
            return loc;
        }
    }
    if let Some(obj) = v.as_object() {
        if let Some(page) = obj.get("page").and_then(JsonValue::as_u64) {
            let region = obj
                .get("region")
                .and_then(JsonValue::as_str)
                .unwrap_or("body")
                .to_string();
            return SpatialLocator::PageRegion {
                page: page as u32,
                region,
            };
        }
        if let (Some(x0), Some(y0), Some(x1), Some(y1)) = (
            obj.get("x0").and_then(JsonValue::as_f64),
            obj.get("y0").and_then(JsonValue::as_f64),
            obj.get("x1").and_then(JsonValue::as_f64),
            obj.get("y1").and_then(JsonValue::as_f64),
        ) {
            return SpatialLocator::Bbox2D {
                x0: x0 as f32,
                y0: y0 as f32,
                x1: x1 as f32,
                y1: y1 as f32,
            };
        }
        if let (Some(x_mm), Some(y_mm), Some(z_mm)) = (
            obj.get("x_mm").and_then(JsonValue::as_i64),
            obj.get("y_mm").and_then(JsonValue::as_i64),
            obj.get("z_mm").and_then(JsonValue::as_i64),
        ) {
            let radius_mm = obj
                .get("radius_mm")
                .and_then(JsonValue::as_u64)
                .unwrap_or(100) as u32;
            return SpatialLocator::Struct3D {
                x_mm: x_mm as i32,
                y_mm: y_mm as i32,
                z_mm: z_mm as i32,
                radius_mm,
            };
        }
    }
    SpatialLocator::None
}

fn parse_freq_band(val: Option<&JsonValue>) -> Option<(u32, u32)> {
    let arr = val?.as_array()?;
    if arr.len() < 2 {
        return None;
    }
    let lo = arr[0].as_u64()? as u32;
    let hi = arr[1].as_u64()? as u32;
    Some((lo, hi.max(lo)))
}

fn parse_time_window(val: Option<&JsonValue>) -> Option<(u64, u64)> {
    let arr = val?.as_array()?;
    if arr.len() < 2 {
        return None;
    }
    let t0 = arr[0].as_u64()?;
    let t1 = arr[1].as_u64()?;
    Some((t0, t1.max(t0)))
}

/// Ingest optional 5-axis claims / Bilibili / Podcasting 2.0 seams and execute a 5-axis
/// (`Semantic ⊕ Time ⊕ Frequency ⊕ Spatial ⊕ Stance`) `MorphicClaimStore::distinguish` query.
pub fn execute_five_axis_distinguish_claims(
    store: &RwLock<joule_db_amorphic::scholar_morphic::MorphicClaimStore>,
    args: &JsonValue,
) -> Result<JsonValue, String> {
    use joule_db_amorphic::scholar_morphic::{
        BilibiliSeamPacket, MorphicClaimAtom, MorphicQuery, PodcastWaiSeamPacket, SpatialLocator,
    };

    let mut ingested_addresses: Vec<String> = Vec::new();
    let needs_write = args
        .get("claims")
        .and_then(JsonValue::as_array)
        .is_some_and(|a| !a.is_empty())
        || args.get("bilibili_seam").is_some_and(|v| !v.is_null())
        || args.get("podcast_seam").is_some_and(|v| !v.is_null())
        || args
            .get("retract_claim_ids")
            .and_then(JsonValue::as_array)
            .is_some_and(|a| !a.is_empty());

    if needs_write {
        let mut guard = store
            .write()
            .map_err(|_| "five-axis morphic claim store lock poisoned".to_string())?;
        if let Some(claims) = args.get("claims").and_then(JsonValue::as_array) {
            for (idx, item) in claims.iter().enumerate() {
                let quote = item
                    .get("quote")
                    .or_else(|| item.get("statement"))
                    .or_else(|| item.get("text"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .trim();
                if quote.is_empty() {
                    continue;
                }
                let claim_id = item
                    .get("claim_id")
                    .or_else(|| item.get("id"))
                    .and_then(JsonValue::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("claim:auto:{idx}"));
                let modality = parse_modality_tag(item.get("modality").and_then(JsonValue::as_str));
                let media_url = item
                    .get("media_url")
                    .or_else(|| item.get("citation"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("scholar://inline")
                    .to_string();
                let t_start_ms = item
                    .get("t_start_ms")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0);
                let t_end_ms = item
                    .get("t_end_ms")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or_else(|| t_start_ms.saturating_add(1_000));
                let speaker = item
                    .get("speaker")
                    .and_then(JsonValue::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string);
                let polarity =
                    parse_stance_polarity(item.get("stance_polarity").and_then(JsonValue::as_str));

                let mut atom = MorphicClaimAtom::new(
                    claim_id,
                    modality,
                    media_url,
                    t_start_ms,
                    t_end_ms,
                    quote.to_string(),
                    speaker,
                    polarity,
                );
                let band = parse_freq_band(item.get("frequency_band_hz"));
                let saliency = item
                    .get("saliency_score")
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(0.5);
                if band.is_some() || item.get("saliency_score").is_some() {
                    atom = atom.with_frequency(band, saliency);
                }
                let spatial = parse_spatial_locator(item.get("spatial"));
                if !matches!(spatial, SpatialLocator::None) {
                    atom = atom.with_spatial(spatial);
                }
                if let Some(grp) = item
                    .get("stance_group")
                    .and_then(JsonValue::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    atom = atom.with_stance_group(grp);
                }
                if let Some(contra) = item.get("contradicts").and_then(JsonValue::as_array) {
                    let ids: Vec<String> = contra
                        .iter()
                        .filter_map(JsonValue::as_str)
                        .map(str::to_string)
                        .collect();
                    if !ids.is_empty() {
                        atom = atom.with_contradicts(ids);
                    }
                }
                if let Some(ret) = item.get("retracted").and_then(JsonValue::as_bool) {
                    atom = atom.with_retracted(ret);
                }
                let addr = guard.ingest_atom(atom);
                ingested_addresses.push(addr.basin_id());
            }
        }
        if let Some(bili_val) = args.get("bilibili_seam").filter(|v| !v.is_null()) {
            let pkt: BilibiliSeamPacket = serde_json::from_value(bili_val.clone())
                .map_err(|e| format!("invalid bilibili_seam packet: {e}"))?;
            for addr in guard.ingest_bilibili_seam(&pkt) {
                ingested_addresses.push(addr.basin_id());
            }
        }
        if let Some(pod_val) = args.get("podcast_seam").filter(|v| !v.is_null()) {
            let pkt: PodcastWaiSeamPacket = serde_json::from_value(pod_val.clone())
                .map_err(|e| format!("invalid podcast_seam packet: {e}"))?;
            for addr in guard.ingest_podcast_wai_seam(&pkt) {
                ingested_addresses.push(addr.basin_id());
            }
        }
        if let Some(ret_ids) = args.get("retract_claim_ids").and_then(JsonValue::as_array) {
            for cid in ret_ids.iter().filter_map(JsonValue::as_str) {
                let _ = guard.mark_retracted(cid);
            }
        }
    }

    let query_text = args
        .get("query")
        .or_else(|| args.get("query_text"))
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    let top_k = args
        .get("top_k")
        .or_else(|| args.get("limit"))
        .and_then(JsonValue::as_u64)
        .unwrap_or(8)
        .clamp(1, 128) as usize;

    let mut mq = MorphicQuery::for_text(query_text, top_k);
    if let Some((t0, t1)) = parse_time_window(args.get("time_window_ms")) {
        let media = args
            .get("media_url")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        mq = mq.with_time(media, t0, t1);
    }
    mq.frequency_band_hz = parse_freq_band(args.get("frequency_band_hz"));
    mq.saliency_hint = args.get("saliency_hint").and_then(JsonValue::as_f64);
    let q_spatial = parse_spatial_locator(args.get("spatial"));
    if !matches!(q_spatial, SpatialLocator::None) {
        mq.spatial = Some(q_spatial);
    }
    if let Some(pol_str) = args
        .get("stance_polarity")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        let pol = parse_stance_polarity(Some(pol_str));
        let spk = args
            .get("speaker")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string);
        mq = mq.with_stance(pol, spk);
    }

    let guard = store
        .read()
        .map_err(|_| "five-axis morphic claim store lock poisoned".to_string())?;
    let outcome = guard.distinguish(&mq);
    let total_bytes = outcome.footprint.total_bytes();

    Ok(json!({
        "ok": true,
        "query_text": outcome.query_text,
        "basin_id": outcome.winning_basin_id,
        "winning_basin_id": outcome.winning_basin_id,
        "candidates_probed": outcome.candidates_probed,
        "states_distinguished": outcome.states_distinguished,
        "distinguished_claims": outcome.distinguished_claims,
        "contradictions_surfaced": outcome.contradictions_surfaced,
        "contradictions_surfaced_count": outcome.contradictions_surfaced.len(),
        "retracted_count": outcome.retracted_count,
        "non_arbiter": outcome.non_arbiter,
        "footprint": {
            "active_attractors": outcome.footprint.active_attractors,
            "subbasin_count": outcome.footprint.subbasin_count,
            "leaf_count": outcome.footprint.leaf_count,
            "hologram_bytes": outcome.footprint.hologram_bytes,
            "codebook_bytes": outcome.footprint.codebook_bytes,
            "materialized_leaf_bytes": outcome.footprint.materialized_leaf_bytes,
            "total_bytes": total_bytes,
        },
        "ingested_addresses": ingested_addresses,
        "estimated_probe_pj": outcome.estimated_probe_pj,
        "axes": ["semantic", "time", "frequency", "spatial", "stance"],
    }))
}

async fn handle_morphic_distinguish_claims_http(
    State(rt): State<Arc<ScholarMorphicRuntime>>,
    Json(body): Json<JsonValue>,
) -> impl IntoResponse {
    match execute_five_axis_distinguish_claims(&rt.five_axis_claims, &body) {
        Ok(res) => (StatusCode::OK, Json(res)),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": err })),
        ),
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
struct ScholarCheckpointHttpRequest {
    #[serde(default)]
    path: Option<String>,
}

async fn handle_scholar_checkpoint(
    State(rt): State<Arc<ScholarMorphicRuntime>>,
    body: Option<Json<ScholarCheckpointHttpRequest>>,
) -> impl IntoResponse {
    let custom_path = body
        .and_then(|Json(b)| b.path)
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    match rt.checkpoint_jms1(custom_path.as_deref()) {
        Ok(res) => (StatusCode::OK, Json(res)),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": err })),
        ),
    }
}

async fn handle_scholar_status(State(rt): State<Arc<ScholarMorphicRuntime>>) -> impl IntoResponse {
    match rt.status_json() {
        Ok(res) => (StatusCode::OK, Json(res)),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": err })),
        ),
    }
}

pub fn scholar_morphic_router(rt: Arc<ScholarMorphicRuntime>) -> Router {
    Router::new()
        .route("/api/v1/scholar/ingest", post(handle_scholar_ingest))
        .route(
            "/api/v1/scholar/distinguish",
            post(handle_scholar_distinguish),
        )
        .route("/api/v1/scholar/verify", post(handle_scholar_verify))
        .route(
            "/api/v1/scholar/conformance",
            get(handle_scholar_conformance),
        )
        .route(
            "/api/v1/scholar/checkpoint",
            post(handle_scholar_checkpoint),
        )
        .route("/api/v1/scholar/status", get(handle_scholar_status))
        .route(
            "/api/v1/scholar/receipts",
            get(handle_scholar_list_receipts),
        )
        .route("/api/v1/scholar/basins", get(handle_scholar_list_basins))
        .route(
            "/api/v1/morphic/distinguish",
            post(handle_morphic_distinguish_claims_http),
        )
        .with_state(rt)
}
