//! Cross-Repo `JCR-1` `COSE_Sign1` Price-Per-Distinction Receipt (`scholar-jouledb-ppd/1`).
//!
//! Wire-compatible byte-for-byte with `media-scholar::scholar-receipts` (RFC 9052 `COSE_Sign1`
//! Tag `18`, Ed25519 `alg = -8`, RFC 8949 §4.2.1 canonical deterministic CBOR `signed_core`).
//!
//! ## Orthogonal Energy & Non-Arbiter Contract
//! - `measured_pj` / `measured_j()`: **`None` unless an external hardware DC shunt** (e.g. INA226)
//!   physically metered the rails.
//! - `reported_pj` / `reported_j()`: OS / silicon telemetry counter (e.g. Linux RAPL, Apple IOReport).
//! - `est_pj` / `est_j()`: Analytical / LUT picojoule model.
//! - `unmetered`: Explicit boolean flag when no hardware or OS energy sensor was active.
//! - `non_arbiter`: Must ALWAYS be `true` — [`verify_ppd_cose_sign1`] rejects any envelope with
//!   `non_arbiter == false`.
//! - Self-signed receipts report posture as `"Signed Provenance · Self-Checked"`, NEVER bare `"Verified"`.

use crate::error::LedgerError;
use blake3::Hasher;
use ed25519_dalek::{Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Canonical `jc_receipt` schema discriminator for Scholar × JouleDB Price-Per-Distinction receipts.
pub const PPD_RECEIPT_TAG: &str = "scholar-jouledb-ppd/1";

/// Honest provenance badge for Ed25519 node-signed receipts without external hardware TEE attestation.
pub const SELF_CHECKED_PROVENANCE_LABEL: &str = "Signed Provenance · Self-Checked";

/// COSE algorithm identifier for EdDSA (`Ed25519`, RFC 9053 §2.2).
const COSE_ALG_EDDSA: i64 = -8;

/// COSE header label `1` (`alg`) and `4` (`kid`).
const COSE_HEADER_ALG: i64 = 1;
const COSE_HEADER_KID: i64 = 4;

/// COSE_Sign1 CBOR tag (`18`, RFC 9052 §2).
const COSE_SIGN1_TAG: u64 = 18;

pub type Result<T, E = PpdReceiptError> = core::result::Result<T, E>;

/// Errors produced when encoding, signing, or verifying a [`PricePerDistinctionReceipt`].
#[derive(Debug, Error)]
pub enum PpdReceiptError {
    #[error("CBOR encode error: {0}")]
    CborEncode(String),

    #[error("CBOR decode error: {0}")]
    CborDecode(String),

    #[error("Malformed COSE_Sign1 or PPD receipt: {0}")]
    Format(String),

    #[error("Ed25519 signature verification failed")]
    SignatureMismatch,

    #[error("Non-arbiter invariant violated: non_arbiter must be true")]
    ArbiterViolation,
}

impl From<PpdReceiptError> for LedgerError {
    fn from(err: PpdReceiptError) -> Self {
        LedgerError::ProofError(err.to_string())
    }
}

/// Cross-repo `scholar-jouledb-ppd/1` Price-Per-Distinction receipt payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PricePerDistinctionReceipt {
    pub query: String,
    pub basin_id: String,
    /// RFC 3339 UTC timestamp.
    pub tx_time: String,
    /// 32-byte `blake3_merkle_root` over lex-sorted committed claim IDs.
    pub claim_root: [u8; 32],
    /// 32-byte JouleDB ledger batch / Merkle root anchor.
    pub ledger_root: [u8; 32],
    /// Compact `1,280 * subbasins` hologram footprint in bytes.
    pub hologram_bytes: u64,
    /// Compact role/symbol codebook footprint in bytes.
    pub codebook_bytes: u64,
    /// Total attractor centroids + winning-basin leaves probed.
    pub candidates_probed: u64,
    /// Count of distinct claim states separated for the caller.
    pub states_distinguished: u64,
    /// Count of opposing/contradicting claims surfaced alongside primary matches.
    pub contradictions_surfaced: u64,
    /// Count of surfaced claims carrying `truth.lock` retraction notices.
    pub retracted_count: u64,
    /// Must be `true`; JouleDB never adjudicates truth or suppresses minority stances.
    pub non_arbiter: bool,
    /// True when neither hardware DC shunt nor OS RAPL/IOReport counter was active.
    pub unmetered: bool,
    /// External hardware DC shunt energy in picojoules (`None` unless physical shunt present!).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_pj: Option<u64>,
    /// OS / silicon counter energy in picojoules (e.g. Linux RAPL / Apple IOReport).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reported_pj: Option<u64>,
    /// Analytical / LUT modeled energy in picojoules.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub est_pj: Option<u64>,
    /// Telemetry sensor identifier (e.g. `"linux-rapl-package"`, `"ina226-dc-shunt"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sensor: Option<String>,
}

impl PricePerDistinctionReceipt {
    /// Construct a `non_arbiter = true` receipt initialized in `unmetered = true` posture
    /// until an explicit energy channel (`reported_pj`, `measured_pj`, or `est_pj`) is attached.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        query: impl Into<String>,
        basin_id: impl Into<String>,
        tx_time: impl Into<String>,
        claim_ids: &[String],
        ledger_root: [u8; 32],
        hologram_bytes: u64,
        codebook_bytes: u64,
        candidates_probed: u64,
        states_distinguished: u64,
        contradictions_surfaced: u64,
        retracted_count: u64,
    ) -> Self {
        Self {
            query: query.into(),
            basin_id: basin_id.into(),
            tx_time: tx_time.into(),
            claim_root: blake3_merkle_root(claim_ids),
            ledger_root,
            hologram_bytes,
            codebook_bytes,
            candidates_probed,
            states_distinguished,
            contradictions_surfaced,
            retracted_count,
            non_arbiter: true,
            unmetered: true,
            measured_pj: None,
            reported_pj: None,
            est_pj: None,
            sensor: None,
        }
    }

    /// Attach external hardware DC shunt measurement (`measured_pj`, sets `unmetered = false`).
    #[must_use]
    pub fn with_measured_shunt_pj(mut self, pj: u64, shunt_sensor: impl Into<String>) -> Self {
        self.measured_pj = Some(pj);
        self.unmetered = false;
        self.sensor = Some(shunt_sensor.into());
        self
    }

    /// Attach OS/CPU hardware counter telemetry (`reported_pj`, e.g. RAPL/IOReport, sets `unmetered = false`).
    #[must_use]
    pub fn with_reported_pj(mut self, pj: u64, sensor: impl Into<String>) -> Self {
        self.reported_pj = Some(pj);
        self.unmetered = false;
        self.sensor = Some(sensor.into());
        self
    }

    /// Attach modeled picojoule estimate (`est_pj`; preserves `unmetered` unless hardware/OS telemetry is set).
    #[must_use]
    pub fn with_est_pj(mut self, pj: u64) -> Self {
        self.est_pj = Some(pj);
        self
    }

    /// External DC-shunt measured energy in joules (`1 J = 10^12 pJ`).
    #[must_use]
    pub fn measured_j(&self) -> Option<f64> {
        self.measured_pj.map(|pj| (pj as f64) * 1e-12)
    }

    /// OS/RAPL/IOReport reported energy in joules (`1 J = 10^12 pJ`).
    #[must_use]
    pub fn reported_j(&self) -> Option<f64> {
        self.reported_pj.map(|pj| (pj as f64) * 1e-12)
    }

    /// Modeled energy estimate in joules (`1 J = 10^12 pJ`).
    #[must_use]
    pub fn est_j(&self) -> Option<f64> {
        self.est_pj.map(|pj| (pj as f64) * 1e-12)
    }

    /// External DC-shunt microjoules per distinguished state (`1 µJ = 10^6 pJ`).
    #[must_use]
    pub fn measured_uj_per_distinction(&self) -> Option<f64> {
        if self.states_distinguished == 0 {
            return None;
        }
        self.measured_pj
            .map(|pj| ((pj as f64) * 1e-6) / (self.states_distinguished as f64))
    }

    /// Reported (RAPL / IOReport) microjoules per distinguished state (`1 µJ = 10^6 pJ`).
    #[must_use]
    pub fn reported_uj_per_distinction(&self) -> Option<f64> {
        if self.states_distinguished == 0 {
            return None;
        }
        self.reported_pj
            .map(|pj| ((pj as f64) * 1e-6) / (self.states_distinguished as f64))
    }

    /// Modeled microjoules per distinguished state (`1 µJ = 10^6 pJ`).
    #[must_use]
    pub fn est_uj_per_distinction(&self) -> Option<f64> {
        if self.states_distinguished == 0 {
            return None;
        }
        self.est_pj
            .map(|pj| ((pj as f64) * 1e-6) / (self.states_distinguished as f64))
    }

    /// Counterfactual energy savings factor (`llm_or_silo_baseline_pj / receipt_pj`) comparing
    /// full-transcript LLM / multi-index silo scanning against morphic basin distinction.
    ///
    /// Selects the highest-rigor non-zero energy channel present (`measured_pj`, else `reported_pj`,
    /// else `est_pj`), returning `None` if no non-zero channel exists.
    #[must_use]
    pub fn silo_refusal_counterfactual_ratio(&self, llm_or_silo_baseline_pj: u64) -> Option<f64> {
        let denom_pj = self
            .measured_pj
            .filter(|&v| v > 0)
            .or_else(|| self.reported_pj.filter(|&v| v > 0))
            .or_else(|| self.est_pj.filter(|&v| v > 0))?;
        Some((llm_or_silo_baseline_pj as f64) / (denom_pj as f64))
    }

    /// Honest attestation posture label (never bare `"Verified"` for self-signed receipts).
    #[must_use]
    pub const fn provenance_label(&self) -> &'static str {
        SELF_CHECKED_PROVENANCE_LABEL
    }

    /// Encode the canonical RFC 8949 §4.2.1 deterministic CBOR `signed_core` map.
    ///
    /// Keys are sorted by CBOR-encoded byte length ascending, then lexicographically,
    /// and `None` optional fields are omitted (never encoded as `null`).
    pub fn signed_core_cbor(&self) -> Result<Vec<u8>> {
        let mut entries: Vec<(&'static str, ciborium::Value)> = Vec::with_capacity(18);
        entries.push(("query", ciborium::Value::Text(self.query.clone())));
        entries.push(("tx_time", ciborium::Value::Text(self.tx_time.clone())));
        entries.push(("basin_id", ciborium::Value::Text(self.basin_id.clone())));
        entries.push(("unmetered", ciborium::Value::Bool(self.unmetered)));
        entries.push((
            "claim_root",
            ciborium::Value::Bytes(self.claim_root.to_vec()),
        ));
        entries.push((
            "jc_receipt",
            ciborium::Value::Text(PPD_RECEIPT_TAG.to_string()),
        ));
        entries.push((
            "ledger_root",
            ciborium::Value::Bytes(self.ledger_root.to_vec()),
        ));
        entries.push(("non_arbiter", ciborium::Value::Bool(self.non_arbiter)));
        entries.push((
            "codebook_bytes",
            ciborium::Value::Integer(self.codebook_bytes.into()),
        ));
        entries.push((
            "hologram_bytes",
            ciborium::Value::Integer(self.hologram_bytes.into()),
        ));
        entries.push((
            "retracted_count",
            ciborium::Value::Integer(self.retracted_count.into()),
        ));
        entries.push((
            "candidates_probed",
            ciborium::Value::Integer(self.candidates_probed.into()),
        ));
        entries.push((
            "states_distinguished",
            ciborium::Value::Integer(self.states_distinguished.into()),
        ));
        entries.push((
            "contradictions_surfaced",
            ciborium::Value::Integer(self.contradictions_surfaced.into()),
        ));

        if let Some(v) = self.est_pj {
            entries.push(("est_pj", ciborium::Value::Integer(v.into())));
        }
        if let Some(ref s) = self.sensor {
            entries.push(("sensor", ciborium::Value::Text(s.clone())));
        }
        if let Some(v) = self.measured_pj {
            entries.push(("measured_pj", ciborium::Value::Integer(v.into())));
        }
        if let Some(v) = self.reported_pj {
            entries.push(("reported_pj", ciborium::Value::Integer(v.into())));
        }

        entries.sort_by(|a, b| {
            let ka = cbor_text_key_bytes(a.0);
            let kb = cbor_text_key_bytes(b.0);
            ka.len().cmp(&kb.len()).then_with(|| ka.cmp(&kb))
        });

        let map = ciborium::Value::Map(
            entries
                .into_iter()
                .map(|(k, v)| (ciborium::Value::Text(k.to_string()), v))
                .collect(),
        );
        let mut buf = Vec::with_capacity(256);
        ciborium::ser::into_writer(&map, &mut buf)
            .map_err(|e| PpdReceiptError::CborEncode(e.to_string()))?;
        Ok(buf)
    }

    /// Sign this receipt with Ed25519 inside an RFC 9052 `COSE_Sign1` (Tag `18`) envelope.
    pub fn sign_cose(&self, key: &SigningKey, kid: &str) -> Result<Vec<u8>> {
        if !self.non_arbiter {
            return Err(PpdReceiptError::ArbiterViolation);
        }
        let core = self.signed_core_cbor()?;
        let protected = cose_protected_header(kid)?;
        let sig_struct = cose_sig_structure(&protected, &core)?;
        let sig = key.sign(&sig_struct);

        let cose = ciborium::Value::Array(vec![
            ciborium::Value::Bytes(protected),
            ciborium::Value::Map(Vec::new()),
            ciborium::Value::Bytes(core),
            ciborium::Value::Bytes(sig.to_bytes().to_vec()),
        ]);
        let tagged = ciborium::Value::Tag(COSE_SIGN1_TAG, Box::new(cose));
        let mut buf = Vec::with_capacity(384);
        ciborium::ser::into_writer(&tagged, &mut buf)
            .map_err(|e| PpdReceiptError::CborEncode(e.to_string()))?;
        Ok(buf)
    }
}

/// Compute the deterministic `blake3` Merkle root over lex-sorted claim IDs.
///
/// Matches `scholar_receipts::blake3_merkle_root` byte-for-byte:
/// - Empty slice -> `[0u8; 32]`
/// - Leaves -> `blake3(id.as_bytes())` after `sort_unstable()`
/// - Internal nodes -> `blake3(left || right)`, duplicating `pair[0]` when odd.
#[must_use]
pub fn blake3_merkle_root(ids: &[String]) -> [u8; 32] {
    if ids.is_empty() {
        return [0u8; 32];
    }
    let mut sorted: Vec<&str> = ids.iter().map(String::as_str).collect();
    sorted.sort_unstable();
    let mut level: Vec<[u8; 32]> = sorted
        .iter()
        .map(|s| *blake3::hash(s.as_bytes()).as_bytes())
        .collect();
    while level.len() > 1 {
        let mut next: Vec<[u8; 32]> = Vec::with_capacity(level.len().div_ceil(2));
        for pair in level.chunks(2) {
            let mut hasher = Hasher::new();
            hasher.update(&pair[0]);
            hasher.update(if pair.len() == 2 { &pair[1] } else { &pair[0] });
            next.push(*hasher.finalize().as_bytes());
        }
        level = next;
    }
    level[0]
}

/// Verify an RFC 9052 `COSE_Sign1` envelope against `key` and decode the [`PricePerDistinctionReceipt`].
///
/// Rejects wrong signatures, wrong `jc_receipt` tags, non-EdDSA protected headers, and any
/// payload where `non_arbiter == false`.
pub fn verify_ppd_cose_sign1(
    bytes: &[u8],
    key: &VerifyingKey,
) -> Result<PricePerDistinctionReceipt> {
    let (receipt, _kid) = verify_ppd_cose_sign1_with_kid(bytes, key)?;
    Ok(receipt)
}

/// Verify an RFC 9052 `COSE_Sign1` envelope and return both the receipt and protected `kid`.
pub fn verify_ppd_cose_sign1_with_kid(
    bytes: &[u8],
    key: &VerifyingKey,
) -> Result<(PricePerDistinctionReceipt, Option<String>)> {
    let outer: ciborium::Value =
        ciborium::de::from_reader(bytes).map_err(|e| PpdReceiptError::CborDecode(e.to_string()))?;
    let inner = match outer {
        ciborium::Value::Tag(COSE_SIGN1_TAG, boxed) => *boxed,
        ciborium::Value::Tag(other_tag, _) => {
            return Err(PpdReceiptError::Format(format!(
                "unexpected CBOR tag {other_tag} (expected COSE_Sign1 tag {COSE_SIGN1_TAG})"
            )));
        }
        other => other,
    };

    let arr = inner
        .as_array()
        .ok_or_else(|| PpdReceiptError::Format("COSE_Sign1 outer is not an array".into()))?;
    if arr.len() != 4 {
        return Err(PpdReceiptError::Format(format!(
            "COSE_Sign1 expects 4 elements, got {}",
            arr.len()
        )));
    }
    let protected = arr[0]
        .as_bytes()
        .ok_or_else(|| PpdReceiptError::Format("protected header is not bstr".into()))?;
    let kid = validate_protected_header(protected)?;
    let core = arr[2]
        .as_bytes()
        .ok_or_else(|| PpdReceiptError::Format("payload is not bstr".into()))?;
    let sig_bytes = arr[3]
        .as_bytes()
        .ok_or_else(|| PpdReceiptError::Format("signature is not bstr".into()))?;

    let sig_struct = cose_sig_structure(protected, core)?;
    let sig = ed25519_dalek::Signature::from_slice(sig_bytes)
        .map_err(|e| PpdReceiptError::Format(format!("bad Ed25519 signature length: {e}")))?;
    key.verify(&sig_struct, &sig)
        .map_err(|_| PpdReceiptError::SignatureMismatch)?;

    let receipt = decode_signed_core(core)?;
    Ok((receipt, kid))
}

/// Verified `scholar-jouledb-ppd/1` `COSE_Sign1` envelope report with orthogonal joule figures.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifiedPpdReceiptEnvelope {
    pub ok: bool,
    pub verified: bool,
    pub jc_receipt: String,
    pub kid: Option<String>,
    pub verifying_key_hex: String,
    pub provenance_label: String,
    pub non_arbiter: bool,
    pub unmetered: bool,
    pub measured_j: Option<f64>,
    pub reported_j: Option<f64>,
    pub est_j: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_pj: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reported_pj: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub est_pj: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_uj_per_distinction: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reported_uj_per_distinction: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub est_uj_per_distinction: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sensor: Option<String>,
    pub claim_root_hex: String,
    pub ledger_root_hex: String,
    pub receipt: PricePerDistinctionReceipt,
}

fn decode_hex_trimmed(raw: &str, field: &str) -> Result<Vec<u8>> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if stripped.is_empty() {
        return Err(PpdReceiptError::Format(format!("{field} is empty")));
    }
    hex::decode(stripped).map_err(|e| PpdReceiptError::Format(format!("invalid {field} hex: {e}")))
}

/// Verify a hex-encoded `scholar-jouledb-ppd/1` `COSE_Sign1` envelope against a 32-byte Ed25519
/// `verifying_key_hex`, returning the verified [`PricePerDistinctionReceipt`], `kid`, orthogonal
/// joule figures (`measured_j`, `reported_j`, `est_j`, `unmetered`), and
/// `provenance_label: "Signed Provenance · Self-Checked"`.
pub fn verify_ppd_cose_sign1_hex(
    cose_sign1_hex: &str,
    verifying_key_hex: &str,
) -> Result<VerifiedPpdReceiptEnvelope> {
    let vk_vec = decode_hex_trimmed(verifying_key_hex, "verifying_key_hex")?;
    let vk_bytes: [u8; 32] = vk_vec.try_into().map_err(|v: Vec<u8>| {
        PpdReceiptError::Format(format!(
            "verifying_key_hex must decode to 32 bytes, got {}",
            v.len()
        ))
    })?;
    let vk = VerifyingKey::from_bytes(&vk_bytes)
        .map_err(|e| PpdReceiptError::Format(format!("invalid Ed25519 verifying key: {e}")))?;
    let cose_bytes = decode_hex_trimmed(cose_sign1_hex, "cose_sign1_hex")?;
    let (receipt, kid) = verify_ppd_cose_sign1_with_kid(&cose_bytes, &vk)?;

    Ok(VerifiedPpdReceiptEnvelope {
        ok: true,
        verified: true,
        jc_receipt: PPD_RECEIPT_TAG.to_string(),
        kid,
        verifying_key_hex: hex::encode(vk_bytes),
        provenance_label: SELF_CHECKED_PROVENANCE_LABEL.to_string(),
        non_arbiter: receipt.non_arbiter,
        unmetered: receipt.unmetered,
        measured_j: receipt.measured_j(),
        reported_j: receipt.reported_j(),
        est_j: receipt.est_j(),
        measured_pj: receipt.measured_pj,
        reported_pj: receipt.reported_pj,
        est_pj: receipt.est_pj,
        measured_uj_per_distinction: receipt.measured_uj_per_distinction(),
        reported_uj_per_distinction: receipt.reported_uj_per_distinction(),
        est_uj_per_distinction: receipt.est_uj_per_distinction(),
        sensor: receipt.sensor.clone(),
        claim_root_hex: hex::encode(receipt.claim_root),
        ledger_root_hex: hex::encode(receipt.ledger_root),
        receipt,
    })
}

/// Canonical v1 cross-repo golden conformance receipt shared between `media-scholar` and `jouledb`.
#[must_use]
pub fn golden_conformance_receipt_v1() -> PricePerDistinctionReceipt {
    let claim_ids = vec!["claim:pro:1".to_string(), "claim:con:2".to_string()];
    let ledger_root = *blake3::hash(b"jouledb-ledger-batch-v028-conformance-0001").as_bytes();
    PricePerDistinctionReceipt::new(
        "lk99 ambient superconductivity flux pinning",
        "attractor:CompetitiveComparison#0:blake3:9a4f2c81e7b03d16",
        "2026-11-30T12:00:00Z",
        &claim_ids,
        ledger_root,
        2560,
        384,
        5,
        2,
        1,
        1,
    )
    .with_reported_pj(280_000_000, "linux-rapl-package")
    .with_est_pj(720)
}

fn cbor_text_key_bytes(s: &str) -> Vec<u8> {
    let v = ciborium::Value::Text(s.to_string());
    let mut buf = Vec::with_capacity(s.len() + 2);
    let _ = ciborium::ser::into_writer(&v, &mut buf);
    buf
}

fn cose_protected_header(kid: &str) -> Result<Vec<u8>> {
    let map = ciborium::Value::Map(vec![
        (
            ciborium::Value::Integer(COSE_HEADER_ALG.into()),
            ciborium::Value::Integer(COSE_ALG_EDDSA.into()),
        ),
        (
            ciborium::Value::Integer(COSE_HEADER_KID.into()),
            ciborium::Value::Text(kid.to_string()),
        ),
    ]);
    let mut buf = Vec::with_capacity(64);
    ciborium::ser::into_writer(&map, &mut buf)
        .map_err(|e| PpdReceiptError::CborEncode(e.to_string()))?;
    Ok(buf)
}

fn validate_protected_header(protected: &[u8]) -> Result<Option<String>> {
    let val: ciborium::Value = ciborium::de::from_reader(protected)
        .map_err(|e| PpdReceiptError::CborDecode(format!("protected header: {e}")))?;
    let map = match val {
        ciborium::Value::Map(m) => m,
        _ => {
            return Err(PpdReceiptError::Format(
                "protected header is not a CBOR map".into(),
            ));
        }
    };
    let mut alg_ok = false;
    let mut kid_out: Option<String> = None;
    for (k, v) in map {
        let Some(label) = k
            .as_integer()
            .and_then(|i| i64::try_from(i128::from(i)).ok())
        else {
            continue;
        };
        if label == COSE_HEADER_ALG {
            let alg = v
                .as_integer()
                .and_then(|i| i64::try_from(i128::from(i)).ok());
            if alg == Some(COSE_ALG_EDDSA) {
                alg_ok = true;
            } else {
                return Err(PpdReceiptError::Format(format!(
                    "unsupported COSE alg {alg:?} (expected {COSE_ALG_EDDSA})"
                )));
            }
        } else if label == COSE_HEADER_KID {
            kid_out = v.as_text().map(str::to_string);
        }
    }
    if !alg_ok {
        return Err(PpdReceiptError::Format(
            "missing alg=-8 (EdDSA) in COSE protected header".into(),
        ));
    }
    Ok(kid_out)
}

fn cose_sig_structure(protected: &[u8], payload: &[u8]) -> Result<Vec<u8>> {
    let v = ciborium::Value::Array(vec![
        ciborium::Value::Text("Signature1".to_string()),
        ciborium::Value::Bytes(protected.to_vec()),
        ciborium::Value::Bytes(Vec::new()),
        ciborium::Value::Bytes(payload.to_vec()),
    ]);
    let mut buf = Vec::with_capacity(protected.len() + payload.len() + 32);
    ciborium::ser::into_writer(&v, &mut buf)
        .map_err(|e| PpdReceiptError::CborEncode(e.to_string()))?;
    Ok(buf)
}

fn decode_signed_core(bytes: &[u8]) -> Result<PricePerDistinctionReceipt> {
    let v: ciborium::Value =
        ciborium::de::from_reader(bytes).map_err(|e| PpdReceiptError::CborDecode(e.to_string()))?;
    let map = match v {
        ciborium::Value::Map(m) => m,
        _ => {
            return Err(PpdReceiptError::Format(
                "signed core is not a CBOR map".into(),
            ));
        }
    };

    let mut tag: Option<String> = None;
    let mut query: Option<String> = None;
    let mut basin_id: Option<String> = None;
    let mut tx_time: Option<String> = None;
    let mut claim_root: Option<[u8; 32]> = None;
    let mut ledger_root: Option<[u8; 32]> = None;
    let mut hologram_bytes: Option<u64> = None;
    let mut codebook_bytes: Option<u64> = None;
    let mut candidates_probed: Option<u64> = None;
    let mut states_distinguished: Option<u64> = None;
    let mut contradictions_surfaced: Option<u64> = None;
    let mut retracted_count: Option<u64> = None;
    let mut non_arbiter: Option<bool> = None;
    let mut unmetered: Option<bool> = None;
    let mut measured_pj: Option<u64> = None;
    let mut reported_pj: Option<u64> = None;
    let mut est_pj: Option<u64> = None;
    let mut sensor: Option<String> = None;

    for (k, val) in map {
        let key = k
            .as_text()
            .ok_or_else(|| PpdReceiptError::Format("non-text signed_core map key".into()))?;
        match key {
            "jc_receipt" => tag = Some(expect_text(&val, "jc_receipt")?),
            "query" => query = Some(expect_text(&val, "query")?),
            "basin_id" => basin_id = Some(expect_text(&val, "basin_id")?),
            "tx_time" => tx_time = Some(expect_text(&val, "tx_time")?),
            "claim_root" => claim_root = Some(expect_bytes32(&val, "claim_root")?),
            "ledger_root" => ledger_root = Some(expect_bytes32(&val, "ledger_root")?),
            "hologram_bytes" => hologram_bytes = Some(expect_u64(&val, "hologram_bytes")?),
            "codebook_bytes" => codebook_bytes = Some(expect_u64(&val, "codebook_bytes")?),
            "candidates_probed" => candidates_probed = Some(expect_u64(&val, "candidates_probed")?),
            "states_distinguished" => {
                states_distinguished = Some(expect_u64(&val, "states_distinguished")?)
            }
            "contradictions_surfaced" => {
                contradictions_surfaced = Some(expect_u64(&val, "contradictions_surfaced")?)
            }
            "retracted_count" => retracted_count = Some(expect_u64(&val, "retracted_count")?),
            "non_arbiter" => non_arbiter = Some(expect_bool(&val, "non_arbiter")?),
            "unmetered" => unmetered = Some(expect_bool(&val, "unmetered")?),
            "measured_pj" => measured_pj = Some(expect_u64(&val, "measured_pj")?),
            "reported_pj" => reported_pj = Some(expect_u64(&val, "reported_pj")?),
            "est_pj" => est_pj = Some(expect_u64(&val, "est_pj")?),
            "sensor" => sensor = Some(expect_text(&val, "sensor")?),
            _ => {}
        }
    }

    if tag.as_deref() != Some(PPD_RECEIPT_TAG) {
        return Err(PpdReceiptError::Format(format!(
            "unexpected jc_receipt tag {tag:?} (expected {PPD_RECEIPT_TAG})"
        )));
    }

    let non_arb = non_arbiter
        .ok_or_else(|| PpdReceiptError::Format("missing required field non_arbiter".into()))?;
    if !non_arb {
        return Err(PpdReceiptError::ArbiterViolation);
    }

    Ok(PricePerDistinctionReceipt {
        query: query
            .ok_or_else(|| PpdReceiptError::Format("missing required field query".into()))?,
        basin_id: basin_id
            .ok_or_else(|| PpdReceiptError::Format("missing required field basin_id".into()))?,
        tx_time: tx_time
            .ok_or_else(|| PpdReceiptError::Format("missing required field tx_time".into()))?,
        claim_root: claim_root
            .ok_or_else(|| PpdReceiptError::Format("missing required field claim_root".into()))?,
        ledger_root: ledger_root
            .ok_or_else(|| PpdReceiptError::Format("missing required field ledger_root".into()))?,
        hologram_bytes: hologram_bytes.ok_or_else(|| {
            PpdReceiptError::Format("missing required field hologram_bytes".into())
        })?,
        codebook_bytes: codebook_bytes.ok_or_else(|| {
            PpdReceiptError::Format("missing required field codebook_bytes".into())
        })?,
        candidates_probed: candidates_probed.ok_or_else(|| {
            PpdReceiptError::Format("missing required field candidates_probed".into())
        })?,
        states_distinguished: states_distinguished.ok_or_else(|| {
            PpdReceiptError::Format("missing required field states_distinguished".into())
        })?,
        contradictions_surfaced: contradictions_surfaced.ok_or_else(|| {
            PpdReceiptError::Format("missing required field contradictions_surfaced".into())
        })?,
        retracted_count: retracted_count.ok_or_else(|| {
            PpdReceiptError::Format("missing required field retracted_count".into())
        })?,
        non_arbiter: non_arb,
        unmetered: unmetered
            .ok_or_else(|| PpdReceiptError::Format("missing required field unmetered".into()))?,
        measured_pj,
        reported_pj,
        est_pj,
        sensor,
    })
}

fn expect_text(v: &ciborium::Value, field: &str) -> Result<String> {
    v.as_text()
        .map(str::to_string)
        .ok_or_else(|| PpdReceiptError::Format(format!("field {field} is not text")))
}

fn expect_bool(v: &ciborium::Value, field: &str) -> Result<bool> {
    v.as_bool()
        .ok_or_else(|| PpdReceiptError::Format(format!("field {field} is not bool")))
}

fn expect_u64(v: &ciborium::Value, field: &str) -> Result<u64> {
    let i = v
        .as_integer()
        .ok_or_else(|| PpdReceiptError::Format(format!("field {field} is not integer")))?;
    u64::try_from(i128::from(i))
        .map_err(|_| PpdReceiptError::Format(format!("field {field} out of u64 range")))
}

fn expect_bytes32(v: &ciborium::Value, field: &str) -> Result<[u8; 32]> {
    let b = v
        .as_bytes()
        .ok_or_else(|| PpdReceiptError::Format(format!("field {field} is not bstr")))?;
    if b.len() != 32 {
        return Err(PpdReceiptError::Format(format!(
            "field {field} expected 32 bytes, got {}",
            b.len()
        )));
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(b);
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn golden_conformance_vector_scholar_jouledb_ppd_v1() {
        let sk = SigningKey::from_bytes(&[7u8; 32]);
        let vk = sk.verifying_key();
        let kid = "scholar-jouledb-conformance-v1";

        let receipt = golden_conformance_receipt_v1();
        assert_eq!(receipt.measured_pj, None);
        assert_eq!(receipt.measured_j(), None);
        assert_eq!(
            receipt.provenance_label(),
            "Signed Provenance · Self-Checked"
        );

        let core_cbor = receipt.signed_core_cbor().expect("canonical CBOR");
        let cose_bytes = receipt.sign_cose(&sk, kid).expect("COSE_Sign1 sign");

        let vk_hex = hex::encode(vk.to_bytes());
        let claim_root_hex = hex::encode(receipt.claim_root);
        let core_blake3_hex = hex::encode(blake3::hash(&core_cbor).as_bytes());
        let cose_blake3_hex = hex::encode(blake3::hash(&cose_bytes).as_bytes());
        let cose_hex = hex::encode(&cose_bytes);

        println!("GOLDEN_VK_HEX={vk_hex}");
        println!("GOLDEN_CLAIM_ROOT_HEX={claim_root_hex}");
        println!("GOLDEN_CORE_BLAKE3_HEX={core_blake3_hex}");
        println!("GOLDEN_COSE_BLAKE3_HEX={cose_blake3_hex}");
        println!("GOLDEN_COSE_SIGN1_HEX={cose_hex}");

        assert_eq!(
            vk_hex,
            "ea4a6c63e29c520abef5507b132ec5f9954776aebebe7b92421eea691446d22c"
        );
        assert_eq!(
            claim_root_hex,
            "94765ab1447b127b9460d68879b4307e07b9c84cbbe4adbcf5ef57fe073c693d"
        );
        assert_eq!(
            core_blake3_hex,
            "abc09b0affc4631db414e3aa15d98af26ff6cbbede097dd86730c9f6a3ea71c7"
        );
        assert_eq!(
            cose_blake3_hex,
            "b362d29ac9b0a57f88f3b6e8dd49304e8d46feb6e0dc662a898ea12a2851f5c3"
        );
        assert_eq!(cose_bytes.len(), 579);

        let (recovered, recovered_kid) =
            verify_ppd_cose_sign1_with_kid(&cose_bytes, &vk).expect("verify golden COSE_Sign1");
        assert_eq!(recovered, receipt);
        assert_eq!(recovered_kid.as_deref(), Some(kid));
        assert_eq!(
            recovered.signed_core_cbor().expect("re-encode"),
            core_cbor,
            "canonical CBOR round-trip must be byte-identical"
        );
    }

    #[test]
    fn verify_rejects_non_arbiter_false_even_when_cryptographically_signed() {
        let sk = SigningKey::from_bytes(&[9u8; 32]);
        let vk = sk.verifying_key();
        let mut bad = golden_conformance_receipt_v1();
        bad.non_arbiter = false;

        // `sign_cose` itself refuses `non_arbiter == false`.
        assert!(matches!(
            bad.sign_cose(&sk, "kid-bad"),
            Err(PpdReceiptError::ArbiterViolation)
        ));

        // Even if an external signer constructs a valid Ed25519 COSE_Sign1 over `non_arbiter: false`,
        // `verify_ppd_cose_sign1` must reject it with `ArbiterViolation`.
        let raw_core = bad.signed_core_cbor().expect("encode raw core");
        let protected = cose_protected_header("kid-bad").expect("protected");
        let sig_struct = cose_sig_structure(&protected, &raw_core).expect("sig_struct");
        let sig = sk.sign(&sig_struct);
        let forged = ciborium::Value::Tag(
            COSE_SIGN1_TAG,
            Box::new(ciborium::Value::Array(vec![
                ciborium::Value::Bytes(protected),
                ciborium::Value::Map(Vec::new()),
                ciborium::Value::Bytes(raw_core),
                ciborium::Value::Bytes(sig.to_bytes().to_vec()),
            ])),
        );
        let mut forged_bytes = Vec::new();
        ciborium::ser::into_writer(&forged, &mut forged_bytes).expect("encode forged");

        let err = verify_ppd_cose_sign1(&forged_bytes, &vk).expect_err("must reject arbiter");
        assert!(matches!(err, PpdReceiptError::ArbiterViolation));
    }

    #[test]
    fn orthogonal_energy_channels_and_counterfactual_ratio_behave_exact() {
        let r = golden_conformance_receipt_v1();
        assert_eq!(r.measured_j(), None);
        assert!((r.reported_j().expect("reported_j") - 0.000_280).abs() < 1e-12);
        assert!((r.est_j().expect("est_j") - 720e-12).abs() < 1e-18);

        // 280,000,000 pJ = 280 uJ across 2 distinguished states => 140.0 uJ / distinction.
        assert!((r.reported_uj_per_distinction().expect("uJ/dist") - 140.0).abs() < 1e-9);
        assert!((r.est_uj_per_distinction().expect("est uJ/dist") - 0.000_360).abs() < 1e-12);

        // Against a 2.8 J (2.8e12 pJ) full-transcript LLM scan, 280 uJ is 10,000x lower energy.
        let ratio = r
            .silo_refusal_counterfactual_ratio(2_800_000_000_000)
            .expect("ratio");
        assert!((ratio - 10_000.0).abs() < 1e-6);
    }

    #[test]
    fn merkle_root_permutation_invariance_and_tamper_rejection() {
        let a = vec!["c3".to_string(), "c1".to_string(), "c2".to_string()];
        let b = vec!["c1".to_string(), "c2".to_string(), "c3".to_string()];
        assert_eq!(blake3_merkle_root(&a), blake3_merkle_root(&b));
        assert_eq!(blake3_merkle_root(&[]), [0u8; 32]);

        let sk = SigningKey::from_bytes(&[7u8; 32]);
        let vk = sk.verifying_key();
        let mut env = golden_conformance_receipt_v1()
            .sign_cose(&sk, "scholar-jouledb-conformance-v1")
            .expect("sign");
        let mid = env.len() / 2;
        env[mid] ^= 0x01;
        assert!(verify_ppd_cose_sign1(&env, &vk).is_err());
    }

    #[test]
    fn hex_envelope_verifier_returns_orthogonal_joules_and_provenance_label() {
        let sk = SigningKey::from_bytes(&[11u8; 32]);
        let vk_hex = hex::encode(sk.verifying_key().to_bytes());
        let cose_hex = hex::encode(
            golden_conformance_receipt_v1()
                .sign_cose(&sk, "ed25519:scholar-jcr1")
                .expect("sign"),
        );
        let out = verify_ppd_cose_sign1_hex(&cose_hex, &vk_hex).expect("verify hex");
        assert!(out.ok && out.verified && out.non_arbiter && !out.unmetered);
        assert_eq!(out.jc_receipt, PPD_RECEIPT_TAG);
        assert_eq!(out.kid.as_deref(), Some("ed25519:scholar-jcr1"));
        assert_eq!(out.provenance_label, SELF_CHECKED_PROVENANCE_LABEL);
        assert_eq!(out.measured_j, None);
        assert!((out.reported_j.expect("reported_j") - 0.000_280).abs() < 1e-12);
        assert!((out.est_j.expect("est_j") - 720e-12).abs() < 1e-18);
    }
}
