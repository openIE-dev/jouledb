//! Scholar × JouleDB Native Searchable World & Thermodynamic Substrate (`morphic_distinction`).
//!
//! Resolves the five open architectural frontiers connecting content-native perception
//! (`The Commons / Scholar`) to JouleDB's metered, content-addressed persistence layer:
//!
//! 1. **Locally Deformable Energy Landscapes without the `6x` Index Tax (`DeformableAttractorStore`)**:
//!    Replaces the single saturating global `BundleAccumulator` (`~300`-record SNR wall) and
//!    avoids secondary B-trees / inverted posting lists by partitioning the `10,240`-bit Hamming
//!    manifold into `256` lazily materialized, locally deformable **Attractor Basins**. Each basin
//!    holds a bipolar `[i16; 256]` plastic potential landscape, a live `10,240`-bit `SemanticHologram10K`
//!    centroid, and a fixed `64`-byte (`[u64; 8]`) L1 holographic carrier sketch (`<= 16 KiB` total
//!    across all `256` basins regardless of corpus scale).
//! 2. **4-Axis Cross-Domain Separability without Combinatorial Explosion**:
//!    Superposes **Semantic/Lexical waveform** ($\Pi_0$), **Multi-Scale Temporal phase** ($\Pi_{41}$),
//!    **Spectral/Visual/Sensor media carrier** ($\Pi_{83}$ via `grounded::{encode_audio_frame,
//!    encode_image_patch, encode_sensor}`), and **Spatial/Source-Root manifold** ($\Pi_{127}$) into
//!    a single fixed `1,280`-byte (`10,240`-bit) hologram via quasi-orthogonal word-cyclic permutations.
//! 3. **Content-Addressed Identity $\perp$ Joule Currency (`cid:blake3:<hex>`)**:
//!    Every timestamped media moment's permanent address is its `BLAKE3` content-and-timestamp digest;
//!    joules are strictly the metabolic cost spent to resolve and distinguish it.
//! 4. **Absolute Non-Arbiter Contradiction Surfacing (`ContradictionDipole`)**:
//!    Opposing claims in the same topic basin increase the basin's spin-glass frustration $\Phi_b$
//!    and are emitted side-by-side as `ContradictionDipole`s — there is literally no `winner` or
//!    `resolved_truth` field in the type system.
//! 5. **First-Class `PricePerDistinctionReceipt`**:
//!    Emits cryptographic, Merkle-chained receipts recording `energy_joules` (`reported_j` vs `est_j`
//!    strictly segregated), `states_distinguished`, exact Shannon `distinction_bits`,
//!    `joules_per_state_distinguished`, `joules_per_distinction_bit`, `landauer_multiple` ($300\text{ K}$),
//!    `refusal_visibility_ratio` vs ungrounded LLM refusal/hallucination (`LLM_BASELINE_PJ`), and
//!    Scholar-compatible `pmest.energy` facets.

use crate::knowledge::attractor_tier::AttractorKind;
use crate::knowledge::energy_receipt::LLM_BASELINE_PJ;
use crate::knowledge::grounded::{encode_audio_frame, encode_image_patch, encode_sensor};
use crate::unsilo::SemanticHologram10K;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use smallvec::SmallVec;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::rc::Rc;
use std::time::{SystemTime, UNIX_EPOCH};

const HOLO_WORDS: usize = 160; // 10,240 bits = 1,280 bytes
const MAX_BASINS: usize = 256; // 8-bit coarse deformable attractor manifold (16 KiB total L1 sketches)
/// Local mitotic division threshold: when a root basin (`0..255`) exceeds `MITOSIS_THRESHOLD`
/// members, it divides locally into up to `16` fine sub-basins (`256 + (root << 4) + nibble`)
/// without re-indexing any of the other 255 basins (`O(1)` local deformation, `0` global rebuild).
pub const MITOSIS_THRESHOLD: usize = 48;
/// Magic header for durable NVMe `JMS1` morphic snapshots (`JMS1\x01\x00\x00\x00`).
pub const JMS1_MAGIC: &[u8; 8] = b"JMS1\x01\x00\x00\x00";
const BASIN_POTENTIAL_DIM: usize = 256;
/// Landauer bit-erasure floor at room temperature (T = 300 K): k_B * T * ln(2) ~= 2.871e-21 J/bit.
pub const LANDAUER_300K_J_PER_BIT: f64 = 2.871_096e-21;
/// Conservative energy of a ~100-token ungrounded LLM refusal/hallucination response (`1.0 J` = `100 × 10 mJ/token`).
pub const LLM_REFUSAL_RESPONSE_PJ: u64 = 100 * LLM_BASELINE_PJ;

/// Native perception modality on the morphic substrate (Audio -> Video -> Image -> Sensor).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MorphicModality {
    Spoken,
    Audio,
    Video,
    Image,
    PhysicalSensor,
    Written,
}

impl MorphicModality {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Spoken => "spoken",
            Self::Audio => "audio",
            Self::Video => "video",
            Self::Image => "image",
            Self::PhysicalSensor => "physical_sensor",
            Self::Written => "written",
        }
    }

    pub fn from_label(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "audio" | "podcast" | "m4a" | "opus" => Self::Audio,
            "video" | "youtube" | "bilibili" | "tv" | "mp4" => Self::Video,
            "image" | "frame" | "photo" => Self::Image,
            "sensor" | "physical_sensor" | "imu" | "shunt" | "telemetry" => Self::PhysicalSensor,
            "written" | "paper" | "preprint" => Self::Written,
            _ => Self::Spoken,
        }
    }
}

/// Objective, non-editorial assertion polarity used solely to prevent majority-vote cancellation
/// of opposing claims inside an attractor basin and to surface non-arbiter `ContradictionDipole`s.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssertionPolarity {
    Affirmative,
    NegativeOrFalsifying,
    ContestedOrRetracted,
}

/// Input media / claim state ingested directly without schema, tags, or folder scaffolding.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorphicClaimInput {
    /// Source seam identifier (e.g. `"scholar_commons"`, `"openie_radio_rss"`, `"bilibili_wild"`).
    pub seam: String,
    /// Content-addressed or canonical media root identifier (e.g. `"OjhZYx1FbhI"`, `"ep19-ltcb..."`, `"BV1xx411c7mD"`).
    pub media_id: String,
    /// Playable / seekable citation URI (e.g. `"https://...#t=551s"`).
    pub citation_uri: String,
    /// Modality of the underlying physical/media stream.
    pub modality: MorphicModality,
    /// Speaker, persona, or instrument attribution (empty if raw unattributed stream).
    #[serde(default)]
    pub speaker: String,
    /// Independent channel owner or authority source.
    #[serde(default)]
    pub channel_owner: String,
    /// Start timestamp in milliseconds within the media stream.
    pub t_start_ms: u64,
    /// End timestamp in milliseconds within the media stream.
    pub t_end_ms: u64,
    /// Total duration of the parent recording in milliseconds (if known; 0 = unknown).
    #[serde(default)]
    pub media_duration_ms: u64,
    /// Verbatim spoken quote, caption cue, or textual projection (may be empty for pure sensor/audio).
    #[serde(default)]
    pub quote: String,
    /// Normalized distilled statement (if provided by Scholar; falls back to `quote`).
    #[serde(default)]
    pub statement: String,
    /// Optional upstream `BLAKE3` digest of the raw media/transcript artifact.
    #[serde(default)]
    pub upstream_source_blake3: Option<String>,
    /// Optional Scholar `seven_axes.mask` (`"verified_verbatim"`, `"contested"`, `"retracted"`, etc.).
    #[serde(default)]
    pub verification_mask: Option<String>,
    /// Optional acoustic/spectral features (MFCC / Opus band energies) for native audio/video grounding.
    #[serde(default)]
    pub spectral_features: Vec<f32>,
    /// Optional visual patch features (DCT / luminance frequencies) for video/image grounding.
    #[serde(default)]
    pub visual_features: Vec<f32>,
    /// Optional physical sensor readings (voltages, shunt amps, IMU, temperature).
    #[serde(default)]
    pub sensor_readings: Vec<f32>,
    /// Optional 3D spatial / disagreement-galaxy coordinates `[x, y, z]`.
    #[serde(default)]
    pub spatial_xyz: Option<[f32; 3]>,
    /// Optional Ranganathan `PMEST` facets carried from Scholar (`energy` will be populated on distinction!).
    #[serde(default)]
    pub pmest: Option<PmestFacets>,
}

/// Ranganathan's five fundamental facets (`Personality`, `Matter`, `Energy`, `Space`, `Time`),
/// bridging Commons Scholar's `pmest` envelope with JouleDB's metered `energy` receipts.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PmestFacets {
    #[serde(default)]
    pub personality: Vec<String>,
    #[serde(default)]
    pub matter: Vec<String>,
    #[serde(default)]
    pub energy: Vec<String>,
    #[serde(default)]
    pub space: Vec<String>,
    #[serde(default)]
    pub time: Vec<String>,
}

/// Stored content-addressed morphic state inside an Attractor Basin.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorphicStateObject {
    /// Permanent content-addressed identity (`"cid:blake3:<64-hex>"`).
    pub content_cid: String,
    /// Self-organized deformable attractor basin index (`0..256`).
    pub basin_id: u16,
    pub seam: String,
    pub media_id: String,
    pub citation_uri: String,
    pub modality: MorphicModality,
    pub speaker: String,
    pub channel_owner: String,
    pub t_start_ms: u64,
    pub t_end_ms: u64,
    pub media_duration_ms: u64,
    pub quote: String,
    pub statement: String,
    pub polarity: AssertionPolarity,
    pub verification_mask: String,
    pub upstream_source_blake3: Option<String>,
    #[serde(default)]
    pub spectral_features: Vec<f32>,
    #[serde(default)]
    pub visual_features: Vec<f32>,
    #[serde(default)]
    pub sensor_readings: Vec<f32>,
    pub spatial_xyz: Option<[f32; 3]>,
    pub pmest: PmestFacets,
    /// Topic-locus `10,240`-bit hologram ($\Pi_0$ semantic/carrier invariant).
    #[serde(skip)]
    pub locus_hv: SemanticHologram10K,
    /// Multi-scale temporal `10,240`-bit hologram (unpermuted).
    #[serde(skip)]
    pub temporal_hv: SemanticHologram10K,
    /// Native spectral/visual/sensor `10,240`-bit hologram (unpermuted).
    #[serde(skip)]
    pub media_hv: SemanticHologram10K,
    /// Spatial & source-authority `10,240`-bit hologram (unpermuted).
    #[serde(skip)]
    pub spatial_hv: SemanticHologram10K,
    /// Unified 4-axis superposed `10,240`-bit hologram:
    /// $H_{\text{state}} = \text{Bundle}(H_{\text{sem}}, \Pi_{41}(H_{\text{time}}), \Pi_{83}(H_{\text{media}}), \Pi_{127}(H_{\text{space}}))$.
    #[serde(skip)]
    pub composite_hv: SemanticHologram10K,
    /// Sorted 64-bit hashes of salient tokens for zero-allocation L1 query scoring.
    #[serde(skip)]
    pub token_hashes: Vec<u64>,
    /// Compact 64-byte (`512`-bit) content shingle sketch for sub-microsecond L1 resonance filtering.
    pub carrier_sketch: [u64; 8],
    pub ingested_at_ms: u64,
}

impl MorphicStateObject {
    /// Convert back to canonical `MorphicClaimInput` for bit-exact CoW world merge / replay.
    #[must_use]
    pub fn to_claim_input(&self) -> MorphicClaimInput {
        MorphicClaimInput {
            seam: self.seam.clone(),
            media_id: self.media_id.clone(),
            citation_uri: self.citation_uri.clone(),
            modality: self.modality,
            speaker: self.speaker.clone(),
            channel_owner: self.channel_owner.clone(),
            t_start_ms: self.t_start_ms,
            t_end_ms: self.t_end_ms,
            media_duration_ms: self.media_duration_ms,
            quote: self.quote.clone(),
            statement: self.statement.clone(),
            upstream_source_blake3: self.upstream_source_blake3.clone(),
            verification_mask: Some(self.verification_mask.clone()),
            spectral_features: self.spectral_features.clone(),
            visual_features: self.visual_features.clone(),
            sensor_readings: self.sensor_readings.clone(),
            spatial_xyz: self.spatial_xyz,
            pmest: Some(self.pmest.clone()),
        }
    }
}

/// Locally deformable attractor basin in Hamming space (`0` B-trees, `0` posting lists).
#[derive(Debug, Clone)]
pub struct DeformableAttractorBasin {
    pub basin_id: u16,
    /// Signed plastic potential landscape (`[-32000, 32000]`): deepens as corroborating states
    /// settle into the basin without re-indexing the rest of the store.
    pub potential: Vec<i16>,
    /// Live `10,240`-bit basin prototype thresholded from `potential` + member superposition.
    pub centroid_hv: SemanticHologram10K,
    /// Fixed `64`-byte (`512`-bit) L1 union sketch of all carriers resting in this basin.
    pub carrier_sketch: [u64; 8],
    /// Indices into `DeformableAttractorStore::states`.
    pub member_indices: Vec<usize>,
    pub affirmative_count: u32,
    pub negative_count: u32,
    pub contested_count: u32,
    /// Spin-glass frustration $\Phi_b \in [0.0, 1.0]$: rises when opposing polarities co-inhabit
    /// the same topic valley (never resolved or averaged away!).
    pub frustration_index: f64,
    pub total_deformations: u64,
}

impl DeformableAttractorBasin {
    fn new(basin_id: u16) -> Self {
        Self {
            basin_id,
            potential: vec![0i16; BASIN_POTENTIAL_DIM],
            centroid_hv: SemanticHologram10K {
                words: vec![0u64; HOLO_WORDS],
            },
            carrier_sketch: [0u64; 8],
            member_indices: Vec::new(),
            affirmative_count: 0,
            negative_count: 0,
            contested_count: 0,
            frustration_index: 0.0,
            total_deformations: 0,
        }
    }

    /// Mean absolute depth of the local potential valley (higher = deeper, sharper attractor well).
    pub fn mean_well_depth(&self) -> f64 {
        if self.potential.is_empty() {
            return 0.0;
        }
        let sum: u64 = self
            .potential
            .iter()
            .map(|&v| v.unsigned_abs() as u64)
            .sum();
        (sum as f64) / (self.potential.len() as f64)
    }

    fn deform_with(&mut self, state_idx: usize, state: &MorphicStateObject) {
        self.member_indices.push(state_idx);
        self.total_deformations += 1;
        for (dst, &src) in self
            .carrier_sketch
            .iter_mut()
            .zip(state.carrier_sketch.iter())
        {
            *dst |= src;
        }
        match state.polarity {
            AssertionPolarity::Affirmative => self.affirmative_count += 1,
            AssertionPolarity::NegativeOrFalsifying => self.negative_count += 1,
            AssertionPolarity::ContestedOrRetracted => self.contested_count += 1,
        }
        let total =
            (self.affirmative_count + self.negative_count + self.contested_count).max(1) as f64;
        let minority_opposition = (self.negative_count + self.contested_count)
            .min(self.affirmative_count.max(self.contested_count))
            as f64;
        // Spin-glass frustration: 0.0 when all claims align, approaches 1.0 under balanced 50/50 dipole tension.
        self.frustration_index = ((2.0 * minority_opposition) / total)
            .max(if self.contested_count > 0 { 0.35 } else { 0.0 })
            .min(1.0);

        // Plastically deform the 256-synapse potential landscape from the state's locus hologram
        for i in 0..BASIN_POTENTIAL_DIM {
            let w_idx = (i * 3) % HOLO_WORDS;
            let b_idx = (i * 11) % 64;
            let bit_on = ((state.locus_hv.words[w_idx] >> b_idx) & 1) == 1;
            let delta: i16 = if bit_on { 1 } else { -1 };
            self.potential[i] = self.potential[i]
                .saturating_add(delta)
                .clamp(-32_000, 32_000);
        }

        // Incrementally update the 10,240-bit centroid in-place via 3-way bitwise majority (`0` heap allocs!):
        if self.member_indices.len() == 1 {
            self.centroid_hv = state.composite_hv.clone();
        } else {
            for ((cw, &aw), &bw) in self
                .centroid_hv
                .words
                .iter_mut()
                .zip(state.composite_hv.words.iter())
                .zip(state.locus_hv.words.iter())
            {
                let old = *cw;
                *cw = (old & aw) | (aw & bw) | (old & bw);
            }
        }
    }
}

/// Summary snapshot of a live Attractor Basin (`sys_morphic_basins`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BasinSummary {
    pub basin_id: u16,
    pub member_count: usize,
    pub mean_well_depth: f64,
    pub frustration_index: f64,
    pub affirmative_count: u32,
    pub negative_count: u32,
    pub contested_count: u32,
    pub sketch_popcnt: u32,
    pub total_deformations: u64,
}

/// Explicit non-arbiter contradiction dipole: surfaces two opposing timestamped claims in the
/// same topic valley without ever declaring a winner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContradictionDipole {
    pub basin_id: u16,
    pub claim_a_cid: String,
    pub claim_a_speaker: String,
    pub claim_a_citation: String,
    pub claim_a_quote: String,
    pub claim_b_cid: String,
    pub claim_b_speaker: String,
    pub claim_b_citation: String,
    pub claim_b_quote: String,
    /// Shared topic-locus Hamming resonance in `[0.0, 1.0]`.
    pub locus_resonance: f64,
    /// Divergence across assertion polarity & full hologram (`1.0 - composite_resonance`).
    pub assertion_divergence: f64,
    /// Always `"non_arbiter_preserved"` — Scholar × JouleDB surfaces fault lines, never resolves them.
    pub resolution_stance: String,
}

/// Multi-axis query against the morphic substrate (zero tags or table names required).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MorphicDistinctionQuery {
    /// Natural-language spoken phrase, concept, or claim fragment.
    #[serde(default)]
    pub query_text: String,
    /// Optional target temporal window `(t_start_ms, t_end_ms)` to probe via $\Pi_{41}$.
    #[serde(default)]
    pub time_window_ms: Option<(u64, u64)>,
    /// Optional native acoustic/spectral frame to probe via $\Pi_{83}$.
    #[serde(default)]
    pub spectral_probe: Vec<f32>,
    /// Optional visual patch DCT probe via $\Pi_{83}$.
    #[serde(default)]
    pub visual_probe: Vec<f32>,
    /// Optional physical sensor vector probe via $\Pi_{83}$.
    #[serde(default)]
    pub sensor_probe: Vec<f32>,
    /// Optional 3D spatial pose `[x, y, z]` to probe via $\Pi_{127}$.
    #[serde(default)]
    pub spatial_probe: Option<[f32; 3]>,
    /// Optional modality filter (if `None`, searches cross-modally across all media!).
    #[serde(default)]
    pub modality_filter: Option<MorphicModality>,
    /// Maximum states to distinguish (`default = 8`).
    #[serde(default)]
    pub limit: Option<usize>,
    /// Maximum deformable basins to enter (`default = 12` out of `256`).
    #[serde(default)]
    pub max_basins_to_probe: Option<usize>,
}

/// Single distinguished timestamped state returned alongside its axis-by-axis separability scores.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistinguishedStateHit {
    pub content_cid: String,
    pub basin_id: u16,
    pub seam: String,
    pub media_id: String,
    pub citation_uri: String,
    pub modality: MorphicModality,
    pub speaker: String,
    pub channel_owner: String,
    pub t_start_ms: u64,
    pub t_end_ms: u64,
    pub quote: String,
    pub statement: String,
    pub polarity: AssertionPolarity,
    pub verification_mask: String,
    /// Combined separability score used to distinguish this state from the background superposition.
    pub distinction_score: f64,
    pub semantic_resonance: f64,
    pub temporal_resonance: f64,
    pub media_resonance: f64,
    pub spatial_resonance: f64,
    /// Enriched Ranganathan `PMEST` facets with `pmest.energy` populated by this distinction receipt!
    pub pmest: PmestFacets,
}

/// First-class cryptographic **Price-per-Distinction Receipt** (`Scholar × JouleDB`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PricePerDistinctionReceipt {
    pub receipt_id: String,
    pub query_text: String,
    pub modalities_probed: Vec<String>,
    pub attractor_kind: String,
    pub attractor_id: u8,
    pub pool_states_total: usize,
    pub active_basins_total: usize,
    pub basins_probed: usize,
    pub candidates_evaluated: usize,
    pub states_distinguished: usize,
    pub states_eliminated: usize,
    /// Information-theoretic Shannon bits of state + sub-recording timestamp distinction ($\Delta H_{\text{bits}}$).
    pub distinction_bits: f64,
    /// Hardware-segregated energy provenance: `"reported_j"` (RAPL / IOKit SMC) or `"est_j"` (modeled).
    pub energy_evidence: String,
    pub energy_source: String,
    pub energy_joules: f64,
    pub energy_pj: u64,
    pub native_attractor_floor_pj: u64,
    pub llm_refusal_baseline_pj: u64,
    /// Primary observable currency metric: joules spent per resolved ground-truth state ($E / K$).
    pub joules_per_state_distinguished: f64,
    /// Thermodynamic efficiency per bit of resolved distinction ($E / \Delta H_{\text{bits}}$).
    pub joules_per_distinction_bit: f64,
    /// Ratio against the $300\text{ K}$ Landauer limit ($k_B T \ln 2 \approx 2.871 \times 10^{-21}\text{ J/bit}$).
    pub landauer_multiple: f64,
    /// How many times more energy an ungrounded LLM burns refusing/hallucinating (`10 mJ`) than
    /// JouleDB × Scholar spent surfacing the objective timestamped claim.
    pub refusal_visibility_ratio: f64,
    pub elapsed_us: f64,
    pub non_arbiter: bool,
    pub contradiction_dipoles_count: usize,
    pub contradiction_dipoles: Vec<ContradictionDipole>,
    /// Tags injected into `pmest.energy` on every distinguished hit.
    pub pmest_energy_tags: Vec<String>,
    pub receipt_blake3: String,
    pub merkle_root_hex: String,
    pub created_at_ms: u64,
}

/// Complete response from a `distinguish` operation: resolved states + joint thermodynamic receipt.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorphicDistinctionOutcome {
    pub hits: Vec<DistinguishedStateHit>,
    pub receipt: PricePerDistinctionReceipt,
}

/// Statistics returned after ingesting a gravity-well seam batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeamIngestReport {
    pub seam: String,
    pub ingested_new: usize,
    pub deduplicated_existing: usize,
    pub total_states_in_store: usize,
    pub active_basins: usize,
    pub frustrated_basins: usize,
    pub sample_content_cids: Vec<String>,
}

/// Durable & mitotic status snapshot of `DeformableAttractorStore` (`sys_morphic_status`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorphicStoreStatus {
    pub total_states: usize,
    pub active_basins: usize,
    pub coarse_roots_active: usize,
    pub mitotic_roots_split: usize,
    pub mitotic_splits_total: u64,
    pub frustrated_basins: usize,
    pub receipts_total: usize,
    pub accessible_tv_states: usize,
    pub eu_ai_act_art50_states: usize,
    pub morphic_state_root_hex: String,
    pub receipt_merkle_root_hex: String,
}

/// Result of 5th-sort algebraic `MERGE WORLD` over content-addressed Morphic Memory (`non_arbiter = true`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorphicWorldMergeReport {
    pub source_states_total: usize,
    pub merged_new_states: usize,
    pub deduplicated_existing: usize,
    pub target_states_after: usize,
    pub target_morphic_root_hex: String,
    pub non_arbiter: bool,
}

#[derive(Serialize, Deserialize)]
struct Jms1PersistedHeader {
    states: Vec<MorphicStateObject>,
    receipts: Vec<PricePerDistinctionReceipt>,
    receipt_leaves_blake3: Vec<[u8; 32]>,
}

/// The content-native, locally deformable Attractor & Price-per-Distinction store.
#[derive(Clone)]
pub struct DeformableAttractorStore {
    states: Vec<MorphicStateObject>,
    cid_to_idx: HashMap<String, usize>,
    basins: BTreeMap<u16, DeformableAttractorBasin>,
    /// Coarse 8-bit (`0..255`) L1 union sketches (`16 KiB` fixed) + centroid prototypes for `O(256)` Stage 1 pruning.
    coarse_sketches: Box<[[u64; 8]; MAX_BASINS]>,
    coarse_centroids: Vec<SemanticHologram10K>,
    coarse_counts: [u32; MAX_BASINS],
    /// Coarse roots (`0..255`) that exceeded `MITOSIS_THRESHOLD` and divided into fine sub-basins `256 + (root << 4) + nibble`.
    mitotic_roots: BTreeSet<u16>,
    mitotic_splits_total: u64,
    receipts: Vec<PricePerDistinctionReceipt>,
    receipt_leaves_blake3: Vec<[u8; 32]>,
}

impl Default for DeformableAttractorStore {
    fn default() -> Self {
        Self::new()
    }
}

impl DeformableAttractorStore {
    pub fn new() -> Self {
        Self {
            states: Vec::new(),
            cid_to_idx: HashMap::new(),
            basins: BTreeMap::new(),
            coarse_sketches: Box::new([[0u64; 8]; MAX_BASINS]),
            coarse_centroids: (0..MAX_BASINS)
                .map(|_| SemanticHologram10K {
                    words: vec![0u64; HOLO_WORDS],
                })
                .collect(),
            coarse_counts: [0u32; MAX_BASINS],
            mitotic_roots: BTreeSet::new(),
            mitotic_splits_total: 0,
            receipts: Vec::new(),
            receipt_leaves_blake3: Vec::new(),
        }
    }

    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    pub fn active_basin_count(&self) -> usize {
        self.basins.len()
    }

    pub fn mitotic_splits_total(&self) -> u64 {
        self.mitotic_splits_total
    }

    pub fn states(&self) -> &[MorphicStateObject] {
        &self.states
    }

    pub fn receipts(&self) -> &[PricePerDistinctionReceipt] {
        &self.receipts
    }

    /// Deterministic `BLAKE3` Merkle/set digest over all sorted `cid:blake3:<hex>` identities.
    /// Invariant to insertion order (`A ∪ B == B ∪ A`), powering 5th-sort `WorldCommit` roots!
    #[must_use]
    pub fn morphic_state_root_hex(&self) -> String {
        if self.cid_to_idx.is_empty() {
            return blake3::hash(b"jouledb.empty_morphic_world_root.v1")
                .to_hex()
                .to_string();
        }
        let mut cids: Vec<&str> = self.cid_to_idx.keys().map(String::as_str).collect();
        cids.sort_unstable();
        let mut h = blake3::Hasher::new();
        h.update(b"jouledb.morphic_world_root.v1\0");
        h.update(&(cids.len() as u64).to_le_bytes());
        for cid in cids {
            h.update(cid.as_bytes());
            h.update(b"\0");
        }
        h.finalize().to_hex().to_string()
    }

    /// Snapshot runtime, mitotic, accessibility, and cryptographic status (`GET /api/v1/scholar/status`).
    #[must_use]
    pub fn status_snapshot(&self) -> MorphicStoreStatus {
        let coarse_roots_active = self.coarse_counts.iter().filter(|&&c| c > 0).count();
        let frustrated_basins = self
            .basins
            .values()
            .filter(|b| b.frustration_index > 0.0)
            .count();
        let accessible_tv_states = self
            .states
            .iter()
            .filter(|s| {
                s.seam == "openie_tv"
                    || s.pmest.matter.iter().any(|m| {
                        m.starts_with("wcag:") || m == "braille_html" || m == "audio_description"
                    })
            })
            .count();
        let eu_ai_act_art50_states = self
            .states
            .iter()
            .filter(|s| {
                s.pmest
                    .matter
                    .iter()
                    .any(|m| m == "eu_ai_act:art50_synthetic_speech")
            })
            .count();
        MorphicStoreStatus {
            total_states: self.states.len(),
            active_basins: self.basins.len(),
            coarse_roots_active,
            mitotic_roots_split: self.mitotic_roots.len(),
            mitotic_splits_total: self.mitotic_splits_total,
            frustrated_basins,
            receipts_total: self.receipts.len(),
            accessible_tv_states,
            eu_ai_act_art50_states,
            morphic_state_root_hex: self.morphic_state_root_hex(),
            receipt_merkle_root_hex: compute_blake3_merkle_root(&self.receipt_leaves_blake3),
        }
    }

    /// Commutative content-addressed set-union merge for 5th-sort `MERGE WORLD` (`non_arbiter = true`).
    /// Never overwrites or adjudicates opposing claims: every novel `cid:blake3:<hex>` is preserved!
    pub fn merge_from(&mut self, other: &Self) -> MorphicWorldMergeReport {
        let mut merged_new = 0usize;
        let mut dedup = 0usize;
        for st in &other.states {
            if self.cid_to_idx.contains_key(&st.content_cid) {
                dedup += 1;
            } else {
                let (_, is_new, _) = self.ingest_state(st.to_claim_input());
                if is_new {
                    merged_new += 1;
                } else {
                    dedup += 1;
                }
            }
        }
        MorphicWorldMergeReport {
            source_states_total: other.states.len(),
            merged_new_states: merged_new,
            deduplicated_existing: dedup,
            target_states_after: self.states.len(),
            target_morphic_root_hex: self.morphic_state_root_hex(),
            non_arbiter: true,
        }
    }

    /// Atomically checkpoint the entire `DeformableAttractorStore` (including precomputed 4-axis
    /// `10,240`-bit VSA holograms and `PricePerDistinctionReceipt` Merkle leaves) into a `BLAKE3`-verified
    /// `JMS1\x01` NVMe snapshot file via write-temp + `sync_all` + `rename`.
    pub fn save_jms1_file(&self, path: &Path) -> Result<u64, String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| format!("create dir failed: {e}"))?;
        }
        let header = Jms1PersistedHeader {
            states: self.states.clone(),
            receipts: self.receipts.clone(),
            receipt_leaves_blake3: self.receipt_leaves_blake3.clone(),
        };
        let json_bytes = serde_json::to_vec(&header)
            .map_err(|e| format!("JMS1 header serialize failed: {e}"))?;

        // Pack 5 × 160 u64 words (6,400 bytes/state) of precomputed holograms so reload is O(N) memcpy!
        let holo_bytes_len = self.states.len().saturating_mul(5 * HOLO_WORDS * 8);
        let mut payload = Vec::with_capacity(8 + json_bytes.len() + holo_bytes_len);
        payload.extend_from_slice(&(json_bytes.len() as u64).to_le_bytes());
        payload.extend_from_slice(&json_bytes);
        for st in &self.states {
            for hv in [
                &st.locus_hv,
                &st.temporal_hv,
                &st.media_hv,
                &st.spatial_hv,
                &st.composite_hv,
            ] {
                for i in 0..HOLO_WORDS {
                    let w = hv.words.get(i).copied().unwrap_or(0);
                    payload.extend_from_slice(&w.to_le_bytes());
                }
            }
        }

        let digest = blake3::hash(&payload);
        let mut out = Vec::with_capacity(8 + 8 + 32 + payload.len());
        out.extend_from_slice(JMS1_MAGIC);
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(digest.as_bytes());
        out.extend_from_slice(&payload);

        let tmp_path = path.with_extension("jms1.tmp");
        {
            use std::io::Write;
            let mut f = std::fs::File::create(&tmp_path)
                .map_err(|e| format!("JMS1 open tmp failed: {e}"))?;
            f.write_all(&out)
                .map_err(|e| format!("JMS1 write failed: {e}"))?;
            f.sync_all()
                .map_err(|e| format!("JMS1 fsync failed: {e}"))?;
        }
        std::fs::rename(&tmp_path, path).map_err(|e| format!("JMS1 atomic rename failed: {e}"))?;
        Ok(out.len() as u64)
    }

    /// Load and cryptographically verify a `BLAKE3`-authenticated `JMS1\x01` NVMe snapshot file,
    /// reconstructing all mitotic attractor basins and sorted token hashes in `O(N)` without re-encoding VSA!
    pub fn load_jms1_file(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read(path).map_err(|e| format!("JMS1 read failed: {e}"))?;
        if raw.len() < 48 {
            return Err("JMS1 truncated header (< 48 bytes)".to_string());
        }
        if &raw[..8] != JMS1_MAGIC {
            return Err("JMS1 magic mismatch".to_string());
        }
        let mut len_buf = [0u8; 8];
        len_buf.copy_from_slice(&raw[8..16]);
        let payload_len = u64::from_le_bytes(len_buf) as usize;
        if raw.len() != 48usize.saturating_add(payload_len) {
            return Err("JMS1 payload length mismatch".to_string());
        }
        let expected_hash = &raw[16..48];
        let payload = &raw[48..];
        let actual_hash = blake3::hash(payload);
        if actual_hash.as_bytes() != expected_hash {
            return Err(
                "JMS1 BLAKE3 integrity verification failed (corrupted or tampered snapshot)"
                    .to_string(),
            );
        }
        if payload.len() < 8 {
            return Err("JMS1 missing JSON length prefix".to_string());
        }
        let mut jlen_buf = [0u8; 8];
        jlen_buf.copy_from_slice(&payload[..8]);
        let json_len = u64::from_le_bytes(jlen_buf) as usize;
        if payload.len() < 8usize.saturating_add(json_len) {
            return Err("JMS1 truncated JSON header".to_string());
        }
        let header: Jms1PersistedHeader = serde_json::from_slice(&payload[8..8 + json_len])
            .map_err(|e| format!("JMS1 JSON decode failed: {e}"))?;

        let holo_slice = &payload[8 + json_len..];
        let expected_holo_bytes = header.states.len().saturating_mul(5 * HOLO_WORDS * 8);
        if holo_slice.len() != expected_holo_bytes {
            return Err("JMS1 packed hologram section size mismatch".to_string());
        }

        let mut store = Self::new();
        store.receipts = header.receipts;
        store.receipt_leaves_blake3 = header.receipt_leaves_blake3;

        let mut cursor = 0usize;
        let read_hv = |buf: &[u8], cur: &mut usize| -> SemanticHologram10K {
            let mut words = Vec::with_capacity(HOLO_WORDS);
            for _ in 0..HOLO_WORDS {
                let mut wb = [0u8; 8];
                wb.copy_from_slice(&buf[*cur..*cur + 8]);
                *cur += 8;
                words.push(u64::from_le_bytes(wb));
            }
            SemanticHologram10K { words }
        };

        for mut st in header.states {
            st.locus_hv = read_hv(holo_slice, &mut cursor);
            st.temporal_hv = read_hv(holo_slice, &mut cursor);
            st.media_hv = read_hv(holo_slice, &mut cursor);
            st.spatial_hv = read_hv(holo_slice, &mut cursor);
            st.composite_hv = read_hv(holo_slice, &mut cursor);
            let combined_text = if st.statement.is_empty() || st.statement == st.quote {
                st.quote.clone()
            } else if st.quote.is_empty() {
                st.statement.clone()
            } else {
                format!("{} {}", st.statement, st.quote)
            };
            st.token_hashes = compute_sorted_token_hashes(&combined_text);
            store.insert_prebuilt_state(st);
        }
        Ok(store)
    }

    fn insert_prebuilt_state(&mut self, mut obj: MorphicStateObject) -> u16 {
        let routing_hv = if obj.quote.trim().is_empty() && obj.statement.trim().is_empty() {
            &obj.media_hv
        } else {
            &obj.locus_hv
        };
        let coarse_root = compute_attractor_basin_id(routing_hv);
        let c_idx = (coarse_root as usize) % MAX_BASINS;
        for (dst, &src) in self.coarse_sketches[c_idx]
            .iter_mut()
            .zip(obj.carrier_sketch.iter())
        {
            *dst |= src;
        }
        self.coarse_counts[c_idx] = self.coarse_counts[c_idx].saturating_add(1);
        if self.coarse_counts[c_idx] == 1 {
            self.coarse_centroids[c_idx] = obj.composite_hv.clone();
        } else {
            for ((cw, &aw), &bw) in self.coarse_centroids[c_idx]
                .words
                .iter_mut()
                .zip(obj.composite_hv.words.iter())
                .zip(obj.locus_hv.words.iter())
            {
                let old = *cw;
                *cw = (old & aw) | (aw & bw) | (old & bw);
            }
        }

        let target_basin = if self.mitotic_roots.contains(&coarse_root) {
            let nibble = compute_fine_subbasin_nibble(routing_hv);
            256u16 + (coarse_root << 4) + nibble
        } else {
            coarse_root
        };
        obj.basin_id = target_basin;

        let idx = self.states.len();
        self.cid_to_idx.insert(obj.content_cid.clone(), idx);
        let should_split = {
            let basin = self
                .basins
                .entry(target_basin)
                .or_insert_with(|| DeformableAttractorBasin::new(target_basin));
            basin.deform_with(idx, &obj);
            target_basin < 256 && basin.member_indices.len() > MITOSIS_THRESHOLD
        };
        self.states.push(obj);

        if should_split {
            self.perform_local_mitosis(coarse_root);
            return self.states[idx].basin_id;
        }
        target_basin
    }

    /// Locally divide a saturated coarse basin (`0..255`) into up to `16` fine mitotic sub-basins
    /// (`256 + (root << 4) + nibble`) in `O(MITOSIS_THRESHOLD)` without touching any other basin!
    fn perform_local_mitosis(&mut self, coarse_root: u16) {
        let Some(old_basin) = self.basins.remove(&coarse_root) else {
            return;
        };
        self.mitotic_roots.insert(coarse_root);
        self.mitotic_splits_total = self.mitotic_splits_total.saturating_add(1);
        for m_idx in old_basin.member_indices {
            let nibble = {
                let st = &self.states[m_idx];
                let routing_hv = if st.quote.trim().is_empty() && st.statement.trim().is_empty() {
                    &st.media_hv
                } else {
                    &st.locus_hv
                };
                compute_fine_subbasin_nibble(routing_hv)
            };
            let child_id = 256u16 + (coarse_root << 4) + nibble;
            self.states[m_idx].basin_id = child_id;
            let st_ref = &self.states[m_idx];
            let child = self
                .basins
                .entry(child_id)
                .or_insert_with(|| DeformableAttractorBasin::new(child_id));
            child.deform_with(m_idx, st_ref);
        }
    }

    pub fn basin_summaries(&self) -> Vec<BasinSummary> {
        self.basins
            .values()
            .map(|b| BasinSummary {
                basin_id: b.basin_id,
                member_count: b.member_indices.len(),
                mean_well_depth: (b.mean_well_depth() * 1000.0).round() / 1000.0,
                frustration_index: (b.frustration_index * 10_000.0).round() / 10_000.0,
                affirmative_count: b.affirmative_count,
                negative_count: b.negative_count,
                contested_count: b.contested_count,
                sketch_popcnt: b.carrier_sketch.iter().map(|w| w.count_ones()).sum(),
                total_deformations: b.total_deformations,
            })
            .collect()
    }

    /// Ingest a single content-native media/claim state into the deformable attractor field.
    /// Returns `(content_cid, was_newly_inserted, basin_id)`.
    pub fn ingest_state(&mut self, input: MorphicClaimInput) -> (String, bool, u16) {
        let content_cid = compute_claim_input_cid(&input);
        if let Some(&existing_idx) = self.cid_to_idx.get(&content_cid) {
            let b_id = self.states[existing_idx].basin_id;
            return (content_cid, false, b_id);
        }
        let obj = build_morphic_state_object(content_cid.clone(), input);
        let assigned_basin = self.insert_prebuilt_state(obj);
        (content_cid, true, assigned_basin)
    }

    /// Parallel multi-core batch ingestion into the deformable attractor field.
    ///
    /// Computes `BLAKE3` `content_cid`s and `10,240`-bit 4-axis VSA holograms (`locus_hv`,
    /// `temporal_hv`, `media_hv`, `spatial_hv`, `composite_hv`, `carrier_sketch`) across Rayon
    /// worker threads using the Vertical Bit-Sliced Ripple-Carry `bundle_slices` engine and
    /// thread-local `SymbolHvCache`, then performs deterministic sequential basin assignment and
    /// mitotic division so `morphic_state_root_hex` is **100% bit-for-bit identical** to
    /// sequential `ingest_state`!
    pub fn ingest_states_batch(
        &mut self,
        inputs: Vec<MorphicClaimInput>,
    ) -> Vec<(String, bool, u16)> {
        if inputs.is_empty() {
            return Vec::new();
        }
        if inputs.len() == 1 {
            let mut it = inputs.into_iter();
            return match it.next() {
                Some(inp) => vec![self.ingest_state(inp)],
                None => Vec::new(),
            };
        }

        let cids: Vec<String> = if inputs.len() >= 32 {
            inputs.par_iter().map(compute_claim_input_cid).collect()
        } else {
            inputs.iter().map(compute_claim_input_cid).collect()
        };

        let mut results: Vec<(String, bool, u16)> = Vec::with_capacity(inputs.len());
        let mut seen_in_batch: HashMap<String, usize> = HashMap::with_capacity(inputs.len());
        let mut unique_to_build: Vec<(usize, String, MorphicClaimInput)> = Vec::new();
        // Track duplicate input slots referencing an earlier slot in this same batch:
        let mut batch_dup_of_first: Vec<(usize, usize)> = Vec::new();

        for (idx, (inp, cid)) in inputs.into_iter().zip(cids.into_iter()).enumerate() {
            if let Some(&existing_idx) = self.cid_to_idx.get(&cid) {
                let b_id = self.states[existing_idx].basin_id;
                results.push((cid, false, b_id));
            } else if let Some(&first_slot) = seen_in_batch.get(&cid) {
                results.push((cid, false, 0));
                batch_dup_of_first.push((idx, first_slot));
            } else {
                seen_in_batch.insert(cid.clone(), idx);
                results.push((cid.clone(), true, 0));
                unique_to_build.push((idx, cid, inp));
            }
        }

        let built: Vec<(usize, MorphicStateObject)> = if unique_to_build.len() >= 8 {
            unique_to_build
                .into_par_iter()
                .map(|(slot_idx, cid, inp)| (slot_idx, build_morphic_state_object(cid, inp)))
                .collect()
        } else {
            unique_to_build
                .into_iter()
                .map(|(slot_idx, cid, inp)| (slot_idx, build_morphic_state_object(cid, inp)))
                .collect()
        };

        for (slot_idx, obj) in built {
            let assigned = self.insert_prebuilt_state(obj);
            results[slot_idx].2 = assigned;
        }
        // Re-read final `basin_id` after any mitotic sub-basin splits during the batch
        for (slot_idx, first_slot) in batch_dup_of_first {
            let cid = &results[first_slot].0;
            let final_basin = self
                .cid_to_idx
                .get(cid)
                .map(|&si| self.states[si].basin_id)
                .unwrap_or(results[first_slot].2);
            results[slot_idx].2 = final_basin;
        }
        for res in &mut results {
            if res.1
                && let Some(&si) = self.cid_to_idx.get(&res.0)
            {
                res.2 = self.states[si].basin_id;
            }
        }

        results
    }

    /// Batch-ingest `inputs` for `seam` and summarize as a [`SeamIngestReport`].
    pub fn ingest_states_batch_report(
        &mut self,
        seam: &str,
        inputs: Vec<MorphicClaimInput>,
    ) -> SeamIngestReport {
        let outcomes = self.ingest_states_batch(inputs);
        let mut ingested_new = 0usize;
        let mut deduplicated = 0usize;
        let mut sample_cids = Vec::with_capacity(5);
        for (cid, is_new, _) in outcomes {
            if is_new {
                ingested_new += 1;
            } else {
                deduplicated += 1;
            }
            if sample_cids.len() < 5 {
                sample_cids.push(cid);
            }
        }
        self.make_ingest_report(seam, ingested_new, deduplicated, sample_cids)
    }

    /// Execute a multi-axis morphic distinction query and emit a Merkle-chained
    /// `PricePerDistinctionReceipt`.
    ///
    /// If `hardware_energy_sample` is `Some((joules, source_name))` (e.g. from Linux RAPL or
    /// macOS IOKit SMC), the receipt records `energy_evidence = "reported_j"`; otherwise it
    /// computes a transparent op-calibrated estimate tagged `energy_evidence = "est_j"`.
    pub fn distinguish(
        &mut self,
        query: &MorphicDistinctionQuery,
        hardware_energy_sample: Option<(f64, &str)>,
    ) -> MorphicDistinctionOutcome {
        let t0 = std::time::Instant::now();
        let limit = query.limit.unwrap_or(8).clamp(1, 64);
        let max_basins = query.max_basins_to_probe.unwrap_or(8).clamp(1, MAX_BASINS);

        let has_text = !query.query_text.trim().is_empty();
        let has_time = query.time_window_ms.is_some();
        let has_media = !query.spectral_probe.is_empty()
            || !query.visual_probe.is_empty()
            || !query.sensor_probe.is_empty();
        let has_space = query.spatial_probe.is_some();

        let mut modalities_probed = Vec::new();
        if has_text {
            modalities_probed.push("semantic_waveform".to_string());
        }
        if has_time {
            modalities_probed.push("temporal_phase".to_string());
        }
        if !query.spectral_probe.is_empty() {
            modalities_probed.push("audio_spectral".to_string());
        }
        if !query.visual_probe.is_empty() {
            modalities_probed.push("visual_dct".to_string());
        }
        if !query.sensor_probe.is_empty() {
            modalities_probed.push("physical_sensor".to_string());
        }
        if has_space {
            modalities_probed.push("spatial_3d".to_string());
        }
        if modalities_probed.is_empty() {
            modalities_probed.push("basin_scan".to_string());
        }

        // Select the canonical Periodic Stack of Intelligence AttractorKind matching the active axes:
        let attractor = select_attractor_kind(has_text, has_time, has_media, has_space);

        let q_sem_hv = if has_text {
            Some(encode_semantic_waveform(&query.query_text))
        } else {
            None
        };
        let q_time_hv = query
            .time_window_ms
            .map(|(ts, te)| encode_multiscale_temporal(ts, te.max(ts), 0));
        let q_media_hv = if has_media {
            let m = if !query.sensor_probe.is_empty() {
                MorphicModality::PhysicalSensor
            } else if !query.visual_probe.is_empty() && !query.spectral_probe.is_empty() {
                MorphicModality::Video
            } else if !query.visual_probe.is_empty() {
                MorphicModality::Image
            } else {
                MorphicModality::Audio
            };
            Some(encode_native_media_carrier(
                m,
                &query.query_text,
                &query.spectral_probe,
                &query.visual_probe,
                &query.sensor_probe,
            ))
        } else {
            None
        };
        let q_space_hv = query
            .spatial_probe
            .map(|xyz| encode_spatial_and_root("", "", Some(xyz)));

        let mut active_parts = Vec::with_capacity(4);
        if let Some(ref h) = q_sem_hv {
            active_parts.push(h.clone());
        }
        if let Some(ref h) = q_time_hv {
            active_parts.push(permute_words(h, 41, 7));
        }
        if let Some(ref h) = q_media_hv {
            active_parts.push(permute_words(h, 83, 19));
        }
        if let Some(ref h) = q_space_hv {
            active_parts.push(permute_words(h, 127, 31));
        }
        let q_composite_hv = SemanticHologram10K::bundle(&active_parts);
        let q_sketch = build_carrier_sketch(
            &query.query_text,
            "",
            "",
            &query.spectral_probe,
            &query.sensor_probe,
        );
        let q_sketch_bits: u32 = q_sketch.iter().map(|w| w.count_ones()).sum();
        let q_tokens = extract_salient_tokens(&query.query_text);
        let q_token_hashes: Vec<u64> = q_tokens.iter().map(|t| fnv1a_token_hash(t)).collect();

        // Stage 1: Two-level L1 Attractor Pruning (`<= 256` coarse roots in `16 KiB` L1 cache,
        // expanding ONLY mitotic child sub-basins `256 + (root << 4) + nibble` for winning roots!).
        let routing_hint_hv = q_sem_hv.as_ref().or(q_media_hv.as_ref());
        let primary_basin_hint = routing_hint_hv.map(compute_attractor_basin_id);
        let fine_nibble_hint = routing_hint_hv.map(compute_fine_subbasin_nibble);

        let mut coarse_scores: Vec<(u16, f64)> = Vec::with_capacity(MAX_BASINS);
        for c_idx in 0..MAX_BASINS {
            if self.coarse_counts[c_idx] == 0 {
                continue;
            }
            let root_id = c_idx as u16;
            let sketch_overlap: u32 = self.coarse_sketches[c_idx]
                .iter()
                .zip(q_sketch.iter())
                .map(|(&bw, &qw)| (bw & qw).count_ones())
                .sum();
            let sketch_recall = if q_sketch_bits > 0 {
                (sketch_overlap as f64) / (q_sketch_bits as f64)
            } else {
                0.0
            };
            let centroid_res = if active_parts.is_empty() {
                0.5
            } else {
                self.coarse_centroids[c_idx].resonance(&q_composite_hv)
            };
            let hamming_bonus = match primary_basin_hint {
                Some(hb) => {
                    let hd = (hb ^ root_id).count_ones();
                    if hd == 0 {
                        0.25
                    } else if hd == 1 {
                        0.12
                    } else {
                        0.0
                    }
                }
                None => 0.0,
            };
            coarse_scores.push((
                root_id,
                0.60 * sketch_recall + 0.40 * centroid_res + hamming_bonus,
            ));
        }
        coarse_scores.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut selected_basins: Vec<u16> = Vec::with_capacity(max_basins * 2);
        for &(root_id, _) in coarse_scores.iter().take(max_basins) {
            if self.mitotic_roots.contains(&root_id) {
                let child_start = 256u16 + (root_id << 4);
                let child_end = child_start + 15;
                let mut child_scores: Vec<(u16, f64)> = self
                    .basins
                    .range(child_start..=child_end)
                    .map(|(&cid, cb)| {
                        let ov: u32 = cb
                            .carrier_sketch
                            .iter()
                            .zip(q_sketch.iter())
                            .map(|(&bw, &qw)| (bw & qw).count_ones())
                            .sum();
                        let sr = if q_sketch_bits > 0 {
                            (ov as f64) / (q_sketch_bits as f64)
                        } else {
                            0.0
                        };
                        let cr = if active_parts.is_empty() {
                            0.5
                        } else {
                            cb.centroid_hv.resonance(&q_composite_hv)
                        };
                        let nib_bonus = match fine_nibble_hint {
                            Some(nh) => {
                                let nib = cid - child_start;
                                let nd = (nh ^ nib).count_ones();
                                if nd == 0 {
                                    0.20
                                } else if nd == 1 {
                                    0.08
                                } else {
                                    0.0
                                }
                            }
                            None => 0.0,
                        };
                        (cid, 0.65 * sr + 0.35 * cr + nib_bonus)
                    })
                    .collect();
                child_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
                for (cid, _) in child_scores.into_iter().take(2) {
                    selected_basins.push(cid);
                }
            } else {
                selected_basins.push(root_id);
            }
        }

        // Stage 2: Evaluate candidates inside the entered attractor valleys across all active axes.
        let mut candidates_evaluated = 0usize;
        let mut scored_hits: Vec<(usize, f64, f64, f64, f64, f64)> = Vec::new();
        let pure_text_sketch_gate =
            has_text && !has_time && !has_media && !has_space && q_sketch_bits >= 4;

        for bid in &selected_basins {
            if let Some(basin) = self.basins.get(bid) {
                let dense_basin = basin.member_indices.len() > 16;
                for &s_idx in &basin.member_indices {
                    let st = &self.states[s_idx];
                    if let Some(req_mod) = query.modality_filter
                        && st.modality != req_mod
                    {
                        continue;
                    }
                    let sketch_ov: u32 = st
                        .carrier_sketch
                        .iter()
                        .zip(q_sketch.iter())
                        .map(|(&sw, &qw)| (sw & qw).count_ones())
                        .sum();
                    if pure_text_sketch_gate && dense_basin && sketch_ov == 0 {
                        continue;
                    }
                    candidates_evaluated += 1;

                    let sem_res = match q_sem_hv {
                        Some(ref qh) => {
                            let holo_r = st.locus_hv.resonance(qh);
                            let sketch_r = if q_sketch_bits > 0 {
                                (sketch_ov as f64) / (q_sketch_bits as f64)
                            } else {
                                0.0
                            };
                            let tok_r = if sketch_ov > 0 {
                                fast_token_hash_overlap(&q_token_hashes, &st.token_hashes)
                            } else {
                                0.0
                            };
                            0.45 * holo_r + 0.25 * sketch_r + 0.30 * tok_r
                        }
                        None => 0.5,
                    };

                    let time_res = match (q_time_hv.as_ref(), query.time_window_ms) {
                        (Some(qt), Some((ws, we))) => {
                            let holo_t = st.temporal_hv.resonance(qt);
                            let overlaps = st.t_start_ms <= we.max(ws) && st.t_end_ms >= ws;
                            if overlaps {
                                (holo_t + 0.35).min(1.0)
                            } else {
                                holo_t * 0.75
                            }
                        }
                        _ => 0.5,
                    };

                    let media_res = match q_media_hv {
                        Some(ref qm) => st.media_hv.resonance(qm),
                        None => 0.5,
                    };

                    let space_res = match q_space_hv {
                        Some(ref qs) => st.spatial_hv.resonance(qs),
                        None => 0.5,
                    };

                    let mut active_axes = 0.0f64;
                    let mut weighted_sum = 0.0f64;
                    if has_text {
                        weighted_sum += 1.6 * sem_res;
                        active_axes += 1.6;
                    }
                    if has_time {
                        weighted_sum += 1.0 * time_res;
                        active_axes += 1.0;
                    }
                    if has_media {
                        weighted_sum += 1.2 * media_res;
                        active_axes += 1.2;
                    }
                    if has_space {
                        weighted_sum += 1.0 * space_res;
                        active_axes += 1.0;
                    }
                    let combined = if active_axes > 0.0 {
                        weighted_sum / active_axes
                    } else {
                        st.composite_hv.resonance(&q_composite_hv)
                    };
                    scored_hits.push((s_idx, combined, sem_res, time_res, media_res, space_res));
                }
            }
        }

        scored_hits.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored_hits.truncate(limit);

        // Stage 3: Surface non-arbiter contradiction dipoles among top hits AND co-basin members!
        let dipoles = self.detect_contradiction_dipoles(&scored_hits);

        let pool_total = self.states.len();
        let k_distinguished = scored_hits.len();
        let states_eliminated = pool_total.saturating_sub(k_distinguished);

        // Compute objective Shannon bits of distinction:
        //   1. Combinatorial state-selection bits: sum_{i=0..K-1} log2(N_pool / (i + 1))
        //   2. Temporal cue-localization bits: sum_{hit} log2(max(1, media_duration_ms / cue_span_ms))
        let mut distinction_bits = 0.0f64;
        if pool_total > 1 && k_distinguished > 0 {
            for i in 0..k_distinguished {
                let ratio = (pool_total as f64) / ((i + 1) as f64);
                if ratio > 1.0 {
                    distinction_bits += ratio.log2();
                }
            }
        }
        for &(s_idx, _, _, _, _, _) in &scored_hits {
            let st = &self.states[s_idx];
            let span_ms = st.t_end_ms.saturating_sub(st.t_start_ms).max(1_000);
            let dur_ms = if st.media_duration_ms > span_ms {
                st.media_duration_ms
            } else {
                // Default 10-minute spoken broadcast window when parent duration is unspecified
                600_000u64.max(span_ms)
            };
            let t_ratio = (dur_ms as f64) / (span_ms as f64);
            if t_ratio > 1.0 {
                distinction_bits += t_ratio.log2();
            }
        }

        let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        let native_floor_pj = attractor
            .native_floor_picojoules()
            .saturating_mul((candidates_evaluated.max(1)) as u64);

        // Strictly segregate hardware `reported_j` from op-count `est_j`!
        let (energy_joules, energy_pj, energy_evidence, energy_source) =
            match hardware_energy_sample {
                Some((j, src)) if j > 0.0 => {
                    let pj = (j * 1e12).round().max(1.0) as u64;
                    (j, pj, "reported_j".to_string(), src.to_string())
                }
                _ => {
                    // Analytical XNOR+POPCNT + L1 basin scan model (~650 pJ per 10,240-bit candidate + 250 nJ dispatch)
                    let modeled_pj = 250_000u64
                        .saturating_add((self.basins.len() as u64).saturating_mul(120))
                        .saturating_add((candidates_evaluated as u64).saturating_mul(650));
                    let modeled_j = (modeled_pj as f64) * 1e-12;
                    (
                        modeled_j,
                        modeled_pj,
                        "est_j".to_string(),
                        "amorphic_popcnt_analytical".to_string(),
                    )
                }
            };

        let j_per_state = if k_distinguished > 0 {
            energy_joules / (k_distinguished as f64)
        } else {
            energy_joules
        };
        let j_per_bit = if distinction_bits > 1e-9 {
            energy_joules / distinction_bits
        } else {
            energy_joules
        };
        let landauer_floor_j = distinction_bits.max(1.0) * LANDAUER_300K_J_PER_BIT;
        let landauer_multiple = energy_joules / landauer_floor_j;
        let llm_refusal_j = (LLM_REFUSAL_RESPONSE_PJ as f64) * 1e-12; // 1.0 J (~100-token LLM refusal)
        let refusal_visibility_ratio = llm_refusal_j / energy_joules.max(1e-15);

        let created_at_ms = now_epoch_ms();
        let mut receipt_hasher = blake3::Hasher::new();
        receipt_hasher.update(b"jouledb.price_per_distinction.v1\0");
        receipt_hasher.update(query.query_text.as_bytes());
        receipt_hasher.update(&pool_total.to_le_bytes());
        receipt_hasher.update(&k_distinguished.to_le_bytes());
        receipt_hasher.update(&energy_pj.to_le_bytes());
        receipt_hasher.update(energy_evidence.as_bytes());
        receipt_hasher.update(&created_at_ms.to_le_bytes());
        for &(s_idx, _, _, _, _, _) in &scored_hits {
            receipt_hasher.update(self.states[s_idx].content_cid.as_bytes());
        }
        let leaf_digest = receipt_hasher.finalize();
        let receipt_blake3 = leaf_digest.to_hex().to_string();
        let receipt_id = format!("ppd-{}", &receipt_blake3[..24]);

        self.receipt_leaves_blake3.push(*leaf_digest.as_bytes());
        let merkle_root_hex = compute_blake3_merkle_root(&self.receipt_leaves_blake3);

        let pmest_energy_tags = vec![
            format!("receipt:{receipt_id}"),
            format!("evidence:{energy_evidence}"),
            format!("j_per_state:{j_per_state:.9}"),
            format!("j_per_bit:{j_per_bit:.12}"),
            format!("attractor:{:?}", attractor),
        ];

        let hits: Vec<DistinguishedStateHit> = scored_hits
            .into_iter()
            .map(|(s_idx, score, sem_r, time_r, med_r, sp_r)| {
                let st = &self.states[s_idx];
                let mut pmest = st.pmest.clone();
                pmest.energy = pmest_energy_tags.clone();
                DistinguishedStateHit {
                    content_cid: st.content_cid.clone(),
                    basin_id: st.basin_id,
                    seam: st.seam.clone(),
                    media_id: st.media_id.clone(),
                    citation_uri: st.citation_uri.clone(),
                    modality: st.modality,
                    speaker: st.speaker.clone(),
                    channel_owner: st.channel_owner.clone(),
                    t_start_ms: st.t_start_ms,
                    t_end_ms: st.t_end_ms,
                    quote: st.quote.clone(),
                    statement: st.statement.clone(),
                    polarity: st.polarity,
                    verification_mask: st.verification_mask.clone(),
                    distinction_score: round6(score),
                    semantic_resonance: round6(sem_r),
                    temporal_resonance: round6(time_r),
                    media_resonance: round6(med_r),
                    spatial_resonance: round6(sp_r),
                    pmest,
                }
            })
            .collect();

        let receipt = PricePerDistinctionReceipt {
            receipt_id,
            query_text: query.query_text.clone(),
            modalities_probed,
            attractor_kind: format!("{:?}", attractor),
            attractor_id: attractor.id(),
            pool_states_total: pool_total,
            active_basins_total: self.basins.len(),
            basins_probed: selected_basins.len(),
            candidates_evaluated,
            states_distinguished: k_distinguished,
            states_eliminated,
            distinction_bits: round6(distinction_bits),
            energy_evidence,
            energy_source,
            energy_joules,
            energy_pj,
            native_attractor_floor_pj: native_floor_pj,
            llm_refusal_baseline_pj: LLM_REFUSAL_RESPONSE_PJ,
            joules_per_state_distinguished: j_per_state,
            joules_per_distinction_bit: j_per_bit,
            landauer_multiple,
            refusal_visibility_ratio,
            elapsed_us: round6(elapsed_us),
            non_arbiter: true,
            contradiction_dipoles_count: dipoles.len(),
            contradiction_dipoles: dipoles,
            pmest_energy_tags,
            receipt_blake3,
            merkle_root_hex,
            created_at_ms,
        };
        self.receipts.push(receipt.clone());

        MorphicDistinctionOutcome { hits, receipt }
    }

    /// Side-effect-free pruned L1-sketch + basin-valley `XNOR+POPCNT` resonance pass used by
    /// `ScholarMorphicRuntime::distinguish_metered` to calibrate hardware RAPL ticks (`reported_j`)
    /// without scanning unpruned basins or appending rehearsal receipts.
    pub fn dry_probe_resonance(&self, query: &MorphicDistinctionQuery) -> u64 {
        let max_basins = query.max_basins_to_probe.unwrap_or(8).clamp(1, MAX_BASINS);
        let q_hv = encode_semantic_waveform(&query.query_text);
        let q_sketch = build_carrier_sketch(
            &query.query_text,
            "",
            "",
            &query.spectral_probe,
            &query.sensor_probe,
        );
        let fine_hint = compute_fine_subbasin_nibble(&q_hv);
        let mut coarse_scores: Vec<(u16, u32)> = Vec::with_capacity(MAX_BASINS);
        for c_idx in 0..MAX_BASINS {
            if self.coarse_counts[c_idx] == 0 {
                continue;
            }
            let ov: u32 = self.coarse_sketches[c_idx]
                .iter()
                .zip(q_sketch.iter())
                .map(|(&bw, &qw)| (bw & qw).count_ones())
                .sum();
            coarse_scores.push((c_idx as u16, ov));
        }
        coarse_scores.sort_by(|a, b| b.1.cmp(&a.1));
        let mut acc = 0u64;
        for (root_id, _) in coarse_scores.into_iter().take(max_basins) {
            if self.mitotic_roots.contains(&root_id) {
                let child_id = 256u16 + (root_id << 4) + fine_hint;
                if let Some(basin) = self.basins.get(&child_id) {
                    acc = acc.wrapping_add((basin.centroid_hv.resonance(&q_hv) * 1024.0) as u64);
                    for &s_idx in basin.member_indices.iter().take(16) {
                        let st = &self.states[s_idx];
                        acc = acc.wrapping_add((st.locus_hv.resonance(&q_hv) * 1024.0) as u64);
                    }
                }
            } else if let Some(basin) = self.basins.get(&root_id) {
                acc = acc.wrapping_add((basin.centroid_hv.resonance(&q_hv) * 1024.0) as u64);
                for &s_idx in basin.member_indices.iter().take(16) {
                    let st = &self.states[s_idx];
                    acc = acc.wrapping_add((st.locus_hv.resonance(&q_hv) * 1024.0) as u64);
                }
            }
        }
        acc
    }

    fn detect_contradiction_dipoles(
        &self,
        scored_hits: &[(usize, f64, f64, f64, f64, f64)],
    ) -> Vec<ContradictionDipole> {
        // Collect candidate indices from top hits plus any opposing-polarity neighbors in their basins
        // (including mitotic sibling sub-basins under the same coarse 8-bit topic root!).
        let mut pool_indices: Vec<usize> = scored_hits.iter().map(|t| t.0).collect();
        for &(s_idx, _, _, _, _, _) in scored_hits {
            let bid = self.states[s_idx].basin_id;
            if let Some(basin) = self.basins.get(&bid)
                && basin.frustration_index > 0.0
            {
                for &m_idx in basin.member_indices.iter().take(16) {
                    if !pool_indices.contains(&m_idx) {
                        pool_indices.push(m_idx);
                    }
                }
            }
            if bid >= 256 {
                let root = coarse_root_of(bid);
                let c_start = 256u16 + (root << 4);
                for (_, sib) in self.basins.range(c_start..=c_start + 15) {
                    if sib.frustration_index > 0.0
                        || (sib.affirmative_count > 0
                            && (sib.negative_count + sib.contested_count) > 0)
                        || sib.negative_count > 0
                        || sib.contested_count > 0
                    {
                        for &m_idx in sib.member_indices.iter().take(6) {
                            if !pool_indices.contains(&m_idx) {
                                pool_indices.push(m_idx);
                            }
                        }
                    }
                }
            }
        }

        let mut dipoles = Vec::new();
        for i in 0..pool_indices.len() {
            for j in (i + 1)..pool_indices.len() {
                if dipoles.len() >= 8 {
                    return dipoles;
                }
                let a = &self.states[pool_indices[i]];
                let b = &self.states[pool_indices[j]];
                if a.content_cid == b.content_cid {
                    continue;
                }
                let polarities_oppose = (a.polarity == AssertionPolarity::Affirmative
                    && b.polarity != AssertionPolarity::Affirmative)
                    || (b.polarity == AssertionPolarity::Affirmative
                        && a.polarity != AssertionPolarity::Affirmative)
                    || (a.polarity == AssertionPolarity::ContestedOrRetracted
                        && b.polarity == AssertionPolarity::ContestedOrRetracted
                        && a.speaker != b.speaker);
                if !polarities_oppose {
                    continue;
                }
                let locus_res = a.locus_hv.resonance(&b.locus_hv);
                let shared_basin = coarse_root_of(a.basin_id) == coarse_root_of(b.basin_id);
                if shared_basin || locus_res >= 0.545 {
                    let comp_res = a.composite_hv.resonance(&b.composite_hv);
                    dipoles.push(ContradictionDipole {
                        basin_id: a.basin_id,
                        claim_a_cid: a.content_cid.clone(),
                        claim_a_speaker: a.speaker.clone(),
                        claim_a_citation: a.citation_uri.clone(),
                        claim_a_quote: a.quote.clone(),
                        claim_b_cid: b.content_cid.clone(),
                        claim_b_speaker: b.speaker.clone(),
                        claim_b_citation: b.citation_uri.clone(),
                        claim_b_quote: b.quote.clone(),
                        locus_resonance: round6(locus_res),
                        assertion_divergence: round6((1.0 - comp_res).clamp(0.0, 1.0)),
                        resolution_stance: "non_arbiter_preserved".to_string(),
                    });
                }
            }
        }
        dipoles
    }

    // ========================================================================
    // Gravity-Well Seam Adapters (`Scholar /api/ask`, `Podcast RSS`, `WebVTT`, `Bilibili`)
    // ========================================================================

    /// Ingest a live `https://scholar.askdavidc.ai/api/ask` response (`enriched_hits` or `hits`).
    pub fn ingest_scholar_ask_json(&mut self, payload: &JsonValue) -> SeamIngestReport {
        let empty_arr = Vec::new();
        let items = payload
            .get("enriched_hits")
            .and_then(|v| v.as_array())
            .or_else(|| payload.get("hits").and_then(|v| v.as_array()))
            .or_else(|| payload.get("claims").and_then(|v| v.as_array()))
            .or_else(|| payload.get("results").and_then(|v| v.as_array()))
            .unwrap_or(&empty_arr);

        let mut batch = Vec::with_capacity(items.len());
        for item in items {
            let hit = item.get("hit").unwrap_or(item);
            let media_id = hit
                .get("media_id")
                .or_else(|| hit.get("video_id"))
                .or_else(|| hit.get("idea_id"))
                .and_then(|v| v.as_str())
                .unwrap_or("scholar_unknown")
                .to_string();
            let t_start_s = hit.get("t_start").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let t_start_ms = (t_start_s.max(0.0) * 1_000.0).round() as u64;
            let t_end_ms = hit
                .get("t_end")
                .and_then(|v| v.as_f64())
                .map(|s| (s.max(t_start_s) * 1_000.0).round() as u64)
                .unwrap_or(t_start_ms + 8_000);
            let citation_uri = hit
                .get("citation")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| {
                    format!(
                        "https://scholar.askdavidc.ai/m/{media_id}#t={}s",
                        t_start_ms / 1000
                    )
                });
            let quote = hit
                .get("quote")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let statement = hit
                .get("statement")
                .and_then(|v| v.as_str())
                .unwrap_or(&quote)
                .to_string();
            let speaker = hit
                .get("speaker")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let channel_owner = hit
                .get("channel_owner")
                .and_then(|v| v.as_str())
                .unwrap_or(&speaker)
                .to_string();
            let modality_lbl = hit
                .get("modality")
                .and_then(|v| v.as_str())
                .unwrap_or("spoken");

            let mask = item
                .get("seven_axes")
                .and_then(|sa| sa.get("mask"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let source_blake3 = item
                .get("seven_axes")
                .and_then(|sa| sa.get("provenance"))
                .and_then(|pr| pr.get("source_blake3"))
                .or_else(|| hit.get("source_blake3"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());

            let pmest = item.get("pmest").map(parse_pmest_json);

            batch.push(MorphicClaimInput {
                seam: "scholar_commons".to_string(),
                media_id,
                citation_uri,
                modality: MorphicModality::from_label(modality_lbl),
                speaker,
                channel_owner,
                t_start_ms,
                t_end_ms,
                media_duration_ms: 0,
                quote,
                statement,
                upstream_source_blake3: source_blake3,
                verification_mask: mask,
                spectral_features: Vec::new(),
                visual_features: Vec::new(),
                sensor_readings: Vec::new(),
                spatial_xyz: None,
                pmest,
            });
        }
        self.ingest_states_batch_report("scholar_commons", batch)
    }

    /// Ingest a Podcasting 2.0 RSS feed (e.g. `https://research.openie.dev/radio/rss.xml` — 19 episodes)
    /// directly onto content-addressed morphic state objects without schema or directory scaffolding.
    pub fn ingest_podcast_rss_xml(&mut self, rss_xml: &str) -> SeamIngestReport {
        let mut batch = Vec::new();

        let channel_title =
            extract_xml_tag(rss_xml, "title").unwrap_or_else(|| "Podcast Feed".to_string());
        let mut rest = rss_xml;
        while let Some(item_start) = rest.find("<item>") {
            let after_item = &rest[item_start + 6..];
            let Some(item_end) = after_item.find("</item>") else {
                break;
            };
            let item_xml = &after_item[..item_end];
            rest = &after_item[item_end + 7..];

            let title = xml_unescape(&extract_xml_tag(item_xml, "title").unwrap_or_default());
            let link = extract_xml_tag(item_xml, "link").unwrap_or_default();
            let summary = xml_unescape(
                &extract_xml_tag(item_xml, "itunes:summary")
                    .or_else(|| extract_xml_tag(item_xml, "description"))
                    .unwrap_or_default(),
            );
            let dur_str = extract_xml_tag(item_xml, "itunes:duration").unwrap_or_default();
            let duration_ms = parse_hms_duration_ms(&dur_str);
            let enclosure_url = extract_xml_attr(item_xml, "enclosure", "url").unwrap_or(link);
            let guid = extract_xml_tag(item_xml, "guid").unwrap_or_else(|| {
                if !enclosure_url.is_empty() {
                    enclosure_url.clone()
                } else {
                    title.clone()
                }
            });
            let enclosure_bytes: f32 = extract_xml_attr(item_xml, "enclosure", "length")
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.0);

            let clean_body = summary
                .split(" — AI Persona Disclosure:")
                .next()
                .unwrap_or(&summary)
                .trim();
            let clauses: Vec<&str> = clean_body
                .split([';', '.'])
                .map(str::trim)
                .filter(|s| s.len() >= 24)
                .collect();

            if clauses.is_empty() {
                batch.push(MorphicClaimInput {
                    seam: "podcast_rss".to_string(),
                    media_id: guid,
                    citation_uri: enclosure_url,
                    modality: MorphicModality::Audio,
                    speaker: channel_title.clone(),
                    channel_owner: channel_title.clone(),
                    t_start_ms: 0,
                    t_end_ms: duration_ms.max(10_000),
                    media_duration_ms: duration_ms,
                    quote: title.clone(),
                    statement: title,
                    upstream_source_blake3: None,
                    verification_mask: Some("rss_enclosure".to_string()),
                    spectral_features: if enclosure_bytes > 0.0 {
                        vec![
                            enclosure_bytes / 1_000_000.0,
                            (duration_ms as f32) / 60_000.0,
                        ]
                    } else {
                        Vec::new()
                    },
                    visual_features: Vec::new(),
                    sensor_readings: Vec::new(),
                    spatial_xyz: None,
                    pmest: None,
                });
            } else {
                let n_cl = clauses.len() as u64;
                let step_ms = if duration_ms > 0 && n_cl > 0 {
                    (duration_ms / n_cl).max(1_000)
                } else {
                    15_000
                };
                for (ci, clause) in clauses.into_iter().enumerate() {
                    let ts = (ci as u64) * step_ms;
                    let te = (ts + step_ms).min(duration_ms.max(ts + step_ms));
                    let cite = format!("{}#t={}s", enclosure_url, ts / 1000);
                    batch.push(MorphicClaimInput {
                        seam: "podcast_rss".to_string(),
                        media_id: guid.clone(),
                        citation_uri: cite,
                        modality: MorphicModality::Audio,
                        speaker: channel_title.clone(),
                        channel_owner: channel_title.clone(),
                        t_start_ms: ts,
                        t_end_ms: te,
                        media_duration_ms: duration_ms,
                        quote: clause.to_string(),
                        statement: format!("{title}: {clause}"),
                        upstream_source_blake3: None,
                        verification_mask: Some("rss_enclosure".to_string()),
                        spectral_features: if enclosure_bytes > 0.0 {
                            vec![
                                enclosure_bytes / 1_000_000.0,
                                (ts as f32) / (duration_ms.max(1) as f32),
                            ]
                        } else {
                            Vec::new()
                        },
                        visual_features: Vec::new(),
                        sensor_readings: Vec::new(),
                        spatial_xyz: None,
                        pmest: None,
                    });
                }
            }
        }

        self.ingest_states_batch_report("podcast_rss", batch)
    }

    /// Ingest a WebVTT caption/transcript stream (including SiriusXM / OpenIE Research Radio
    /// `<v Speaker>` voice spans) directly as seekable spoken claims.
    pub fn ingest_webvtt_transcript(
        &mut self,
        media_id: &str,
        base_media_uri: &str,
        channel_owner: &str,
        media_duration_ms: u64,
        vtt_text: &str,
    ) -> SeamIngestReport {
        let mut batch = Vec::new();
        let vtt_blake3 = blake3::hash(vtt_text.as_bytes()).to_hex().to_string();

        let lines: Vec<&str> = vtt_text.lines().collect();
        let mut idx = 0usize;
        while idx < lines.len() {
            let line = lines[idx].trim();
            if let Some((ts_str, te_str)) = line.split_once("-->") {
                let ts_ms = parse_vtt_timestamp_ms(ts_str.trim());
                let te_clean = te_str.split_whitespace().next().unwrap_or(te_str.trim());
                let te_ms = parse_vtt_timestamp_ms(te_clean).max(ts_ms + 500);
                idx += 1;
                let mut cue_lines = Vec::new();
                while idx < lines.len() && !lines[idx].trim().is_empty() {
                    cue_lines.push(lines[idx].trim());
                    idx += 1;
                }
                let raw_cue = cue_lines.join(" ");
                let (speaker, clean_quote) = parse_vtt_voice_tag(&raw_cue, channel_owner);
                if !clean_quote.is_empty() {
                    let cite = format!(
                        "{}#t={:.2}s",
                        base_media_uri.trim_end_matches('/'),
                        (ts_ms as f64) / 1000.0
                    );
                    batch.push(MorphicClaimInput {
                        seam: "webvtt_captions".to_string(),
                        media_id: media_id.to_string(),
                        citation_uri: cite,
                        modality: MorphicModality::Spoken,
                        speaker,
                        channel_owner: channel_owner.to_string(),
                        t_start_ms: ts_ms,
                        t_end_ms: te_ms,
                        media_duration_ms,
                        quote: clean_quote.clone(),
                        statement: clean_quote,
                        upstream_source_blake3: Some(vtt_blake3.clone()),
                        verification_mask: Some("verified_webvtt_cue".to_string()),
                        spectral_features: Vec::new(),
                        visual_features: Vec::new(),
                        sensor_readings: Vec::new(),
                        spatial_xyz: None,
                        pmest: None,
                    });
                }
            } else {
                idx += 1;
            }
        }
        self.ingest_states_batch_report("webvtt_captions", batch)
    }

    /// Map a Bilibili wild subtitle / timed-danmaku JSON seam (`bvid`, `cid`, `body: [{from, to, content}]`)
    /// onto content-addressed morphic video states.
    pub fn ingest_bilibili_seam_json(&mut self, payload: &JsonValue) -> SeamIngestReport {
        let bvid = payload
            .get("bvid")
            .and_then(|v| v.as_str())
            .unwrap_or("BV1unknown");
        let cid_num = payload.get("cid").and_then(|v| v.as_u64()).unwrap_or(0);
        let owner = payload
            .get("owner")
            .and_then(|o| {
                o.as_str()
                    .or_else(|| o.get("name").and_then(|n| n.as_str()))
            })
            .or_else(|| payload.get("uploader").and_then(|v| v.as_str()))
            .unwrap_or("bilibili_creator");
        let duration_ms = payload
            .get("duration_ms")
            .and_then(|v| v.as_u64())
            .or_else(|| {
                payload
                    .get("duration")
                    .and_then(|v| v.as_f64())
                    .map(|s| (s.max(0.0) * 1_000.0).round() as u64)
            })
            .unwrap_or(0);
        let media_key = if cid_num > 0 {
            format!("{bvid}:{cid_num}")
        } else {
            bvid.to_string()
        };

        let empty = Vec::new();
        let body = payload
            .get("body")
            .and_then(|v| v.as_array())
            .or_else(|| {
                payload
                    .get("data")
                    .and_then(|d| d.get("subtitle"))
                    .and_then(|s| s.get("body"))
                    .and_then(|v| v.as_array())
            })
            .unwrap_or(&empty);

        let mut batch = Vec::with_capacity(body.len());
        for cue in body {
            let from_s = cue.get("from").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let to_s = cue
                .get("to")
                .and_then(|v| v.as_f64())
                .unwrap_or(from_s + 3.0);
            let content = cue
                .get("content")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            if content.is_empty() {
                continue;
            }
            let ts_ms = (from_s.max(0.0) * 1_000.0).round() as u64;
            let te_ms = (to_s.max(from_s) * 1_000.0).round() as u64;
            let cite = format!(
                "https://www.bilibili.com/video/{bvid}?t={:.2}",
                from_s.max(0.0)
            );
            let speaker = cue
                .get("speaker")
                .and_then(|v| v.as_str())
                .unwrap_or(owner)
                .to_string();

            batch.push(MorphicClaimInput {
                seam: "bilibili_wild".to_string(),
                media_id: media_key.clone(),
                citation_uri: cite,
                modality: MorphicModality::Video,
                speaker,
                channel_owner: owner.to_string(),
                t_start_ms: ts_ms,
                t_end_ms: te_ms,
                media_duration_ms: duration_ms,
                quote: content.to_string(),
                statement: content.to_string(),
                upstream_source_blake3: None,
                verification_mask: Some("bilibili_timed_stream".to_string()),
                spectral_features: Vec::new(),
                visual_features: Vec::new(),
                sensor_readings: Vec::new(),
                spatial_xyz: None,
                pmest: None,
            });
        }

        self.ingest_states_batch_report("bilibili_wild", batch)
    }

    /// Map an `OpenIE Research TV` (`https://research.openie.dev/tv/`, `155` plain-language films,
    /// `15s` / `45s` / `90s` / `3min` / `9:16` vertical cuts) & `WAI-1` Accessibility seam
    /// (`WCAG 2.2 AA`, `EU Accessibility Act 2025`, `EU AI Act Art. 50` synthetic-speech disclosure,
    /// `WebVTT`, `Audio Description [AD]`, `Braille HTML`, `Easy Read`) onto content-addressed
    /// multi-modal morphic states (`Video` + `Audio` AD + `Written` Braille/Easy-Read).
    pub fn ingest_openie_tv_seam_json(&mut self, payload: &JsonValue) -> SeamIngestReport {
        let mut batch = Vec::new();

        let single_vec;
        let films: &[JsonValue] = if let Some(arr) = payload.get("films").and_then(|v| v.as_array())
        {
            arr.as_slice()
        } else if let Some(arr) = payload.as_array() {
            arr.as_slice()
        } else {
            single_vec = vec![payload.clone()];
            single_vec.as_slice()
        };

        for film in films {
            let film_id = film
                .get("film_id")
                .or_else(|| film.get("media_id"))
                .or_else(|| film.get("id"))
                .and_then(|v| v.as_str())
                .unwrap_or("openie-tv-film");
            let study = film
                .get("study")
                .or_else(|| film.get("study_topic"))
                .or_else(|| film.get("topic"))
                .and_then(|v| v.as_str())
                .unwrap_or("OpenIE Research Study");
            let cut = film
                .get("cut")
                .or_else(|| film.get("format"))
                .and_then(|v| v.as_str())
                .unwrap_or("90s");
            let aspect = film.get("aspect_ratio").and_then(|v| v.as_str()).unwrap_or(
                if cut.contains("9:16") || cut.contains("vertical") || cut.contains("tiktok") {
                    "9:16"
                } else {
                    "16:9"
                },
            );
            let aspect_val: f32 = if aspect == "9:16" { 0.5625 } else { 1.7778 };
            let duration_ms =
                film.get("duration_ms")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(match cut {
                        "15s" => 15_000,
                        "45s" => 45_000,
                        "3min" => 180_000,
                        _ => 90_000,
                    });
            let base_uri = film
                .get("url")
                .or_else(|| film.get("citation_uri"))
                .and_then(|v| v.as_str())
                .map(String::from)
                .unwrap_or_else(|| format!("https://research.openie.dev/tv/{film_id}"));
            let owner = film
                .get("channel_owner")
                .and_then(|v| v.as_str())
                .unwrap_or("OpenIE Research TV");
            let voice = film
                .get("voice_ensemble")
                .or_else(|| film.get("speaker"))
                .and_then(|v| v.as_str())
                .unwrap_or("OpenIE Multi-Voice Ensemble");

            let acc = film.get("accessibility");
            let wcag = acc
                .and_then(|a| a.get("wcag").and_then(|v| v.as_str()))
                .unwrap_or("WCAG-2.2-AA");
            let eaa = acc
                .and_then(|a| a.get("eu_accessibility_act").and_then(|v| v.as_bool()))
                .unwrap_or(true);
            let art50 = acc
                .and_then(|a| {
                    a.get("eu_ai_act_art50_synthetic_speech")
                        .or_else(|| a.get("eu_ai_act_art50"))
                        .and_then(|v| v.as_bool())
                })
                .unwrap_or(true);

            let mut base_matter = vec![
                "medium:video".to_string(),
                format!("cut:{cut}"),
                format!("aspect:{aspect}"),
                format!("wcag:{}", wcag.to_ascii_lowercase()),
            ];
            if eaa {
                base_matter.push("eaa:2025".to_string());
            }
            if art50 {
                base_matter.push("eu_ai_act:art50_synthetic_speech".to_string());
            }

            let media_key = format!("{film_id}:{cut}");
            let empty_cues = Vec::new();
            let cues = film
                .get("cues")
                .and_then(|v| v.as_array())
                .unwrap_or(&empty_cues);

            if cues.is_empty() {
                let summary = film
                    .get("summary")
                    .or_else(|| film.get("quote"))
                    .or_else(|| film.get("title"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                if !summary.is_empty() {
                    let pmest = PmestFacets {
                        personality: vec![study.to_string(), voice.to_string()],
                        matter: base_matter.clone(),
                        energy: Vec::new(),
                        space: vec!["research.openie.dev/tv".to_string()],
                        time: vec!["t_ms:0".to_string()],
                    };
                    batch.push(MorphicClaimInput {
                        seam: "openie_tv".to_string(),
                        media_id: media_key.clone(),
                        citation_uri: format!("{base_uri}#t=0.00s"),
                        modality: MorphicModality::Video,
                        speaker: voice.to_string(),
                        channel_owner: owner.to_string(),
                        t_start_ms: 0,
                        t_end_ms: duration_ms,
                        media_duration_ms: duration_ms,
                        quote: summary.to_string(),
                        statement: summary.to_string(),
                        upstream_source_blake3: None,
                        verification_mask: Some("verified_openie_tv_wai1".to_string()),
                        spectral_features: Vec::new(),
                        visual_features: vec![aspect_val, (duration_ms as f32) / 1000.0],
                        sensor_readings: Vec::new(),
                        spatial_xyz: None,
                        pmest: Some(pmest),
                    });
                }
            } else {
                for cue in cues {
                    let ts_ms = cue.get("t_start_ms").and_then(|v| v.as_u64()).unwrap_or(0);
                    let te_ms = cue
                        .get("t_end_ms")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(ts_ms + 3_000)
                        .max(ts_ms + 500);
                    let quote = cue
                        .get("quote")
                        .or_else(|| cue.get("text"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim();
                    if quote.is_empty() {
                        continue;
                    }
                    let cue_speaker = cue.get("speaker").and_then(|v| v.as_str()).unwrap_or(voice);
                    let mut vis: Vec<f32> = cue
                        .get("visual_dct")
                        .and_then(|v| v.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|x| x.as_f64().map(|f| f as f32))
                                .collect()
                        })
                        .unwrap_or_default();
                    if vis.is_empty() {
                        vis.push(aspect_val);
                        vis.push((ts_ms as f32) / (duration_ms.max(1) as f32));
                    }
                    let mask = cue
                        .get("verification_mask")
                        .and_then(|v| v.as_str())
                        .unwrap_or("verified_openie_tv_wai1");
                    let pmest = PmestFacets {
                        personality: vec![study.to_string(), cue_speaker.to_string()],
                        matter: base_matter.clone(),
                        energy: Vec::new(),
                        space: vec!["research.openie.dev/tv".to_string()],
                        time: vec![format!("t_ms:{ts_ms}")],
                    };
                    batch.push(MorphicClaimInput {
                        seam: "openie_tv".to_string(),
                        media_id: media_key.clone(),
                        citation_uri: format!("{base_uri}#t={:.2}s", (ts_ms as f64) / 1000.0),
                        modality: MorphicModality::Video,
                        speaker: cue_speaker.to_string(),
                        channel_owner: owner.to_string(),
                        t_start_ms: ts_ms,
                        t_end_ms: te_ms,
                        media_duration_ms: duration_ms,
                        quote: quote.to_string(),
                        statement: quote.to_string(),
                        upstream_source_blake3: None,
                        verification_mask: Some(mask.to_string()),
                        spectral_features: Vec::new(),
                        visual_features: vis,
                        sensor_readings: Vec::new(),
                        spatial_xyz: None,
                        pmest: Some(pmest),
                    });
                }
            }

            if let Some(acc_obj) = acc {
                if let Some(ad_text) = acc_obj
                    .get("audio_description")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let mut m = base_matter.clone();
                    m.push("audio_description".to_string());
                    batch.push(MorphicClaimInput {
                        seam: "openie_tv".to_string(),
                        media_id: format!("{media_key}:ad"),
                        citation_uri: format!("{base_uri}?track=ad"),
                        modality: MorphicModality::Audio,
                        speaker: format!("{voice} (AD)"),
                        channel_owner: owner.to_string(),
                        t_start_ms: 0,
                        t_end_ms: duration_ms,
                        media_duration_ms: duration_ms,
                        quote: ad_text.to_string(),
                        statement: ad_text.to_string(),
                        upstream_source_blake3: None,
                        verification_mask: Some("verified_openie_tv_ad".to_string()),
                        spectral_features: vec![0.42, aspect_val],
                        visual_features: Vec::new(),
                        sensor_readings: Vec::new(),
                        spatial_xyz: None,
                        pmest: Some(PmestFacets {
                            personality: vec![study.to_string()],
                            matter: m,
                            energy: Vec::new(),
                            space: vec!["research.openie.dev/tv".to_string()],
                            time: vec!["t_ms:0".to_string()],
                        }),
                    });
                }
                if let Some(br_text) = acc_obj
                    .get("braille_html")
                    .or_else(|| acc_obj.get("easy_read"))
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let mut m = base_matter.clone();
                    m.push("braille_html".to_string());
                    m.push("easy_read".to_string());
                    batch.push(MorphicClaimInput {
                        seam: "openie_tv".to_string(),
                        media_id: format!("{media_key}:braille"),
                        citation_uri: format!("{base_uri}?track=braille"),
                        modality: MorphicModality::Written,
                        speaker: owner.to_string(),
                        channel_owner: owner.to_string(),
                        t_start_ms: 0,
                        t_end_ms: duration_ms,
                        media_duration_ms: duration_ms,
                        quote: br_text.to_string(),
                        statement: br_text.to_string(),
                        upstream_source_blake3: None,
                        verification_mask: Some("verified_openie_tv_braille".to_string()),
                        spectral_features: Vec::new(),
                        visual_features: Vec::new(),
                        sensor_readings: Vec::new(),
                        spatial_xyz: None,
                        pmest: Some(PmestFacets {
                            personality: vec![study.to_string()],
                            matter: m,
                            energy: Vec::new(),
                            space: vec!["research.openie.dev/tv".to_string()],
                            time: vec!["t_ms:0".to_string()],
                        }),
                    });
                }
            }
        }

        self.ingest_states_batch_report("openie_tv", batch)
    }

    fn make_ingest_report(
        &self,
        seam: &str,
        ingested_new: usize,
        deduplicated_existing: usize,
        sample_content_cids: Vec<String>,
    ) -> SeamIngestReport {
        let frustrated_basins = self
            .basins
            .values()
            .filter(|b| b.frustration_index > 0.0)
            .count();
        SeamIngestReport {
            seam: seam.to_string(),
            ingested_new,
            deduplicated_existing,
            total_states_in_store: self.states.len(),
            active_basins: self.basins.len(),
            frustrated_basins,
            sample_content_cids,
        }
    }
}

// ============================================================================
// Pure-Rust Holographic Encoders, Permutations, & Seam Helpers (`0` `unsafe`, `0` `unwrap`)
// ============================================================================

fn compute_content_cid(
    media_id: &str,
    modality: MorphicModality,
    t_start_ms: u64,
    t_end_ms: u64,
    verbatim: &str,
    spectral: &[f32],
    visual: &[f32],
    sensor: &[f32],
) -> String {
    let mut h = blake3::Hasher::new();
    h.update(b"jouledb.morphic.cid.v1\0");
    h.update(media_id.as_bytes());
    h.update(b"\0");
    h.update(modality.as_str().as_bytes());
    h.update(&t_start_ms.to_le_bytes());
    h.update(&t_end_ms.to_le_bytes());
    h.update(verbatim.as_bytes());
    for &x in spectral.iter().chain(visual.iter()).chain(sensor.iter()) {
        h.update(&x.to_bits().to_le_bytes());
    }
    format!("cid:blake3:{}", h.finalize().to_hex())
}

fn permute_words(hv: &SemanticHologram10K, word_shift: usize, bit_rot: u32) -> SemanticHologram10K {
    let n = hv.words.len();
    if n == 0 {
        return SemanticHologram10K {
            words: vec![0u64; HOLO_WORDS],
        };
    }
    let mut out = vec![0u64; n];
    for (i, &w) in hv.words.iter().enumerate() {
        out[(i + word_shift) % n] = w.rotate_left(bit_rot);
    }
    SemanticHologram10K { words: out }
}

fn is_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "the"
            | "and"
            | "for"
            | "that"
            | "this"
            | "with"
            | "from"
            | "are"
            | "was"
            | "were"
            | "have"
            | "has"
            | "had"
            | "not"
            | "but"
            | "you"
            | "our"
            | "their"
            | "they"
            | "into"
            | "about"
            | "what"
            | "when"
            | "where"
            | "which"
            | "while"
            | "there"
            | "than"
            | "then"
            | "them"
            | "these"
            | "those"
            | "does"
            | "did"
            | "can"
            | "will"
            | "just"
            | "very"
            | "more"
            | "most"
            | "some"
            | "such"
            | "only"
            | "also"
            | "been"
    )
}

fn compute_claim_input_cid(input: &MorphicClaimInput) -> String {
    let verbatim = if !input.quote.trim().is_empty() {
        input.quote.trim()
    } else {
        input.statement.trim()
    };
    compute_content_cid(
        &input.media_id,
        input.modality,
        input.t_start_ms,
        input.t_end_ms,
        verbatim,
        &input.spectral_features,
        &input.visual_features,
        &input.sensor_readings,
    )
}

fn build_morphic_state_object(content_cid: String, input: MorphicClaimInput) -> MorphicStateObject {
    let combined_text = if input.statement.is_empty() || input.statement == input.quote {
        input.quote.clone()
    } else if input.quote.is_empty() {
        input.statement.clone()
    } else {
        format!("{} {}", input.statement, input.quote)
    };

    // Single-pass salient token extraction shared across waveform, sketch, and FNV-1a hashes!
    let tokens = extract_salient_tokens(&combined_text);

    let locus_hv = encode_semantic_waveform_from_tokens(&tokens);
    let temporal_hv = encode_multiscale_temporal(
        input.t_start_ms,
        input.t_end_ms.max(input.t_start_ms),
        input.media_duration_ms,
    );
    let media_hv = encode_native_media_carrier(
        input.modality,
        &combined_text,
        &input.spectral_features,
        &input.visual_features,
        &input.sensor_readings,
    );
    let spatial_hv =
        encode_spatial_and_root(&input.media_id, &input.channel_owner, input.spatial_xyz);

    let p_temp = permute_words(&temporal_hv, 41, 7);
    let p_media = permute_words(&media_hv, 83, 19);
    let p_space = permute_words(&spatial_hv, 127, 31);
    let composite_hv = SemanticHologram10K::bundle_slices(&[
        locus_hv.words.as_slice(),
        p_temp.words.as_slice(),
        p_media.words.as_slice(),
        p_space.words.as_slice(),
    ]);

    let carrier_sketch = build_carrier_sketch_from_tokens(
        &tokens,
        &input.media_id,
        &input.speaker,
        &input.spectral_features,
        &input.sensor_readings,
    );

    let mask_str = input
        .verification_mask
        .clone()
        .unwrap_or_else(|| "unscreened_stream".to_string());
    let polarity = detect_assertion_polarity(&combined_text, &mask_str);

    let mut pmest = input.pmest.unwrap_or_default();
    if pmest.matter.is_empty() {
        pmest
            .matter
            .push(format!("medium:{}", input.modality.as_str()));
    }
    if pmest.time.is_empty() {
        pmest.time.push(format!("t_ms:{}", input.t_start_ms));
    }

    let statement = if input.statement.trim().is_empty() {
        input.quote.clone()
    } else {
        input.statement
    };
    let token_hashes = compute_sorted_token_hashes_from_tokens(&tokens);

    MorphicStateObject {
        content_cid,
        basin_id: 0,
        seam: input.seam,
        media_id: input.media_id,
        citation_uri: input.citation_uri,
        modality: input.modality,
        speaker: input.speaker,
        channel_owner: input.channel_owner,
        t_start_ms: input.t_start_ms,
        t_end_ms: input.t_end_ms.max(input.t_start_ms),
        media_duration_ms: input.media_duration_ms,
        quote: input.quote,
        statement,
        polarity,
        verification_mask: mask_str,
        upstream_source_blake3: input.upstream_source_blake3,
        spectral_features: input.spectral_features,
        visual_features: input.visual_features,
        sensor_readings: input.sensor_readings,
        spatial_xyz: input.spatial_xyz,
        pmest,
        locus_hv,
        temporal_hv,
        media_hv,
        spatial_hv,
        composite_hv,
        token_hashes,
        carrier_sketch,
        ingested_at_ms: now_epoch_ms(),
    }
}

fn extract_salient_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .filter(|s| s.len() >= 3)
    {
        let low = raw.to_ascii_lowercase();
        if !is_stopword(&low) && !out.contains(&low) {
            out.push(low);
            if out.len() >= 48 {
                break;
            }
        }
    }
    out
}

fn encode_semantic_waveform(text: &str) -> SemanticHologram10K {
    let tokens = extract_salient_tokens(text);
    encode_semantic_waveform_from_tokens(&tokens)
}

fn encode_semantic_waveform_from_tokens(tokens: &[String]) -> SemanticHologram10K {
    if tokens.is_empty() {
        return SemanticHologram10K::from_symbol("__empty_waveform__");
    }
    let mut rcs: SmallVec<[Rc<[u64; HOLO_WORDS]>; 96]> = SmallVec::with_capacity(tokens.len() * 2);
    let mut sym_buf = String::with_capacity(64);
    for tok in tokens {
        sym_buf.clear();
        sym_buf.push_str("tok:");
        sym_buf.push_str(tok);
        rcs.push(SemanticHologram10K::from_symbol_rc(&sym_buf));
        let bytes = tok.as_bytes();
        if bytes.len() >= 4 {
            for win in bytes.windows(4).take(2) {
                if let Ok(ng) = std::str::from_utf8(win) {
                    sym_buf.clear();
                    sym_buf.push_str("ng4:");
                    sym_buf.push_str(ng);
                    rcs.push(SemanticHologram10K::from_symbol_rc(&sym_buf));
                }
            }
        }
    }
    let slices: SmallVec<[&[u64]; 96]> = rcs.iter().map(|r| r.as_slice()).collect();
    SemanticHologram10K::bundle_slices(&slices)
}

fn encode_multiscale_temporal(
    t_start_ms: u64,
    t_end_ms: u64,
    duration_ms: u64,
) -> SemanticHologram10K {
    let mid_ms = t_start_ms.saturating_add(t_end_ms.saturating_sub(t_start_ms) / 2);
    let minute_bucket = mid_ms / 60_000;
    let five_sec_bucket = mid_ms / 5_000;
    let fine_quarter_sec = (mid_ms % 5_000) / 250;
    let rel_decile = if duration_ms > 0 {
        ((mid_ms.saturating_mul(10)) / duration_ms).min(10)
    } else {
        0
    };
    let r0 = SemanticHologram10K::from_symbol_rc(&format!("t_min:{minute_bucket}"));
    let r1 = SemanticHologram10K::from_symbol_rc(&format!("t_5s:{five_sec_bucket}"));
    let r2 = SemanticHologram10K::from_symbol_rc(&format!("t_5s_adj:{}", five_sec_bucket / 2));
    let r3 = SemanticHologram10K::from_symbol_rc(&format!("t_q250:{fine_quarter_sec}"));
    let r4 = SemanticHologram10K::from_symbol_rc(&format!("t_dec:{rel_decile}"));
    SemanticHologram10K::bundle_slices(&[
        r0.as_slice(),
        r1.as_slice(),
        r2.as_slice(),
        r3.as_slice(),
        r4.as_slice(),
    ])
}

fn hv_from_binary_hv(bhv: &crate::BinaryHV) -> SemanticHologram10K {
    let mut words = vec![0u64; HOLO_WORDS];
    for (dst, &src) in words.iter_mut().zip(bhv.as_words().iter()) {
        *dst = src;
    }
    SemanticHologram10K { words }
}

fn encode_native_media_carrier(
    modality: MorphicModality,
    text: &str,
    spectral: &[f32],
    visual: &[f32],
    sensor: &[f32],
) -> SemanticHologram10K {
    let dim = HOLO_WORDS * 64;
    let mod_rc = SemanticHologram10K::from_symbol_rc(&format!("mod:{}", modality.as_str()));
    let mut owned_parts: SmallVec<[SemanticHologram10K; 4]> = SmallVec::new();
    if !spectral.is_empty() {
        owned_parts.push(hv_from_binary_hv(&encode_audio_frame(spectral, dim)));
    }
    if !visual.is_empty() {
        owned_parts.push(permute_words(
            &hv_from_binary_hv(&encode_image_patch(visual, dim)),
            17,
            5,
        ));
    }
    if !sensor.is_empty() {
        owned_parts.push(permute_words(
            &hv_from_binary_hv(&encode_sensor(sensor, dim)),
            33,
            13,
        ));
    }
    if spectral.is_empty() && visual.is_empty() && sensor.is_empty() && !text.is_empty() {
        let char_len = text.len().max(1) as f32;
        let digit_frac = (text.bytes().filter(|b| b.is_ascii_digit()).count() as f32) / char_len;
        let word_cnt = text.split_whitespace().count() as f32;
        owned_parts.push(hv_from_binary_hv(&encode_audio_frame(
            &[word_cnt / 32.0, digit_frac * 10.0],
            dim,
        )));
    }
    let mut slices: SmallVec<[&[u64]; 5]> = SmallVec::with_capacity(1 + owned_parts.len());
    slices.push(mod_rc.as_slice());
    for p in &owned_parts {
        slices.push(p.words.as_slice());
    }
    SemanticHologram10K::bundle_slices(&slices)
}

fn encode_spatial_and_root(
    media_id: &str,
    channel_owner: &str,
    spatial_xyz: Option<[f32; 3]>,
) -> SemanticHologram10K {
    let root_rc = if !media_id.is_empty() {
        Some(SemanticHologram10K::from_symbol_rc(&format!(
            "root:{media_id}"
        )))
    } else {
        None
    };
    let owner_rc = if !channel_owner.is_empty() {
        Some(SemanticHologram10K::from_symbol_rc(&format!(
            "owner:{}",
            channel_owner.to_ascii_lowercase()
        )))
    } else {
        None
    };
    let xyz_hv = spatial_xyz.map(|xyz| {
        let dim = HOLO_WORDS * 64;
        hv_from_binary_hv(&encode_sensor(&xyz, dim))
    });

    let mut slices: SmallVec<[&[u64]; 3]> = SmallVec::new();
    if let Some(ref r) = root_rc {
        slices.push(r.as_slice());
    }
    if let Some(ref o) = owner_rc {
        slices.push(o.as_slice());
    }
    if let Some(ref x) = xyz_hv {
        slices.push(x.words.as_slice());
    }
    if slices.is_empty() {
        SemanticHologram10K::from_symbol("space:universal")
    } else {
        SemanticHologram10K::bundle_slices(&slices)
    }
}

fn build_carrier_sketch(
    text: &str,
    media_id: &str,
    speaker: &str,
    spectral: &[f32],
    sensor: &[f32],
) -> [u64; 8] {
    let toks = extract_salient_tokens(text);
    build_carrier_sketch_from_tokens(&toks, media_id, speaker, spectral, sensor)
}

fn build_carrier_sketch_from_tokens(
    tokens: &[String],
    media_id: &str,
    speaker: &str,
    spectral: &[f32],
    sensor: &[f32],
) -> [u64; 8] {
    let mut sketch = [0u64; 8];
    let mut insert_sym = |sym: &str| {
        let h = blake3::hash(sym.as_bytes());
        let b = h.as_bytes();
        let bit1 = (u16::from_le_bytes([b[0], b[1]]) as usize) % 512;
        let bit2 = (u16::from_le_bytes([b[2], b[3]]) as usize) % 512;
        sketch[bit1 / 64] |= 1u64 << (bit1 % 64);
        sketch[bit2 / 64] |= 1u64 << (bit2 % 64);
    };
    for tok in tokens {
        insert_sym(tok);
        let pfx_end = tok.floor_char_boundary(5);
        if pfx_end >= 4 && pfx_end < tok.len() {
            insert_sym(&tok[..pfx_end]);
        }
    }
    if !media_id.is_empty() {
        insert_sym(&media_id.to_ascii_lowercase());
    }
    if !speaker.is_empty() {
        insert_sym(&speaker.to_ascii_lowercase());
    }
    for (idx, &v) in spectral.iter().chain(sensor.iter()).take(8).enumerate() {
        let q = (v * 4.0).round() as i32;
        insert_sym(&format!("f{idx}:{q}"));
    }
    sketch
}

fn compute_attractor_basin_id(hv: &SemanticHologram10K) -> u16 {
    // 8-bit balanced LSH bit-sampling across 8 decorrelated XOR-folded word pairs (exact 50/50 bit entropy)
    let mut sig = 0u16;
    if hv.words.len() >= HOLO_WORDS {
        for band in 0..8usize {
            let w1 = hv.words[band * 19 + 3];
            let w2 = hv.words[band * 19 + 11].rotate_left(13);
            let parity = (w1 ^ w2).count_ones() & 1;
            if parity == 1 {
                sig |= 1u16 << band;
            }
        }
    }
    sig
}

fn compute_fine_subbasin_nibble(hv: &SemanticHologram10K) -> u16 {
    // 4-bit orthogonal LSH nibble (`0..15`) used when a coarse basin divides mitotically (`256 + (root << 4) + nib`)
    let mut nib = 0u16;
    if hv.words.len() >= HOLO_WORDS {
        for band in 0..4usize {
            let w1 = hv.words[band * 37 + 7];
            let w2 = hv.words[band * 37 + 23].rotate_left(29);
            if ((w1 ^ w2).count_ones() & 1) == 1 {
                nib |= 1u16 << band;
            }
        }
    }
    nib
}

#[inline]
fn coarse_root_of(basin_id: u16) -> u16 {
    if basin_id >= 256 {
        (basin_id - 256) >> 4
    } else {
        basin_id
    }
}

#[inline]
fn fnv1a_token_hash(tok_lower: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in tok_lower.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn compute_sorted_token_hashes(text: &str) -> Vec<u64> {
    let toks = extract_salient_tokens(text);
    compute_sorted_token_hashes_from_tokens(&toks)
}

fn compute_sorted_token_hashes_from_tokens(toks: &[String]) -> Vec<u64> {
    let mut hashes: Vec<u64> = toks.iter().map(|t| fnv1a_token_hash(t)).collect();
    hashes.sort_unstable();
    hashes.dedup();
    hashes
}

#[inline]
fn fast_token_hash_overlap(q_hashes: &[u64], doc_sorted_hashes: &[u64]) -> f64 {
    if q_hashes.is_empty() || doc_sorted_hashes.is_empty() {
        return 0.0;
    }
    let hits = q_hashes
        .iter()
        .filter(|qh| doc_sorted_hashes.binary_search(qh).is_ok())
        .count();
    (hits as f64) / (q_hashes.len() as f64)
}

fn detect_assertion_polarity(text: &str, mask: &str) -> AssertionPolarity {
    let low_mask = mask.to_ascii_lowercase();
    if low_mask.contains("contest") || low_mask.contains("retract") || low_mask.contains("dispute")
    {
        return AssertionPolarity::ContestedOrRetracted;
    }
    let padded = format!(" {} ", text.to_ascii_lowercase());
    let neg_markers = [
        " not ",
        " never ",
        " cannot ",
        " can't ",
        " doesn't ",
        " does not ",
        " myth ",
        " false ",
        " fails ",
        " failed ",
        " demolished ",
        " refutes ",
        " contradicts ",
        " retracted ",
        " impossible ",
        " zero ",
    ];
    if neg_markers.iter().any(|m| padded.contains(m)) {
        AssertionPolarity::NegativeOrFalsifying
    } else {
        AssertionPolarity::Affirmative
    }
}

fn select_attractor_kind(
    has_text: bool,
    has_time: bool,
    has_media: bool,
    has_space: bool,
) -> AttractorKind {
    match (has_text, has_time, has_media, has_space) {
        (true, true, true, _) => AttractorKind::MultiScaleTemporalContrast,
        (_, _, true, false) => AttractorKind::SpectralTemplateMatch,
        (_, _, _, true) => AttractorKind::SpatialTemplateMatch,
        (true, true, false, false) => AttractorKind::TemporalContextEncoding,
        _ => AttractorKind::CompetitiveComparison,
    }
}

fn compute_blake3_merkle_root(leaves: &[[u8; 32]]) -> String {
    if leaves.is_empty() {
        return blake3::hash(b"jouledb.empty_distinction_merkle")
            .to_hex()
            .to_string();
    }
    let mut layer: Vec<[u8; 32]> = leaves.to_vec();
    while layer.len() > 1 {
        let mut next = Vec::with_capacity(layer.len().div_ceil(2));
        let mut i = 0usize;
        while i < layer.len() {
            let left = layer[i];
            let right = if i + 1 < layer.len() {
                layer[i + 1]
            } else {
                left
            };
            let mut h = blake3::Hasher::new();
            h.update(&[0x01]);
            h.update(&left);
            h.update(&right);
            next.push(*h.finalize().as_bytes());
            i += 2;
        }
        layer = next;
    }
    blake3::Hash::from_bytes(layer[0]).to_hex().to_string()
}

fn parse_pmest_json(v: &JsonValue) -> PmestFacets {
    let str_vec = |k: &str| -> Vec<String> {
        v.get(k)
            .and_then(|arr| arr.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default()
    };
    PmestFacets {
        personality: str_vec("personality"),
        matter: str_vec("matter"),
        energy: str_vec("energy"),
        space: str_vec("space"),
        time: str_vec("time"),
    }
}

fn extract_xml_tag(xml: &str, tag: &str) -> Option<String> {
    let open_prefix = format!("<{tag}");
    let close_tag = format!("</{tag}>");
    let start_pos = xml.find(&open_prefix)?;
    let after_open = &xml[start_pos + open_prefix.len()..];
    let gt_pos = after_open.find('>')?;
    let content_start = &after_open[gt_pos + 1..];
    let end_pos = content_start.find(&close_tag)?;
    let raw = content_start[..end_pos].trim();
    let stripped = raw
        .strip_prefix("<![CDATA[")
        .and_then(|s| s.strip_suffix("]]>"))
        .unwrap_or(raw);
    Some(stripped.trim().to_string())
}

fn extract_xml_attr(xml: &str, tag: &str, attr: &str) -> Option<String> {
    let open_prefix = format!("<{tag}");
    let start_pos = xml.find(&open_prefix)?;
    let after_open = &xml[start_pos + open_prefix.len()..];
    let gt_pos = after_open.find('>')?;
    let tag_head = &after_open[..gt_pos];
    let pat = format!("{attr}=\"");
    let a_pos = tag_head.find(&pat)?;
    let rest = &tag_head[a_pos + pat.len()..];
    let q_end = rest.find('"')?;
    Some(xml_unescape(&rest[..q_end]))
}

fn xml_unescape(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
}

fn parse_hms_duration_ms(s: &str) -> u64 {
    let parts: Vec<&str> = s.trim().split(':').collect();
    match parts.as_slice() {
        [mm, ss] => {
            let m = mm.parse::<u64>().unwrap_or(0);
            let sec = ss.parse::<f64>().unwrap_or(0.0);
            m * 60_000 + (sec * 1_000.0).round() as u64
        }
        [hh, mm, ss] => {
            let h = hh.parse::<u64>().unwrap_or(0);
            let m = mm.parse::<u64>().unwrap_or(0);
            let sec = ss.parse::<f64>().unwrap_or(0.0);
            h * 3_600_000 + m * 60_000 + (sec * 1_000.0).round() as u64
        }
        [secs] => (secs.parse::<f64>().unwrap_or(0.0) * 1_000.0).round() as u64,
        _ => 0,
    }
}

fn parse_vtt_timestamp_ms(s: &str) -> u64 {
    parse_hms_duration_ms(&s.replace(',', "."))
}

fn parse_vtt_voice_tag(raw_cue: &str, default_speaker: &str) -> (String, String) {
    let trimmed = raw_cue.trim();
    if let Some(after_v) = trimmed.strip_prefix("<v ")
        && let Some(gt) = after_v.find('>')
    {
        let speaker = after_v[..gt].trim().to_string();
        let body = after_v[gt + 1..]
            .trim()
            .trim_end_matches("</v>")
            .trim()
            .to_string();
        return (speaker, body);
    }
    (default_speaker.to_string(), trimmed.to_string())
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn round6(v: f64) -> f64 {
    (v * 1_000_000.0).round() / 1_000_000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn deformable_basins_scale_past_300_record_wall_without_secondary_indexes() {
        let mut store = DeformableAttractorStore::new();
        for i in 0..1_200usize {
            store.ingest_state(MorphicClaimInput {
                seam: "synthetic_scale".into(),
                media_id: format!("lec_{:04}", i / 8),
                citation_uri: format!("https://example.org/lec_{:04}#t={}s", i / 8, (i % 8) * 30),
                modality: MorphicModality::Spoken,
                speaker: format!("Speaker_{}", i % 19),
                channel_owner: "University Commons".into(),
                t_start_ms: ((i % 8) * 30_000) as u64,
                t_end_ms: (((i % 8) + 1) * 30_000) as u64,
                media_duration_ms: 600_000,
                quote: format!(
                    "Lecture segment {i} investigates metabolic silicon routing topic_{} and harmonic memory_{}",
                    i % 60,
                    i % 17
                ),
                statement: String::new(),
                upstream_source_blake3: None,
                verification_mask: Some("verified_verbatim".into()),
                spectral_features: vec![(i % 13) as f32 * 0.25, 1.5],
                visual_features: Vec::new(),
                sensor_readings: Vec::new(),
                spatial_xyz: None,
                pmest: None,
            });
        }
        // Plant an unmistakable needle at state 1,201:
        let (needle_cid, _, _) = store.ingest_state(MorphicClaimInput {
            seam: "openie_radio".into(),
            media_id: "ep19-ltcb-cm7".into(),
            citation_uri: "https://research.openie.dev/media/radio/ep19.m4a#t=243s".into(),
            modality: MorphicModality::Spoken,
            speaker: "Tariq".into(),
            channel_owner: "OpenIE Research Radio".into(),
            t_start_ms: 243_746,
            t_end_ms: 300_025,
            media_duration_ms: 524_000,
            quote: "When we executed two workloads burning the exact same 330000004 Wasmtime fuel ticks real socket joules diverged by 10.36x due to DRAM row activations".into(),
            statement: String::new(),
            upstream_source_blake3: None,
            verification_mask: Some("verified_webvtt_cue".into()),
            spectral_features: Vec::new(),
            visual_features: Vec::new(),
            sensor_readings: Vec::new(),
            spatial_xyz: None,
            pmest: None,
        });

        assert_eq!(store.state_count(), 1_201);
        assert!(store.active_basin_count() >= 16);

        let out = store.distinguish(
            &MorphicDistinctionQuery {
                query_text: "Wasmtime fuel ticks DRAM row activations socket joules diverged"
                    .into(),
                limit: Some(5),
                ..Default::default()
            },
            Some((0.000_420, "rapl-package")),
        );
        assert!(!out.hits.is_empty());
        assert_eq!(out.hits[0].content_cid, needle_cid);
        assert_eq!(out.receipt.energy_evidence, "reported_j");
        assert!(out.receipt.distinction_bits > 20.0);
        assert!(out.receipt.joules_per_state_distinguished > 0.0);
        assert!(!out.hits[0].pmest.energy.is_empty());
    }

    #[test]
    fn surfaces_non_arbiter_contradiction_dipoles_without_resolving_them() {
        let mut store = DeformableAttractorStore::new();
        let (cid_a, _, _) = store.ingest_state(MorphicClaimInput {
            seam: "scholar_commons".into(),
            media_id: "talk_alpha".into(),
            citation_uri: "https://scholar.askdavidc.ai/m/talk_alpha#t=120s".into(),
            modality: MorphicModality::Spoken,
            speaker: "Speaker Alpha".into(),
            channel_owner: "Lab A".into(),
            t_start_ms: 120_000,
            t_end_ms: 128_000,
            media_duration_ms: 900_000,
            quote: "Deterministic instruction fuel counters accurately measure hardware energy consumption across WebAssembly workloads".into(),
            statement: String::new(),
            upstream_source_blake3: None,
            verification_mask: Some("verified_verbatim".into()),
            spectral_features: Vec::new(),
            visual_features: Vec::new(),
            sensor_readings: Vec::new(),
            spatial_xyz: None,
            pmest: None,
        });
        let (cid_b, _, _) = store.ingest_state(MorphicClaimInput {
            seam: "openie_radio".into(),
            media_id: "ep19".into(),
            citation_uri: "https://research.openie.dev/radio/#ep19&t=243s".into(),
            modality: MorphicModality::Spoken,
            speaker: "Tariq".into(),
            channel_owner: "OpenIE Research Radio".into(),
            t_start_ms: 243_000,
            t_end_ms: 300_000,
            media_duration_ms: 524_000,
            quote: "Deterministic instruction fuel counters cannot measure hardware energy consumption across WebAssembly workloads because DRAM activations diverge".into(),
            statement: String::new(),
            upstream_source_blake3: None,
            verification_mask: Some("contested".into()),
            spectral_features: Vec::new(),
            visual_features: Vec::new(),
            sensor_readings: Vec::new(),
            spatial_xyz: None,
            pmest: None,
        });

        let out = store.distinguish(
            &MorphicDistinctionQuery {
                query_text:
                    "deterministic instruction fuel counters measure hardware energy WebAssembly"
                        .into(),
                limit: Some(5),
                ..Default::default()
            },
            None,
        );
        assert!(out.receipt.non_arbiter);
        assert!(out.receipt.contradiction_dipoles_count >= 1);
        let d = &out.receipt.contradiction_dipoles[0];
        assert_eq!(d.resolution_stance, "non_arbiter_preserved");
        let pair_matches = (d.claim_a_cid == cid_a && d.claim_b_cid == cid_b)
            || (d.claim_a_cid == cid_b && d.claim_b_cid == cid_a);
        assert!(pair_matches);
    }

    #[test]
    fn parses_scholar_rss_webvtt_and_bilibili_seams() {
        let mut store = DeformableAttractorStore::new();
        let scholar_rep = store.ingest_scholar_ask_json(&json!({
            "enriched_hits": [{
                "hit": {
                    "media_id": "kd_6bwynBj8",
                    "citation": "https://www.youtube.com/watch?v=kd_6bwynBj8&t=551s",
                    "modality": "spoken",
                    "quote": "physicists call the number of different combinations entropy",
                    "statement": "Entropy counts microscopic configurations.",
                    "speaker": "MIT OpenCourseWare",
                    "t_start": 551.08
                },
                "pmest": { "personality": ["entropy"], "matter": ["medium:spoken"], "energy": [] },
                "seven_axes": { "mask": "verified_verbatim" }
            }]
        }));
        assert_eq!(scholar_rep.ingested_new, 1);

        let vtt = "WEBVTT\n\n1\n00:01:03.783 --> 00:02:18.017\n<v Devon>MoL-LTCB-CM7 shatters the 180-megabyte barrier on enwik9 down to 175.07 megabytes.\n";
        let vtt_rep = store.ingest_webvtt_transcript(
            "ep19",
            "https://research.openie.dev/media/radio/ep19.m4a",
            "OpenIE Research Radio",
            524_000,
            vtt,
        );
        assert_eq!(vtt_rep.ingested_new, 1);

        let bili_rep = store.ingest_bilibili_seam_json(&json!({
            "bvid": "BV1xx411c7mD",
            "cid": 998877,
            "duration": 420.0,
            "owner": { "name": "Shenzhen Hardware Lab" },
            "body": [
                { "from": 42.5, "to": 48.0, "content": "Inline INA226 shunt telemetry captures real millijoules per RISC-V frame" }
            ]
        }));
        assert_eq!(bili_rep.ingested_new, 1);
        assert_eq!(store.state_count(), 3);
    }

    #[test]
    fn mitotic_subbasins_jms1_durability_openie_tv_and_5th_sort_merge() {
        let mut store = DeformableAttractorStore::new();

        // 1. Ingest OpenIE Research TV accessible film (`9:16` vertical + AD + Braille HTML + EU AI Act Art. 50)
        let tv_rep = store.ingest_openie_tv_seam_json(&json!({
            "films": [{
                "film_id": "tv-019-metered-commit-gates",
                "study": "Metered Commit Gates & Landauer Bounds",
                "cut": "9:16",
                "duration_ms": 45_000,
                "voice_ensemble": "ElevenLabs Multi-Voice (Amara & Devon)",
                "accessibility": {
                    "wcag": "WCAG-2.2-AA",
                    "eu_accessibility_act": true,
                    "eu_ai_act_art50_synthetic_speech": true,
                    "audio_description": "Animated diagram showing a 5-sort BLAKE3 WorldCommit DAG gating side effects behind joule receipts.",
                    "braille_html": "<article data-wai='braille'>Metered commit gates bind code, SQL, ledger, outbox, and morphic claims.</article>"
                },
                "cues": [
                    {
                        "t_start_ms": 2_000,
                        "t_end_ms": 8_500,
                        "speaker": "Amara",
                        "quote": "Metered commit gates replace silent policy refusals with cryptographic joule receipts.",
                        "visual_dct": [0.5625, 0.88, 0.31, 0.12]
                    },
                    {
                        "t_start_ms": 9_000,
                        "t_end_ms": 15_000,
                        "speaker": "Critic Panel",
                        "quote": "Metered commit gates cannot prevent uncalibrated software estimates from drifting without hardware shunts.",
                        "visual_dct": [0.5625, 0.84, 0.29, 0.15]
                    }
                ]
            }]
        }));
        assert_eq!(tv_rep.ingested_new, 4); // 2 video cues + 1 AD audio + 1 Braille written

        // 2. Drive local mitosis in a hot topic locus (> MITOSIS_THRESHOLD = 48 states)
        for i in 0..64u64 {
            store.ingest_state(MorphicClaimInput {
                seam: "scholar_commons".to_string(),
                media_id: format!("mitosis-lecture-{i}"),
                citation_uri: format!("https://scholar.askdavidc.ai/c/{i}#t=10s"),
                modality: MorphicModality::Spoken,
                speaker: format!("Researcher {i}"),
                channel_owner: "OpenIE Commons".to_string(),
                t_start_ms: 10_000 + i * 100,
                t_end_ms: 14_000 + i * 100,
                media_duration_ms: 600_000,
                quote: format!(
                    "Hyperdimensional attractor mitosis keeps local subbasin resonance sharp variant {i}"
                ),
                statement: String::new(),
                upstream_source_blake3: None,
                verification_mask: Some("verified_verbatim".to_string()),
                spectral_features: Vec::new(),
                visual_features: Vec::new(),
                sensor_readings: Vec::new(),
                spatial_xyz: None,
                pmest: None,
            });
        }
        let st_before = store.status_snapshot();
        assert!(st_before.mitotic_splits_total >= 1);
        assert_eq!(st_before.accessible_tv_states, 4);
        assert_eq!(st_before.eu_ai_act_art50_states, 4);

        let dist = store.distinguish(
            &MorphicDistinctionQuery {
                query_text: "Metered commit gates cryptographic joule receipts hardware shunts"
                    .to_string(),
                limit: Some(6),
                ..Default::default()
            },
            Some((0.0021, "rapl-package")),
        );
        assert!(!dist.hits.is_empty());
        assert!(dist.receipt.non_arbiter);
        assert!(dist.receipt.contradiction_dipoles_count >= 1);

        // 3. Durable JMS1 save + BLAKE3 verification + reload + tamper rejection
        let tmp_dir =
            std::env::temp_dir().join(format!("jouledb-jms1-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let snap_path = tmp_dir.join("morphic_distinction.jms1");
        let bytes_written = store.save_jms1_file(&snap_path).expect("save JMS1");
        assert!(bytes_written > 48);

        let reloaded = DeformableAttractorStore::load_jms1_file(&snap_path).expect("load JMS1");
        let st_after = reloaded.status_snapshot();
        assert_eq!(st_after.total_states, st_before.total_states);
        assert_eq!(
            st_after.morphic_state_root_hex,
            st_before.morphic_state_root_hex
        );
        assert_eq!(reloaded.receipts().len(), 1);

        let mut tampered = std::fs::read(&snap_path).expect("read JMS1");
        let last_idx = tampered.len() - 1;
        tampered[last_idx] ^= 0xFF;
        let bad_path = tmp_dir.join("tampered.jms1");
        std::fs::write(&bad_path, &tampered).expect("write tampered");
        assert!(DeformableAttractorStore::load_jms1_file(&bad_path).is_err());
        let _ = std::fs::remove_dir_all(&tmp_dir);

        // 4. 5th-sort WorldCommit commutative set-union merge (`A ∪ B == B ∪ A`, `non_arbiter = true`)
        let mut branch_world = reloaded.clone();
        branch_world.ingest_state(MorphicClaimInput {
            seam: "scholar_commons".to_string(),
            media_id: "branch-counter-claim".to_string(),
            citation_uri: "https://scholar.askdavidc.ai/c/branch#t=5s".to_string(),
            modality: MorphicModality::Spoken,
            speaker: "Dr. Branch Counter".to_string(),
            channel_owner: "Independent Lab".to_string(),
            t_start_ms: 5_000,
            t_end_ms: 9_000,
            media_duration_ms: 120_000,
            quote: "Counterfactual branch hypothesis preserved without overwriting main."
                .to_string(),
            statement: String::new(),
            upstream_source_blake3: None,
            verification_mask: Some("contested".to_string()),
            spectral_features: Vec::new(),
            visual_features: Vec::new(),
            sensor_readings: Vec::new(),
            spatial_xyz: None,
            pmest: None,
        });
        let mut target_main = reloaded;
        let merge_rep = target_main.merge_from(&branch_world);
        assert!(merge_rep.non_arbiter);
        assert_eq!(merge_rep.merged_new_states, 1);
        assert_eq!(
            merge_rep.target_morphic_root_hex,
            branch_world.morphic_state_root_hex()
        );
    }

    #[test]
    fn test_parallel_ingest_states_batch_matches_sequential_root_and_mitosis() {
        let mut inputs = Vec::with_capacity(240);
        for i in 0..220usize {
            inputs.push(MorphicClaimInput {
                seam: "scholar_commons".to_string(),
                media_id: format!("ep-{}", i % 11),
                citation_uri: format!("https://scholar.askdavidc.ai/m/ep-{}#t={}s", i % 11, i * 4),
                modality: if i % 3 == 0 {
                    MorphicModality::Audio
                } else {
                    MorphicModality::Spoken
                },
                speaker: format!("Speaker {}", i % 5),
                channel_owner: "OpenIE Commons".to_string(),
                t_start_ms: (i as u64) * 4_000,
                t_end_ms: (i as u64) * 4_000 + 3_500,
                media_duration_ms: 960_000,
                quote: format!(
                    "Thermodynamic morphic claim {i} over deformable hyperdimensional attractor basins"
                ),
                statement: String::new(),
                upstream_source_blake3: None,
                verification_mask: Some("verified".to_string()),
                spectral_features: vec![(i as f32) * 0.01, 0.45],
                visual_features: Vec::new(),
                sensor_readings: Vec::new(),
                spatial_xyz: Some([i as f32, -1.5, 2.0]),
                pmest: None,
            });
        }
        // Include in-batch duplicates to test exact duplicate handling:
        for dup in 0..20usize {
            inputs.push(inputs[dup * 5].clone());
        }

        let mut seq_store = DeformableAttractorStore::new();
        for inp in inputs.clone() {
            let _ = seq_store.ingest_state(inp);
        }

        let mut par_store = DeformableAttractorStore::new();
        let batch_out = par_store.ingest_states_batch(inputs);
        assert_eq!(batch_out.len(), 240);
        assert_eq!(
            batch_out.iter().filter(|(_, is_new, _)| *is_new).count(),
            220
        );
        assert_eq!(
            par_store.morphic_state_root_hex(),
            seq_store.morphic_state_root_hex(),
            "parallel batch VSA ingest must produce 100% bit-identical morphic_state_root_hex"
        );
        assert_eq!(
            par_store.status_snapshot().active_basins,
            seq_store.status_snapshot().active_basins
        );
        assert_eq!(
            par_store.status_snapshot().mitotic_splits_total,
            seq_store.status_snapshot().mitotic_splits_total
        );
    }
}
