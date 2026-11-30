#![allow(clippy::collapsible_if)]

//! Scholar × JouleDB Morphic Claim & Seam Persistence Layer (`scholar_morphic`).
//!
//! Answers Open Questions #1–#4 of the Scholar × JouleDB integration:
//! 1. **5-Axis Role-Orthogonal VSA Claim Encoding (`FiveAxisHologram`, `MorphicClaimAtom`)**:
//!    Compresses `(Semantic ⊕ Time ⊕ Frequency ⊕ Spatial ⊕ Stance)` into a single `10,240`-bit
//!    (`160 × u64 = 1,280` bytes) [`SemanticHologram10K`] via deterministic role hypervectors
//!    $R_k$ and coprime circular bit permutations $\Pi_k$, achieving $O(D)$ (`1,280 B`) cross-axis
//!    algebraic unbinding without $O(T \times F \times S \times V)$ composite-index explosion.
//! 2. **Locally Deformable Attractor Basins (`MorphicClaimStore`, `DeformableAttractorBasin`)**:
//!    Routes claims into the 37 convergent [`AttractorKind`] basins of the Periodic Stack of
//!    Intelligence. Each basin maintains compact `1,280 B` sub-basin centroids that split locally
//!    in $O(1)$ ONLY when local superposition load reaches `max_atoms_per_subbasin` (e.g., `64`)
//!    or when an opposing stance arrives on a shared `stance_group` — deforming the local energy
//!    landscape without rebuilding any global index.
//! 3. **Honest Storage Accounting (`MorphicFootprint`) & Content-Addressed Identity (`MorphicAddress`)**:
//!    Canonical `MorphicAddress` (`"attractor:<AttractorKind>#<subbasin_idx>:blake3:<first16hex>"`).
//!    Separates `hologram_bytes` (`1,280 * subbasins` needed for existence & basin routing),
//!    `codebook_bytes` (compact canonical role/token symbol table), and `materialized_leaf_bytes`
//!    (content-addressed [`MorphicClaimLeaf`] map dereferenced ONLY for winning sub-basins).
//! 4. **Absolute Non-Arbiter `distinguish()` & Gravity-Well Seam Adapters**:
//!    Opposing claims never overwrite, cancel, or get adjudicated (`non_arbiter = true`);
//!    `distinguish()` surfaces all linked opposing claims in `contradictions_surfaced` and counts
//!    `truth.lock` retractions (`retracted_count`) without silent deletion. Includes zero-DDL
//!    seam adapters for Bilibili PBP + XML Danmaku (`ingest_bilibili_seam`) and Podcasting 2.0 /
//!    WAI-1 transcripts (`ingest_podcast_wai_seam`).

use crate::knowledge::AttractorKind;
use crate::unsilo::SemanticHologram10K;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Number of `u64` words in a `10,240`-bit hologram.
pub const HOLOGRAM_WORDS: usize = 160;
/// Total bit width of a `SemanticHologram10K`.
pub const HOLOGRAM_BITS: usize = HOLOGRAM_WORDS * 64;
/// Exact byte width of a `SemanticHologram10K` (`160 * 8 = 1,280` bytes).
pub const HOLOGRAM_BYTES: usize = HOLOGRAM_WORDS * 8;
/// Default maximum claims superposed in a single local attractor sub-basin before $O(1)$ local split.
pub const DEFAULT_MAX_ATOMS_PER_SUBBASIN: usize = 64;

/// Orthogonal VSA axes bound into every [`FiveAxisHologram`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AxisRole {
    /// Token + character n-gram bundle of claim text / summary.
    Semantic,
    /// Quantized timestamp window (`t_start_ms`, `t_end_ms`) circularly shifted by media identity.
    Time,
    /// Spectral Hz band, audio prosody, or PBP/structural saliency quartile.
    Frequency,
    /// Normalized 2D bounding box, 3D metric coordinate, or document page region.
    Spatial,
    /// Non-arbiter epistemic dispute role + speaker/source fingerprint.
    Stance,
}

impl AxisRole {
    /// All 5 orthogonal VSA roles in canonical order.
    pub const ALL: [AxisRole; 5] = [
        Self::Semantic,
        Self::Time,
        Self::Frequency,
        Self::Spatial,
        Self::Stance,
    ];

    /// Canonical role symbol used to seed $R_k$.
    #[must_use]
    pub const fn role_symbol(self) -> &'static str {
        match self {
            Self::Semantic => "__scholar_axis_role_semantic_v1__",
            Self::Time => "__scholar_axis_role_time_v1__",
            Self::Frequency => "__scholar_axis_role_frequency_v1__",
            Self::Spatial => "__scholar_axis_role_spatial_v1__",
            Self::Stance => "__scholar_axis_role_stance_v1__",
        }
    }

    /// Well-separated circular bit-shift $\Pi_k$ across the `10,240`-bit ring.
    #[must_use]
    pub const fn permutation_shift_bits(self) -> usize {
        match self {
            Self::Semantic => 0,
            Self::Time => 2053,
            Self::Frequency => 4111,
            Self::Spatial => 6163,
            Self::Stance => 8219,
        }
    }

    /// Deterministic role hypervector $R_k$.
    #[must_use]
    pub fn role_hv(self) -> SemanticHologram10K {
        SemanticHologram10K::from_symbol(self.role_symbol())
    }
}

/// Source modality tag for multi-modal and gravity-well seam claims.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModalityTag {
    Audio,
    Video,
    Image,
    Document,
    Sensor3D,
    DanmakuSeam,
    PodcastSeam,
}

/// Normalized spatial locator encoded onto [`AxisRole::Spatial`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SpatialLocator {
    #[default]
    None,
    /// Normalized 2D bounding box `[x0, y0, x1, y1]` in `[0.0, 1.0]`.
    Bbox2D { x0: f32, y0: f32, x1: f32, y1: f32 },
    /// Metric 3D coordinate in millimeters + optional neighborhood radius.
    Struct3D {
        x_mm: i32,
        y_mm: i32,
        z_mm: i32,
        radius_mm: u32,
    },
    /// Document page number and named structural region.
    PageRegion { page: u32, region: String },
}

/// Epistemic stance role on a proposition — strictly descriptive, NEVER truth-adjudicating.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum StancePolarity {
    /// Asserts or supports a proposition.
    Support,
    /// Challenges, disputes, or reports a counter-example to a proposition.
    Challenge,
    /// Neutral empirical measurement or timestamped observation.
    #[default]
    Observation,
    /// Synthesizes or compares multiple competing stances without collapsing them.
    Synthesis,
    /// Raises an open methodological question or anomaly.
    Question,
}

impl StancePolarity {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Support => "support",
            Self::Challenge => "challenge",
            Self::Observation => "observation",
            Self::Synthesis => "synthesis",
            Self::Question => "question",
        }
    }

    /// True when two claims on the same `stance_group` hold diverging epistemic roles that
    /// must never superpose into the same sub-basin or suppress one another.
    #[must_use]
    pub const fn conflicts_with(self, other: Self) -> bool {
        if matches!(
            (self, other),
            (Self::Support, Self::Challenge) | (Self::Challenge, Self::Support)
        ) {
            return true;
        }
        matches!(
            (self, other),
            (Self::Challenge, Self::Observation) | (Self::Observation, Self::Challenge)
        )
    }
}

/// Circular bit-permutation $\Pi_{\text{shift}}$ across `10,240` bits (`160 × u64`) in $O(160)$ word ops.
#[must_use]
pub fn permute_bits(hv: &SemanticHologram10K, shift_bits: usize) -> SemanticHologram10K {
    if hv.words.len() != HOLOGRAM_WORDS {
        return hv.clone();
    }
    let shift = shift_bits % HOLOGRAM_BITS;
    if shift == 0 {
        return hv.clone();
    }
    let word_shift = shift / 64;
    let bit_shift = shift % 64;
    let mut out = vec![0u64; HOLOGRAM_WORDS];
    for (i, &w) in hv.words.iter().enumerate() {
        let dst_lo = (i + word_shift) % HOLOGRAM_WORDS;
        if bit_shift == 0 {
            out[dst_lo] = w;
        } else {
            let dst_hi = (dst_lo + 1) % HOLOGRAM_WORDS;
            out[dst_lo] |= w << bit_shift;
            out[dst_hi] |= w >> (64 - bit_shift);
        }
    }
    SemanticHologram10K { words: out }
}

/// Inverse circular bit-permutation $\Pi_{\text{shift}}^{-1}$ across `10,240` bits.
#[must_use]
pub fn permute_bits_inv(hv: &SemanticHologram10K, shift_bits: usize) -> SemanticHologram10K {
    let shift = shift_bits % HOLOGRAM_BITS;
    let inv = (HOLOGRAM_BITS - shift) % HOLOGRAM_BITS;
    permute_bits(hv, inv)
}

/// Tokenize multilingual / scientific claim text into canonical lexical + CJK bigram symbols.
#[must_use]
pub fn extract_semantic_symbols(text: &str) -> Vec<String> {
    let mut symbols = Vec::new();
    let mut ascii_buf = String::new();
    let mut cjk_run: Vec<char> = Vec::new();

    let flush_ascii = |buf: &mut String, out: &mut Vec<String>| {
        if buf.len() >= 2 {
            out.push(format!("tok:{}", buf));
            if buf.len() >= 5 {
                out.push(format!("pfx4:{}", &buf[..4]));
            }
        }
        buf.clear();
    };

    let flush_cjk = |run: &mut Vec<char>, out: &mut Vec<String>| {
        if run.len() == 1 {
            out.push(format!("cjk1:{}", run[0]));
        } else if run.len() >= 2 {
            for win in run.windows(2) {
                let mut bg = String::with_capacity(12);
                bg.push_str("cjk2:");
                bg.push(win[0]);
                bg.push(win[1]);
                out.push(bg);
            }
        }
        run.clear();
    };

    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            flush_cjk(&mut cjk_run, &mut symbols);
            ascii_buf.push(ch.to_ascii_lowercase());
        } else if !ch.is_ascii() && ch.is_alphanumeric() {
            flush_ascii(&mut ascii_buf, &mut symbols);
            cjk_run.push(ch);
        } else {
            flush_ascii(&mut ascii_buf, &mut symbols);
            flush_cjk(&mut cjk_run, &mut symbols);
        }
    }
    flush_ascii(&mut ascii_buf, &mut symbols);
    flush_cjk(&mut cjk_run, &mut symbols);

    if symbols.is_empty() {
        symbols.push("tok:__empty__".to_string());
    }
    symbols
}

/// Deterministic `Semantic` axis filler (`SemanticHologram10K`) + extracted codebook symbols.
#[must_use]
pub fn encode_semantic_filler(text: &str) -> (SemanticHologram10K, Vec<String>) {
    let syms = extract_semantic_symbols(text);
    let hvs: Vec<SemanticHologram10K> = syms
        .iter()
        .map(|s| SemanticHologram10K::from_symbol(s))
        .collect();
    (SemanticHologram10K::bundle(&hvs), syms)
}

fn media_identity_shift(media_url: &str) -> usize {
    let trimmed = media_url.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        return 0;
    }
    let digest = blake3::hash(trimmed.as_bytes());
    let b = digest.as_bytes();
    let raw = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
    1 + (raw % (HOLOGRAM_BITS - 1))
}

/// Deterministic `Time` axis filler: quantized timestamp buckets circularly shifted by media identity.
#[must_use]
pub fn encode_time_filler(media_url: &str, t_start_ms: u64, t_end_ms: u64) -> SemanticHologram10K {
    let end_ms = t_end_ms.max(t_start_ms);
    let coarse_5s = t_start_ms / 5_000;
    let end_5s = end_ms / 5_000;
    let scene_15s = t_start_ms / 15_000;
    let chapter_60s = t_start_ms / 60_000;

    let bucket_hv = SemanticHologram10K::bundle(&[
        SemanticHologram10K::from_symbol(&format!("time:5s:{coarse_5s}")),
        SemanticHologram10K::from_symbol(&format!("time:span5s:{coarse_5s}..{end_5s}")),
        SemanticHologram10K::from_symbol(&format!("time:15s:{scene_15s}")),
        SemanticHologram10K::from_symbol(&format!("time:60s:{chapter_60s}")),
    ]);
    permute_bits(&bucket_hv, media_identity_shift(media_url))
}

/// Deterministic `Frequency` axis filler: spectral band (Hz) + saliency quartile/decile.
#[must_use]
pub fn encode_frequency_filler(
    frequency_band_hz: Option<(u32, u32)>,
    saliency_score: f64,
) -> SemanticHologram10K {
    let clamped = saliency_score.clamp(0.0, 1.0);
    let quartile = ((clamped * 4.0).floor() as u8).min(3);
    let decile = ((clamped * 10.0).floor() as u8).min(9);

    let band_sym = match frequency_band_hz {
        Some((lo, hi)) => {
            let lo_bin = lo / 100;
            let hi_bin = hi.max(lo) / 100;
            format!("freq:hz100:{lo_bin}..{hi_bin}")
        }
        None => "freq:hz100:broadband".to_string(),
    };

    SemanticHologram10K::bundle(&[
        SemanticHologram10K::from_symbol(&format!("freq:quartile:q{quartile}")),
        SemanticHologram10K::from_symbol(&format!("freq:decile:d{decile}")),
        SemanticHologram10K::from_symbol(&band_sym),
    ])
}

/// Deterministic `Spatial` axis filler: normalized 2D bbox, 3D voxel, or document page region.
#[must_use]
pub fn encode_spatial_filler(spatial: &SpatialLocator) -> SemanticHologram10K {
    match spatial {
        SpatialLocator::None => SemanticHologram10K::from_symbol("spatial:none:ambient"),
        SpatialLocator::Bbox2D { x0, y0, x1, y1 } => {
            let gx0 = ((x0.clamp(0.0, 1.0) * 10.0).floor() as u8).min(9);
            let gy0 = ((y0.clamp(0.0, 1.0) * 10.0).floor() as u8).min(9);
            let gx1 = ((x1.clamp(0.0, 1.0) * 10.0).floor() as u8).min(9);
            let gy1 = ((y1.clamp(0.0, 1.0) * 10.0).floor() as u8).min(9);
            let cx = (((x0 + x1) * 0.5).clamp(0.0, 1.0) >= 0.5) as u8;
            let cy = (((y0 + y1) * 0.5).clamp(0.0, 1.0) >= 0.5) as u8;
            SemanticHologram10K::bundle(&[
                SemanticHologram10K::from_symbol(&format!(
                    "spatial:bbox10:{gx0},{gy0}..{gx1},{gy1}"
                )),
                SemanticHologram10K::from_symbol(&format!("spatial:quad:{cx},{cy}")),
                SemanticHologram10K::from_symbol(&format!("spatial:row10:{gy0}")),
            ])
        }
        SpatialLocator::Struct3D {
            x_mm,
            y_mm,
            z_mm,
            radius_mm,
        } => {
            let vx = x_mm.div_euclid(100);
            let vy = y_mm.div_euclid(100);
            let vz = z_mm.div_euclid(100);
            let r_dm = radius_mm / 100;
            SemanticHologram10K::bundle(&[
                SemanticHologram10K::from_symbol(&format!("spatial:vox100:{vx},{vy},{vz}")),
                SemanticHologram10K::from_symbol(&format!("spatial:rad100:{r_dm}")),
            ])
        }
        SpatialLocator::PageRegion { page, region } => {
            let norm_reg = region.trim().to_ascii_lowercase();
            SemanticHologram10K::bundle(&[
                SemanticHologram10K::from_symbol(&format!("spatial:page:{page}")),
                SemanticHologram10K::from_symbol(&format!("spatial:region:{page}:{norm_reg}")),
            ])
        }
    }
}

/// Deterministic `Stance` axis filler: `(polarity_or_dispute_role, speaker_or_source_hash)`.
///
/// Contradicting claims on the same topic and timestamp share `(Semantic, Time)` resonance
/// while remaining algebraically orthogonal on `Stance` (`non_arbiter = true`).
#[must_use]
pub fn encode_stance_filler(
    polarity: StancePolarity,
    speaker_or_source: Option<&str>,
) -> SemanticHologram10K {
    let speaker_norm = speaker_or_source
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "anonymous".to_string());
    let speaker_digest = blake3::hash(speaker_norm.as_bytes());
    let speaker_hex16 = hex_prefix_8(speaker_digest.as_bytes());

    let pol_hv = SemanticHologram10K::from_symbol(&format!("stance:pol:{}", polarity.as_str()));
    let spk_hv = SemanticHologram10K::from_symbol(&format!("stance:spk:{speaker_hex16}"));
    let joint_hv = pol_hv.bind(&permute_bits(&spk_hv, 257));
    SemanticHologram10K::bundle(&[pol_hv, spk_hv, joint_hv])
}

/// `1,280`-byte (`10,240`-bit) 5-axis role-orthogonal VSA claim hologram:
/// `H = Semantic ⊕ Time ⊕ Frequency ⊕ Spatial ⊕ Stance`, where each axis $k$ is bound as
/// $C_k = R_k \otimes \Pi_k(F_k)$.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FiveAxisHologram {
    pub hologram: SemanticHologram10K,
}

impl FiveAxisHologram {
    /// Superpose five axis filler hypervectors into a single `1,280`-byte `FiveAxisHologram`.
    #[must_use]
    pub fn encode(
        semantic: &SemanticHologram10K,
        time: &SemanticHologram10K,
        frequency: &SemanticHologram10K,
        spatial: &SemanticHologram10K,
        stance: &SemanticHologram10K,
    ) -> Self {
        let fillers = [
            (AxisRole::Semantic, semantic),
            (AxisRole::Time, time),
            (AxisRole::Frequency, frequency),
            (AxisRole::Spatial, spatial),
            (AxisRole::Stance, stance),
        ];
        let mut bound = Vec::with_capacity(5);
        for (axis, filler) in fillers {
            let permuted = permute_bits(filler, axis.permutation_shift_bits());
            bound.push(axis.role_hv().bind(&permuted));
        }
        Self {
            hologram: SemanticHologram10K::bundle(&bound),
        }
    }

    /// Exact byte width (`1,280` bytes for `10,240` bits).
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.hologram.words.len() * core::mem::size_of::<u64>()
    }

    /// Algebraically unbind a single axis via $\Pi_k^{-1}(H \otimes R_k)$.
    #[must_use]
    pub fn unbind_axis(&self, axis: AxisRole) -> SemanticHologram10K {
        let unxor = self.hologram.bind(&axis.role_hv());
        permute_bits_inv(&unxor, axis.permutation_shift_bits())
    }

    /// Measure Hamming resonance in `[0.0, 1.0]` between the unbound `axis` and `probe` filler.
    ///
    /// For a 5-axis odd majority bundle of `10,240` bits, a true filler resonates around
    /// $\frac{11}{16} = 0.6875$ ($+38\sigma$ above the `0.5000` random/cross-axis floor).
    #[must_use]
    pub fn axis_resonance(&self, axis: AxisRole, probe: &SemanticHologram10K) -> f64 {
        self.unbind_axis(axis).resonance(probe)
    }

    /// Full-hologram Hamming similarity in `[0.0, 1.0]`.
    #[must_use]
    pub fn resonance(&self, other: &Self) -> f64 {
        self.hologram.resonance(&other.hologram)
    }
}

/// Input claim atom combining multi-modal provenance, stance metadata, and its 5-axis VSA hologram.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MorphicClaimAtom {
    pub claim_id: String,
    pub modality: ModalityTag,
    pub media_url: String,
    pub t_start_ms: u64,
    pub t_end_ms: u64,
    pub quote: String,
    pub speaker: Option<String>,
    pub frequency_band_hz: Option<(u32, u32)>,
    pub saliency_score: f64,
    pub spatial: SpatialLocator,
    pub stance_polarity: StancePolarity,
    pub stance_group: String,
    pub contradicts: Vec<String>,
    pub retracted: bool,
    pub preferred_attractor: Option<AttractorKind>,
    pub five_axis: FiveAxisHologram,
    pub content_blake3: [u8; 32],
}

impl MorphicClaimAtom {
    /// Construct a content-addressed `MorphicClaimAtom` and compute its `1,280 B` [`FiveAxisHologram`].
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        claim_id: impl Into<String>,
        modality: ModalityTag,
        media_url: impl Into<String>,
        t_start_ms: u64,
        t_end_ms: u64,
        quote: impl Into<String>,
        speaker: Option<String>,
        stance_polarity: StancePolarity,
    ) -> Self {
        let claim_id = claim_id.into();
        let media_url = media_url.into();
        let quote = quote.into();
        let end_ms = t_end_ms.max(t_start_ms);
        let default_group = derive_default_stance_group(&quote);

        let mut atom = Self {
            claim_id,
            modality,
            media_url,
            t_start_ms,
            t_end_ms: end_ms,
            quote,
            speaker,
            frequency_band_hz: None,
            saliency_score: 0.5,
            spatial: SpatialLocator::None,
            stance_polarity,
            stance_group: default_group,
            contradicts: Vec::new(),
            retracted: false,
            preferred_attractor: None,
            five_axis: FiveAxisHologram {
                hologram: SemanticHologram10K {
                    words: vec![0u64; HOLOGRAM_WORDS],
                },
            },
            content_blake3: [0u8; 32],
        };
        atom.rebuild_encoding();
        atom
    }

    #[must_use]
    pub fn with_frequency(mut self, band_hz: Option<(u32, u32)>, saliency_score: f64) -> Self {
        self.frequency_band_hz = band_hz;
        self.saliency_score = saliency_score.clamp(0.0, 1.0);
        self.rebuild_encoding();
        self
    }

    #[must_use]
    pub fn with_spatial(mut self, spatial: SpatialLocator) -> Self {
        self.spatial = spatial;
        self.rebuild_encoding();
        self
    }

    #[must_use]
    pub fn with_stance_group(mut self, group: impl Into<String>) -> Self {
        self.stance_group = group.into();
        self.rebuild_encoding();
        self
    }

    #[must_use]
    pub fn with_contradicts(mut self, contradicts: Vec<String>) -> Self {
        self.contradicts = contradicts;
        self.rebuild_encoding();
        self
    }

    #[must_use]
    pub fn with_retracted(mut self, retracted: bool) -> Self {
        self.retracted = retracted;
        self.rebuild_encoding();
        self
    }

    #[must_use]
    pub fn with_preferred_attractor(mut self, attractor: AttractorKind) -> Self {
        self.preferred_attractor = Some(attractor);
        self
    }

    /// Recompute the 5-axis VSA hologram and canonical BLAKE3 content hash.
    pub fn rebuild_encoding(&mut self) {
        let (sem, _) = encode_semantic_filler(&self.quote);
        let time = encode_time_filler(&self.media_url, self.t_start_ms, self.t_end_ms);
        let freq = encode_frequency_filler(self.frequency_band_hz, self.saliency_score);
        let spat = encode_spatial_filler(&self.spatial);
        let stance = encode_stance_filler(self.stance_polarity, self.speaker.as_deref());
        self.five_axis = FiveAxisHologram::encode(&sem, &time, &freq, &spat, &stance);
        self.content_blake3 = compute_claim_blake3(
            &self.claim_id,
            self.modality,
            &self.media_url,
            self.t_start_ms,
            self.t_end_ms,
            &self.quote,
            self.speaker.as_deref(),
            self.stance_polarity,
            &self.stance_group,
        );
    }

    #[must_use]
    pub fn unbind_axis(&self, axis: AxisRole) -> SemanticHologram10K {
        self.five_axis.unbind_axis(axis)
    }

    #[must_use]
    pub fn axis_resonance(&self, axis: AxisRole, probe: &SemanticHologram10K) -> f64 {
        self.five_axis.axis_resonance(axis, probe)
    }
}

/// Canonical content-addressed morphic identity (`Address = Basin + Content Hash`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MorphicAddress {
    pub attractor: String,
    pub subbasin_idx: u32,
    pub content_blake3: [u8; 32],
}

impl MorphicAddress {
    /// Formatted basin + content identifier:
    /// `"attractor:<AttractorKind>#<subbasin_idx>:blake3:<first16hex>"`.
    #[must_use]
    pub fn basin_id(&self) -> String {
        format!(
            "attractor:{}#{}:blake3:{}",
            self.attractor,
            self.subbasin_idx,
            hex_prefix_8(&self.content_blake3)
        )
    }

    /// Sub-basin coordinate without leaf hash (`"attractor:<AttractorKind>#<subbasin_idx>"`).
    #[must_use]
    pub fn subbasin_label(&self) -> String {
        format!("attractor:{}#{}", self.attractor, self.subbasin_idx)
    }
}

impl fmt::Display for MorphicAddress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.basin_id())
    }
}

/// Materialized content-addressed claim leaf dereferenced ONLY for winning attractor sub-basins.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MorphicClaimLeaf {
    pub claim_id: String,
    pub modality: ModalityTag,
    pub media_url: String,
    pub t_start_ms: u64,
    pub t_end_ms: u64,
    pub quote: String,
    pub speaker: Option<String>,
    pub frequency_band_hz: Option<(u32, u32)>,
    pub saliency_score: f64,
    pub spatial: SpatialLocator,
    pub stance_polarity: StancePolarity,
    pub stance_group: String,
    pub contradicts: Vec<String>,
    pub retracted: bool,
    pub address: MorphicAddress,
}

impl MorphicClaimLeaf {
    /// Reconstruct this leaf's exact `1,280`-byte [`FiveAxisHologram`] on demand when a winning
    /// sub-basin is dereferenced (avoiding redundant per-leaf `1,280 B` hologram storage in RAM).
    #[must_use]
    pub fn reconstruct_five_axis(&self) -> FiveAxisHologram {
        let (sem, _) = encode_semantic_filler(&self.quote);
        let time = encode_time_filler(&self.media_url, self.t_start_ms, self.t_end_ms);
        let freq = encode_frequency_filler(self.frequency_band_hz, self.saliency_score);
        let spat = encode_spatial_filler(&self.spatial);
        let stance = encode_stance_filler(self.stance_polarity, self.speaker.as_deref());
        FiveAxisHologram::encode(&sem, &time, &freq, &spat, &stance)
    }

    /// Deterministic payload byte accounting for honest storage reporting.
    #[must_use]
    pub fn materialized_bytes(&self) -> u64 {
        let fixed_scalars: usize = 32 // content_blake3
            + 8 // t_start_ms
            + 8 // t_end_ms
            + 8 // saliency_score
            + 8 // frequency_band_hz
            + 16 // spatial tag/scalars
            + 4 // subbasin_idx
            + 4; // modality + polarity + retracted flags
        let speaker_len = self.speaker.as_ref().map_or(0, String::len);
        let contradicts_len: usize = self.contradicts.iter().map(String::len).sum();
        let spatial_region_len = match &self.spatial {
            SpatialLocator::PageRegion { region, .. } => region.len(),
            _ => 0,
        };
        let dynamic = self.claim_id.len()
            + self.media_url.len()
            + self.quote.len()
            + speaker_len
            + self.stance_group.len()
            + self.address.attractor.len()
            + contradicts_len
            + spatial_region_len;
        (fixed_scalars + dynamic) as u64
    }
}

/// Honest three-tier storage footprint of [`MorphicClaimStore`].
///
/// Existence and basin routing require ONLY `hologram_bytes` (`1,280 * subbasins`), while
/// lossless quote decode dereferences only the winning sub-basins inside `materialized_leaf_bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MorphicFootprint {
    pub active_attractors: usize,
    pub subbasin_count: usize,
    pub leaf_count: usize,
    /// `1,280 * subbasin_count` bytes (`SemanticHologram10K` sub-basin centroids).
    pub hologram_bytes: u64,
    /// Compact canonical role + lexical/bigram symbol codebook bytes.
    pub codebook_bytes: u64,
    /// Content-addressed [`MorphicClaimLeaf`] map bytes for lossless quote & provenance decode.
    pub materialized_leaf_bytes: u64,
}

impl MorphicFootprint {
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.hologram_bytes + self.codebook_bytes + self.materialized_leaf_bytes
    }
}

/// Single local sub-basin inside a [`DeformableAttractorBasin`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttractorSubBasin {
    pub subbasin_idx: u32,
    /// `1,280`-byte majority-vote centroid over the claims in this sub-basin.
    pub centroid: SemanticHologram10K,
    /// Content hashes (`content_blake3`) of claims residing in this sub-basin.
    pub leaf_hashes: Vec<[u8; 32]>,
    /// Tracks `(stance_group -> StancePolarity)` so opposing stances NEVER co-habit or cancel.
    stance_by_group: BTreeMap<String, StancePolarity>,
    /// Incremental per-bit signed counts (`10,240` ints) enabling $O(D)$ local insertion without
    /// touching sibling sub-basins or rebuilding any global index.
    bit_accum: Vec<i32>,
}

impl AttractorSubBasin {
    fn new(subbasin_idx: u32) -> Self {
        Self {
            subbasin_idx,
            centroid: SemanticHologram10K {
                words: vec![0u64; HOLOGRAM_WORDS],
            },
            leaf_hashes: Vec::new(),
            stance_by_group: BTreeMap::new(),
            bit_accum: vec![0i32; HOLOGRAM_BITS],
        }
    }

    fn can_accept(
        &self,
        max_atoms: usize,
        stance_group: &str,
        polarity: StancePolarity,
        contradicted_hashes: &[[u8; 32]],
    ) -> bool {
        if self.leaf_hashes.len() >= max_atoms {
            return false;
        }
        if !stance_group.is_empty() {
            if let Some(&existing_pol) = self.stance_by_group.get(stance_group) {
                if existing_pol != polarity
                    && (existing_pol.conflicts_with(polarity)
                        || polarity == StancePolarity::Challenge
                        || existing_pol == StancePolarity::Challenge)
                {
                    return false;
                }
            }
        }
        for h in contradicted_hashes {
            if self.leaf_hashes.contains(h) {
                return false;
            }
        }
        true
    }

    fn insert_hologram(
        &mut self,
        content_hash: [u8; 32],
        hv: &SemanticHologram10K,
        stance_group: &str,
        polarity: StancePolarity,
    ) {
        self.leaf_hashes.push(content_hash);
        if !stance_group.is_empty() {
            self.stance_by_group
                .entry(stance_group.to_string())
                .or_insert(polarity);
        }
        let tie_hv = SemanticHologram10K::from_symbol("__scholar_subbasin_tie_v1__");
        for (w_idx, &w) in hv.words.iter().enumerate().take(HOLOGRAM_WORDS) {
            let base = w_idx * 64;
            let mut out_w = 0u64;
            for b in 0..64 {
                if ((w >> b) & 1) == 1 {
                    self.bit_accum[base + b] += 1;
                } else {
                    self.bit_accum[base + b] -= 1;
                }
                let c = self.bit_accum[base + b];
                let bit = if c > 0 {
                    1u64
                } else if c < 0 {
                    0u64
                } else {
                    (tie_hv.words[w_idx] >> b) & 1
                };
                out_w |= bit << b;
            }
            self.centroid.words[w_idx] = out_w;
        }
    }
}

/// Locally deformable basin anchored to one of the 37 [`AttractorKind`] primitives.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeformableAttractorBasin {
    pub kind: AttractorKind,
    pub max_atoms_per_subbasin: usize,
    pub subbasins: Vec<AttractorSubBasin>,
    /// Count of local $O(1)$ sub-basin splits triggered by capacity or stance separation.
    pub local_splits: u64,
}

impl DeformableAttractorBasin {
    #[must_use]
    pub fn new(kind: AttractorKind, max_atoms_per_subbasin: usize) -> Self {
        Self {
            kind,
            max_atoms_per_subbasin: max_atoms_per_subbasin.max(1),
            subbasins: Vec::new(),
            local_splits: 0,
        }
    }

    fn place_atom(&mut self, atom: &MorphicClaimAtom, contradicted_hashes: &[[u8; 32]]) -> u32 {
        let mut best_sub: Option<(usize, f64)> = None;
        for (idx, sub) in self.subbasins.iter().enumerate() {
            if sub.can_accept(
                self.max_atoms_per_subbasin,
                &atom.stance_group,
                atom.stance_polarity,
                contradicted_hashes,
            ) {
                let res = sub.centroid.resonance(&atom.five_axis.hologram);
                match best_sub {
                    None => best_sub = Some((idx, res)),
                    Some((_, best_res)) => {
                        if res > best_res {
                            best_sub = Some((idx, res));
                        }
                    }
                }
            }
        }

        let target_idx = match best_sub {
            Some((idx, _)) => idx,
            None => {
                if !self.subbasins.is_empty() {
                    self.local_splits += 1;
                }
                let new_idx = self.subbasins.len();
                self.subbasins.push(AttractorSubBasin::new(new_idx as u32));
                new_idx
            }
        };

        self.subbasins[target_idx].insert_hologram(
            atom.content_blake3,
            &atom.five_axis.hologram,
            &atom.stance_group,
            atom.stance_polarity,
        );
        target_idx as u32
    }
}

/// Multi-axis query probe against [`MorphicClaimStore`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MorphicQuery {
    pub text: String,
    pub media_url: Option<String>,
    pub time_window_ms: Option<(u64, u64)>,
    pub frequency_band_hz: Option<(u32, u32)>,
    pub saliency_hint: Option<f64>,
    pub spatial: Option<SpatialLocator>,
    pub stance_probe: Option<(StancePolarity, Option<String>)>,
    pub attractor_filter: Option<AttractorKind>,
    pub top_k: usize,
}

impl MorphicQuery {
    #[must_use]
    pub fn for_text(text: impl Into<String>, top_k: usize) -> Self {
        Self {
            text: text.into(),
            top_k: top_k.max(1),
            ..Self::default()
        }
    }

    #[must_use]
    pub fn with_time(
        mut self,
        media_url: impl Into<String>,
        t_start_ms: u64,
        t_end_ms: u64,
    ) -> Self {
        self.media_url = Some(media_url.into());
        self.time_window_ms = Some((t_start_ms, t_end_ms.max(t_start_ms)));
        self
    }

    #[must_use]
    pub fn with_stance(mut self, polarity: StancePolarity, speaker: Option<String>) -> Self {
        self.stance_probe = Some((polarity, speaker));
        self
    }

    #[must_use]
    pub fn with_attractor(mut self, kind: AttractorKind) -> Self {
        self.attractor_filter = Some(kind);
        self
    }

    /// Build the bound composite query hypervector + individual active axis probes.
    fn build_probe(&self) -> (SemanticHologram10K, BTreeMap<AxisRole, SemanticHologram10K>) {
        let mut active_probes = BTreeMap::new();
        let mut bound_components = Vec::with_capacity(5);

        if !self.text.trim().is_empty() {
            let (sem, _) = encode_semantic_filler(&self.text);
            let comp = AxisRole::Semantic.role_hv().bind(&permute_bits(
                &sem,
                AxisRole::Semantic.permutation_shift_bits(),
            ));
            active_probes.insert(AxisRole::Semantic, sem);
            bound_components.push(comp);
        }

        if let Some((t0, t1)) = self.time_window_ms {
            let media = self.media_url.as_deref().unwrap_or("");
            let tf = encode_time_filler(media, t0, t1);
            let comp = AxisRole::Time
                .role_hv()
                .bind(&permute_bits(&tf, AxisRole::Time.permutation_shift_bits()));
            active_probes.insert(AxisRole::Time, tf);
            bound_components.push(comp);
        }

        if self.frequency_band_hz.is_some() || self.saliency_hint.is_some() {
            let ff =
                encode_frequency_filler(self.frequency_band_hz, self.saliency_hint.unwrap_or(0.75));
            let comp = AxisRole::Frequency.role_hv().bind(&permute_bits(
                &ff,
                AxisRole::Frequency.permutation_shift_bits(),
            ));
            active_probes.insert(AxisRole::Frequency, ff);
            bound_components.push(comp);
        }

        if let Some(sp) = &self.spatial {
            let sf = encode_spatial_filler(sp);
            let comp = AxisRole::Spatial.role_hv().bind(&permute_bits(
                &sf,
                AxisRole::Spatial.permutation_shift_bits(),
            ));
            active_probes.insert(AxisRole::Spatial, sf);
            bound_components.push(comp);
        }

        if let Some((pol, ref spk)) = self.stance_probe {
            let stf = encode_stance_filler(pol, spk.as_deref());
            let comp = AxisRole::Stance.role_hv().bind(&permute_bits(
                &stf,
                AxisRole::Stance.permutation_shift_bits(),
            ));
            active_probes.insert(AxisRole::Stance, stf);
            bound_components.push(comp);
        }

        if bound_components.is_empty() {
            let (sem, _) = encode_semantic_filler("__empty_query__");
            let comp = AxisRole::Semantic.role_hv().bind(&sem);
            active_probes.insert(AxisRole::Semantic, sem);
            bound_components.push(comp);
        }

        (
            SemanticHologram10K::bundle(&bound_components),
            active_probes,
        )
    }
}

/// Ranked claim state returned by [`MorphicClaimStore::distinguish`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DistinguishedClaim {
    pub leaf: MorphicClaimLeaf,
    pub resonance: f64,
    pub axis_resonances: BTreeMap<AxisRole, f64>,
}

/// Non-arbiter distinction outcome ready to anchor into a `scholar-jouledb-ppd/1` receipt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DistinctionOutcome {
    pub query_text: String,
    pub winning_basin_id: String,
    pub candidates_probed: u64,
    pub states_distinguished: u64,
    pub distinguished_claims: Vec<DistinguishedClaim>,
    /// All opposing/contradicting claims attached to any matched `stance_group` or `contradicts`
    /// edge — NEVER suppressed or adjudicated.
    pub contradictions_surfaced: Vec<MorphicClaimLeaf>,
    /// Count of surfaced claims carrying `retracted = true` from `truth.lock` metadata.
    pub retracted_count: u64,
    /// Always `true`: JouleDB distinguishes states without adjudicating truth.
    pub non_arbiter: bool,
    pub footprint: MorphicFootprint,
    /// Modeled silicon/emulation probe estimate in picojoules (`est_pj`, NEVER `measured_pj`).
    pub estimated_probe_pj: u64,
}

impl DistinctionOutcome {
    /// Collect all surfaced `claim_id`s (both primary distinguished states and surfaced
    /// contradictions) for `blake3_merkle_root` commitment.
    #[must_use]
    pub fn committed_claim_ids(&self) -> Vec<String> {
        let mut set = BTreeSet::new();
        for c in &self.distinguished_claims {
            set.insert(c.leaf.claim_id.clone());
        }
        for c in &self.contradictions_surfaced {
            set.insert(c.claim_id.clone());
        }
        set.into_iter().collect()
    }
}

/// Scholar × JouleDB Morphic Claim & Seam Store.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorphicClaimStore {
    max_atoms_per_subbasin: usize,
    basins: BTreeMap<AttractorKind, DeformableAttractorBasin>,
    leaves: BTreeMap<[u8; 32], MorphicClaimLeaf>,
    claim_id_to_hash: BTreeMap<String, [u8; 32]>,
    stance_groups: BTreeMap<String, BTreeSet<[u8; 32]>>,
    contradiction_edges: BTreeMap<String, BTreeSet<String>>,
    token_codebook: BTreeSet<String>,
}

impl Default for MorphicClaimStore {
    fn default() -> Self {
        Self::new()
    }
}

impl MorphicClaimStore {
    /// Create a new morphic claim store with default sub-basin capacity (`64`).
    #[must_use]
    pub fn new() -> Self {
        Self::with_subbasin_capacity(DEFAULT_MAX_ATOMS_PER_SUBBASIN)
    }

    /// Create a morphic claim store with a custom `max_atoms_per_subbasin` split threshold.
    #[must_use]
    pub fn with_subbasin_capacity(max_atoms_per_subbasin: usize) -> Self {
        let mut token_codebook = BTreeSet::new();
        for role in AxisRole::ALL {
            token_codebook.insert(role.role_symbol().to_string());
        }
        Self {
            max_atoms_per_subbasin: max_atoms_per_subbasin.max(1),
            basins: BTreeMap::new(),
            leaves: BTreeMap::new(),
            claim_id_to_hash: BTreeMap::new(),
            stance_groups: BTreeMap::new(),
            contradiction_edges: BTreeMap::new(),
            token_codebook,
        }
    }

    /// Deterministically route a [`MorphicClaimAtom`] to one of the 37 [`AttractorKind`] basins.
    #[must_use]
    pub fn route_attractor(atom: &MorphicClaimAtom) -> AttractorKind {
        if let Some(pref) = atom.preferred_attractor {
            return pref;
        }
        if !atom.contradicts.is_empty()
            || matches!(
                atom.stance_polarity,
                StancePolarity::Challenge | StancePolarity::Synthesis
            )
        {
            return AttractorKind::CompetitiveComparison;
        }
        match atom.modality {
            ModalityTag::DanmakuSeam | ModalityTag::Audio | ModalityTag::Video => {
                if atom.saliency_score >= 0.80 && atom.frequency_band_hz.is_none() {
                    AttractorKind::MultiScaleTemporalContrast
                } else {
                    AttractorKind::SpectralTemplateMatch
                }
            }
            ModalityTag::Image | ModalityTag::Sensor3D => AttractorKind::SpatialTemplateMatch,
            ModalityTag::PodcastSeam => {
                if has_causal_markers(&atom.quote) {
                    AttractorKind::ShallowCausalInference
                } else {
                    AttractorKind::TemporalContextEncoding
                }
            }
            ModalityTag::Document => {
                if !matches!(atom.spatial, SpatialLocator::None) {
                    AttractorKind::SpatialTemplateMatch
                } else if has_causal_markers(&atom.quote) {
                    AttractorKind::ShallowCausalInference
                } else {
                    AttractorKind::DeepRelationalTemplate
                }
            }
        }
    }

    /// Ingest a [`MorphicClaimAtom`] into its locally deformable attractor sub-basin in $O(1)$.
    ///
    /// Idempotent on identical `content_blake3`; opposing claims NEVER overwrite or cancel.
    pub fn ingest_atom(&mut self, atom: MorphicClaimAtom) -> MorphicAddress {
        if let Some(existing) = self.leaves.get(&atom.content_blake3) {
            return existing.address.clone();
        }

        for sym in extract_semantic_symbols(&atom.quote) {
            self.token_codebook.insert(sym);
        }

        let mut contradicted_hashes = Vec::new();
        for cid in &atom.contradicts {
            self.contradiction_edges
                .entry(atom.claim_id.clone())
                .or_default()
                .insert(cid.clone());
            self.contradiction_edges
                .entry(cid.clone())
                .or_default()
                .insert(atom.claim_id.clone());
            if let Some(&h) = self.claim_id_to_hash.get(cid) {
                contradicted_hashes.push(h);
            }
        }

        let kind = Self::route_attractor(&atom);
        let max_cap = self.max_atoms_per_subbasin;
        let basin = self
            .basins
            .entry(kind)
            .or_insert_with(|| DeformableAttractorBasin::new(kind, max_cap));
        let subbasin_idx = basin.place_atom(&atom, &contradicted_hashes);

        let address = MorphicAddress {
            attractor: format!("{kind:?}"),
            subbasin_idx,
            content_blake3: atom.content_blake3,
        };

        if !atom.stance_group.is_empty() {
            self.stance_groups
                .entry(atom.stance_group.clone())
                .or_default()
                .insert(atom.content_blake3);
        }
        self.claim_id_to_hash
            .insert(atom.claim_id.clone(), atom.content_blake3);

        let leaf = MorphicClaimLeaf {
            claim_id: atom.claim_id,
            modality: atom.modality,
            media_url: atom.media_url,
            t_start_ms: atom.t_start_ms,
            t_end_ms: atom.t_end_ms,
            quote: atom.quote,
            speaker: atom.speaker,
            frequency_band_hz: atom.frequency_band_hz,
            saliency_score: atom.saliency_score,
            spatial: atom.spatial,
            stance_polarity: atom.stance_polarity,
            stance_group: atom.stance_group,
            contradicts: atom.contradicts,
            retracted: atom.retracted,
            address: address.clone(),
        };
        self.leaves.insert(atom.content_blake3, leaf);
        address
    }

    /// Flag a claim as retracted (`truth.lock` update) WITHOUT deleting it from the basin.
    pub fn mark_retracted(&mut self, claim_id: &str) -> bool {
        if let Some(&hash) = self.claim_id_to_hash.get(claim_id) {
            if let Some(leaf) = self.leaves.get_mut(&hash) {
                leaf.retracted = true;
                return true;
            }
        }
        false
    }

    /// Inspect a specific attractor basin.
    #[must_use]
    pub fn basin(&self, kind: AttractorKind) -> Option<&DeformableAttractorBasin> {
        self.basins.get(&kind)
    }

    /// Look up a materialized claim leaf by `claim_id`.
    #[must_use]
    pub fn leaf_by_claim_id(&self, claim_id: &str) -> Option<&MorphicClaimLeaf> {
        let hash = self.claim_id_to_hash.get(claim_id)?;
        self.leaves.get(hash)
    }

    /// Compute honest three-tier storage accounting (`hologram_bytes`, `codebook_bytes`, `materialized_leaf_bytes`).
    #[must_use]
    pub fn footprint(&self) -> MorphicFootprint {
        let subbasin_count: usize = self.basins.values().map(|b| b.subbasins.len()).sum();
        let hologram_bytes = (subbasin_count * HOLOGRAM_BYTES) as u64;
        let codebook_bytes: u64 = self
            .token_codebook
            .iter()
            .map(|sym| (sym.len() + 8) as u64)
            .sum();
        let materialized_leaf_bytes: u64 = self
            .leaves
            .values()
            .map(MorphicClaimLeaf::materialized_bytes)
            .sum();
        MorphicFootprint {
            active_attractors: self.basins.len(),
            subbasin_count,
            leaf_count: self.leaves.len(),
            hologram_bytes,
            codebook_bytes,
            materialized_leaf_bytes,
        }
    }

    /// Probe attractor sub-basins via `XNOR + POPCNT` Hamming resonance, dereference only the
    /// winning sub-basins' leaves, and surface ALL opposing/contradicting stances (`non_arbiter = true`).
    #[must_use]
    pub fn distinguish(&self, query: &MorphicQuery) -> DistinctionOutcome {
        let top_k = query.top_k.max(1);
        let footprint = self.footprint();
        if self.leaves.is_empty() {
            return DistinctionOutcome {
                query_text: query.text.clone(),
                winning_basin_id: "attractor:empty#0:blake3:0000000000000000".to_string(),
                candidates_probed: 0,
                states_distinguished: 0,
                distinguished_claims: Vec::new(),
                contradictions_surfaced: Vec::new(),
                retracted_count: 0,
                non_arbiter: true,
                footprint,
                estimated_probe_pj: 0,
            };
        }

        let (query_hv, active_probes) = query.build_probe();

        // Phase 1: Probe ONLY compact 1,280-byte sub-basin centroids (`XNOR + POPCNT`).
        let mut scored_subbasins: Vec<(AttractorKind, u32, f64)> = Vec::new();
        let mut estimated_probe_pj: u64 = 0;

        for (&kind, basin) in &self.basins {
            if let Some(filter_kind) = query.attractor_filter {
                if kind != filter_kind {
                    continue;
                }
            }
            for sub in &basin.subbasins {
                let res = sub.centroid.resonance(&query_hv);
                scored_subbasins.push((kind, sub.subbasin_idx, res));
                estimated_probe_pj =
                    estimated_probe_pj.saturating_add(kind.native_floor_picojoules());
            }
        }
        scored_subbasins.sort_by(|a, b| b.2.total_cmp(&a.2));

        let subbasins_to_deref = (top_k.saturating_mul(2)).max(4).min(scored_subbasins.len());
        let mut candidates_probed = scored_subbasins.len() as u64;

        // Phase 2: Dereference leaves ONLY inside the winning sub-basins.
        let mut candidate_claims: Vec<DistinguishedClaim> = Vec::new();
        for &(kind, sub_idx, _) in scored_subbasins.iter().take(subbasins_to_deref) {
            if let Some(basin) = self.basins.get(&kind) {
                if let Some(sub) = basin.subbasins.get(sub_idx as usize) {
                    for hash in &sub.leaf_hashes {
                        if let Some(leaf) = self.leaves.get(hash) {
                            candidates_probed += 1;
                            let five_axis = leaf.reconstruct_five_axis();
                            let mut axis_resonances = BTreeMap::new();
                            let mut axis_sum = 0.0;
                            for (&axis, probe_hv) in &active_probes {
                                let r = five_axis.axis_resonance(axis, probe_hv);
                                axis_resonances.insert(axis, r);
                                axis_sum += r;
                            }
                            let mean_axis_res = if active_probes.is_empty() {
                                five_axis.hologram.resonance(&query_hv)
                            } else {
                                axis_sum / (active_probes.len() as f64)
                            };
                            estimated_probe_pj = estimated_probe_pj.saturating_add(160);
                            candidate_claims.push(DistinguishedClaim {
                                leaf: leaf.clone(),
                                resonance: mean_axis_res,
                                axis_resonances,
                            });
                        }
                    }
                }
            }
        }

        candidate_claims.sort_by(|a, b| {
            b.resonance
                .total_cmp(&a.resonance)
                .then_with(|| a.leaf.claim_id.cmp(&b.leaf.claim_id))
        });
        candidate_claims.truncate(top_k);

        let winning_basin_id = candidate_claims
            .first()
            .map(|c| c.leaf.address.basin_id())
            .unwrap_or_else(|| "attractor:none#0:blake3:0000000000000000".to_string());

        // Phase 3: Non-Arbiter Contradiction Surfacing.
        // Every opposing claim linked via `contradiction_edges` OR holding a distinct/conflicting
        // stance in the same `stance_group` is surfaced unconditionally in `contradictions_surfaced`.
        let mut surfaced_contradiction_hashes = BTreeSet::new();
        for matched in &candidate_claims {
            if let Some(linked_ids) = self.contradiction_edges.get(&matched.leaf.claim_id) {
                for cid in linked_ids {
                    if let Some(&h) = self.claim_id_to_hash.get(cid) {
                        surfaced_contradiction_hashes.insert(h);
                    }
                }
            }
            if !matched.leaf.stance_group.is_empty() {
                if let Some(group_hashes) = self.stance_groups.get(&matched.leaf.stance_group) {
                    for &h in group_hashes {
                        if let Some(other_leaf) = self.leaves.get(&h) {
                            if other_leaf.claim_id != matched.leaf.claim_id
                                && (other_leaf
                                    .stance_polarity
                                    .conflicts_with(matched.leaf.stance_polarity)
                                    || other_leaf.stance_polarity == StancePolarity::Challenge
                                    || matched.leaf.stance_polarity == StancePolarity::Challenge)
                            {
                                surfaced_contradiction_hashes.insert(h);
                            }
                        }
                    }
                }
            }
        }

        let mut contradictions_surfaced = Vec::new();
        for h in surfaced_contradiction_hashes {
            if let Some(leaf) = self.leaves.get(&h) {
                contradictions_surfaced.push(leaf.clone());
            }
        }
        contradictions_surfaced.sort_by(|a, b| a.claim_id.cmp(&b.claim_id));

        // Count unique retracted claims across distinguished states and surfaced contradictions.
        let mut retracted_ids = BTreeSet::new();
        for d in &candidate_claims {
            if d.leaf.retracted {
                retracted_ids.insert(d.leaf.claim_id.clone());
            }
        }
        for c in &contradictions_surfaced {
            if c.retracted {
                retracted_ids.insert(c.claim_id.clone());
            }
        }

        let states_distinguished = candidate_claims.len() as u64;
        DistinctionOutcome {
            query_text: query.text.clone(),
            winning_basin_id,
            candidates_probed,
            states_distinguished,
            distinguished_claims: candidate_claims,
            contradictions_surfaced,
            retracted_count: retracted_ids.len() as u64,
            non_arbiter: true,
            footprint,
            estimated_probe_pj,
        }
    }

    /// Gravity-Well Seam Adapter #1: Ingest Bilibili high-energy PBP curve + XML `<d p="...">`
    /// danmaku packet directly into content-addressed `MorphicClaimAtom`s (`ModalityTag::DanmakuSeam`).
    pub fn ingest_bilibili_seam(&mut self, packet: &BilibiliSeamPacket) -> Vec<MorphicAddress> {
        let events = parse_bilibili_danmaku_xml(&packet.danmaku_xml);
        let (min_pbp, max_pbp) = min_max_slice(&packet.pbp_events);
        let step = if packet.step_sec > 0.0 {
            packet.step_sec
        } else {
            5.0
        };

        let mut addresses = Vec::with_capacity(events.len());
        for ev in events {
            let saliency = if packet.pbp_events.is_empty() {
                0.5
            } else {
                let idx =
                    ((ev.t_sec.max(0.0) / step).floor() as usize).min(packet.pbp_events.len() - 1);
                let val = packet.pbp_events[idx];
                if (max_pbp - min_pbp).abs() < 1e-12 {
                    if max_pbp > 0.0 {
                        1.0
                    } else {
                        0.5
                    }
                } else {
                    ((val - min_pbp) / (max_pbp - min_pbp)).clamp(0.0, 1.0)
                }
            };

            let t_start_ms = (ev.t_sec.max(0.0) * 1000.0).round() as u64;
            let t_end_ms = t_start_ms.saturating_add(3_000);
            let spatial = danmaku_mode_to_spatial(ev.mode, ev.t_sec);
            let polarity = infer_non_arbiter_polarity(&ev.text);
            let stance_group = packet
                .shared_topic_group
                .clone()
                .unwrap_or_else(|| format!("bili:{}:bin{}", packet.media_url, t_start_ms / 15_000));

            let claim_id = format!("bilibili:dmid:{}", ev.dmid);
            let speaker = Some(format!("bili_uid_crc:{}", ev.uid_crc));
            let atom = MorphicClaimAtom::new(
                claim_id,
                ModalityTag::DanmakuSeam,
                packet.media_url.clone(),
                t_start_ms,
                t_end_ms,
                ev.text,
                speaker,
                polarity,
            )
            .with_frequency(None, saliency)
            .with_spatial(spatial)
            .with_stance_group(stance_group);

            addresses.push(self.ingest_atom(atom));
        }
        addresses
    }

    /// Gravity-Well Seam Adapter #2: Ingest Podcasting 2.0 / OpenIE Research Radio (`WAI-1`)
    /// timestamped speech cues into content-addressed `MorphicClaimAtom`s (`ModalityTag::PodcastSeam`),
    /// computing structural claim-density saliency from speech structure rather than engagement metrics.
    pub fn ingest_podcast_wai_seam(
        &mut self,
        packet: &PodcastWaiSeamPacket,
    ) -> Vec<MorphicAddress> {
        let mut all_segments = packet.segments.clone();
        if let Some(ref vtt) = packet.webvtt_transcript {
            all_segments.extend(parse_webvtt_segments(vtt));
        }
        if let Some(ref js) = packet.json_transcript {
            all_segments.extend(parse_podcast_json_segments(js));
        }

        let wai_tag = packet
            .wai1_blake3_hex
            .as_deref()
            .map(|h| &h[..h.len().min(16)])
            .unwrap_or("unanchored");

        let mut addresses = Vec::with_capacity(all_segments.len());
        for (idx, seg) in all_segments.into_iter().enumerate() {
            let saliency =
                compute_structural_claim_saliency(seg.t_start_ms, seg.t_end_ms, &seg.text);
            let polarity = seg
                .stance_polarity
                .unwrap_or_else(|| infer_non_arbiter_polarity(&seg.text));
            let group = seg
                .stance_group
                .unwrap_or_else(|| derive_default_stance_group(&seg.text));
            let claim_id = format!(
                "podcast:{}:{}:{}:{}",
                packet.guid, wai_tag, seg.t_start_ms, idx
            );

            let atom = MorphicClaimAtom::new(
                claim_id,
                ModalityTag::PodcastSeam,
                packet.enclosure_url.clone(),
                seg.t_start_ms,
                seg.t_end_ms,
                seg.text,
                seg.speaker,
                polarity,
            )
            .with_frequency(Some((85, 8_000)), saliency)
            .with_stance_group(group)
            .with_contradicts(seg.contradicts);

            addresses.push(self.ingest_atom(atom));
        }
        addresses
    }
}

/// Bilibili PBP high-energy curve + XML `<d p="...">` danmaku seam packet.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BilibiliSeamPacket {
    pub media_url: String,
    pub pbp_events: Vec<f64>,
    pub step_sec: f64,
    pub danmaku_xml: String,
    pub shared_topic_group: Option<String>,
}

/// Parsed Bilibili `<d p="t_sec,mode,fontsize,color,ts,pool,uid_crc,dmid">text</d>` event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DanmakuXmlEvent {
    pub t_sec: f64,
    pub mode: u8,
    pub fontsize: u16,
    pub color: u32,
    pub unix_ts: u64,
    pub pool: u8,
    pub uid_crc: String,
    pub dmid: String,
    pub text: String,
}

/// Zero-dependency parser for Bilibili XML `<d p="t_sec,mode,fontsize,color,ts,pool,uid_crc,dmid">text</d>`.
#[must_use]
pub fn parse_bilibili_danmaku_xml(xml: &str) -> Vec<DanmakuXmlEvent> {
    let mut events = Vec::new();
    let mut rest = xml;
    while let Some(d_pos) = rest.find("<d ") {
        let after_d = &rest[d_pos + 3..];
        let Some(p_pos) = after_d.find("p=\"") else {
            rest = after_d;
            continue;
        };
        let after_p = &after_d[p_pos + 3..];
        let Some(quote_end) = after_p.find('"') else {
            break;
        };
        let p_attr = &after_p[..quote_end];
        let after_attr = &after_p[quote_end + 1..];
        let Some(gt_pos) = after_attr.find('>') else {
            break;
        };
        let body_start = &after_attr[gt_pos + 1..];
        let Some(close_pos) = body_start.find("</d>") else {
            break;
        };
        let raw_text = &body_start[..close_pos];
        rest = &body_start[close_pos + 4..];

        let cols: Vec<&str> = p_attr.split(',').collect();
        if cols.len() < 8 {
            continue;
        }
        let t_sec = cols[0].trim().parse::<f64>().unwrap_or(0.0);
        let mode = cols[1].trim().parse::<u8>().unwrap_or(1);
        let fontsize = cols[2].trim().parse::<u16>().unwrap_or(25);
        let color = cols[3].trim().parse::<u32>().unwrap_or(0xFF_FFFF);
        let unix_ts = cols[4].trim().parse::<u64>().unwrap_or(0);
        let pool = cols[5].trim().parse::<u8>().unwrap_or(0);
        let uid_crc = cols[6].trim().to_string();
        let dmid = cols[7].trim().to_string();
        let text = unescape_xml_entities(raw_text).trim().to_string();
        if text.is_empty() {
            continue;
        }
        events.push(DanmakuXmlEvent {
            t_sec,
            mode,
            fontsize,
            color,
            unix_ts,
            pool,
            uid_crc,
            dmid,
            text,
        });
    }
    events
}

/// Timestamped Podcasting 2.0 / OpenIE Research Radio transcript segment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PodcastTranscriptSegment {
    pub t_start_ms: u64,
    pub t_end_ms: u64,
    pub speaker: Option<String>,
    pub text: String,
    pub stance_polarity: Option<StancePolarity>,
    pub stance_group: Option<String>,
    pub contradicts: Vec<String>,
}

impl PodcastTranscriptSegment {
    #[must_use]
    pub fn new(
        t_start_ms: u64,
        t_end_ms: u64,
        speaker: Option<String>,
        text: impl Into<String>,
    ) -> Self {
        Self {
            t_start_ms,
            t_end_ms: t_end_ms.max(t_start_ms),
            speaker,
            text: text.into(),
            stance_polarity: None,
            stance_group: None,
            contradicts: Vec::new(),
        }
    }
}

/// Podcasting 2.0 / WAI-1 audio provenance + transcript seam packet.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PodcastWaiSeamPacket {
    pub enclosure_url: String,
    pub guid: String,
    pub wai1_blake3_hex: Option<String>,
    pub segments: Vec<PodcastTranscriptSegment>,
    pub webvtt_transcript: Option<String>,
    pub json_transcript: Option<String>,
}

/// Parse Podcasting 2.0 JSON transcript (`{"segments": [{"startTime": 1.2, "endTime": 4.5, "speaker": "...", "body": "..."}]}`
/// or `[{"t_start_ms": ..., "t_end_ms": ..., "speaker": ..., "text": ...}]`).
#[must_use]
pub fn parse_podcast_json_segments(json_str: &str) -> Vec<PodcastTranscriptSegment> {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(json_str) else {
        return Vec::new();
    };
    let items_opt = if let Some(arr) = val.as_array() {
        Some(arr)
    } else {
        val.get("segments").and_then(serde_json::Value::as_array)
    };
    let Some(items) = items_opt else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let t_start_ms = item
            .get("t_start_ms")
            .and_then(serde_json::Value::as_u64)
            .or_else(|| {
                item.get("startTime")
                    .and_then(serde_json::Value::as_f64)
                    .map(|s| (s.max(0.0) * 1000.0).round() as u64)
            })
            .unwrap_or(0);
        let t_end_ms = item
            .get("t_end_ms")
            .and_then(serde_json::Value::as_u64)
            .or_else(|| {
                item.get("endTime")
                    .and_then(serde_json::Value::as_f64)
                    .map(|s| (s.max(0.0) * 1000.0).round() as u64)
            })
            .unwrap_or(t_start_ms + 2_000);
        let speaker = item
            .get("speaker")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
        let text = item
            .get("text")
            .or_else(|| item.get("body"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if !text.is_empty() {
            out.push(PodcastTranscriptSegment::new(
                t_start_ms, t_end_ms, speaker, text,
            ));
        }
    }
    out
}

/// Parse WebVTT cues (`00:01:12.000 --> 00:01:20.500` + optional `<v Speaker>text`) into segments.
#[must_use]
pub fn parse_webvtt_segments(vtt: &str) -> Vec<PodcastTranscriptSegment> {
    let mut out = Vec::new();
    let lines: Vec<&str> = vtt.lines().collect();
    let mut idx = 0usize;
    while idx < lines.len() {
        let line = lines[idx].trim();
        if let Some(arrow_pos) = line.find("-->") {
            let lhs = line[..arrow_pos].trim();
            let rhs_full = line[arrow_pos + 3..].trim();
            let rhs = rhs_full.split_whitespace().next().unwrap_or("");
            if let (Some(t0), Some(t1)) = (parse_vtt_timestamp_ms(lhs), parse_vtt_timestamp_ms(rhs))
            {
                idx += 1;
                let mut text_lines = Vec::new();
                while idx < lines.len() && !lines[idx].trim().is_empty() {
                    text_lines.push(lines[idx].trim());
                    idx += 1;
                }
                let joined = text_lines.join(" ");
                let (speaker, clean_text) = extract_vtt_voice_tag(&joined);
                if !clean_text.is_empty() {
                    out.push(PodcastTranscriptSegment::new(t0, t1, speaker, clean_text));
                }
                continue;
            }
        }
        idx += 1;
    }
    out
}

/// Compute structural claim-density saliency in `[0.0, 1.0]` directly from timestamped speech
/// (lexical uniqueness + quantitative/empirical anchors + causal structure — zero engagement bias).
#[must_use]
pub fn compute_structural_claim_saliency(t_start_ms: u64, t_end_ms: u64, text: &str) -> f64 {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    if tokens.is_empty() {
        return 0.05;
    }
    let unique_lower: BTreeSet<String> = tokens
        .iter()
        .map(|t| {
            t.trim_matches(|c: char| !c.is_alphanumeric())
                .to_ascii_lowercase()
        })
        .filter(|s| s.len() >= 3)
        .collect();

    let lexical_density = (unique_lower.len() as f64 / (tokens.len() as f64)).clamp(0.0, 1.0);
    let numeric_tokens = tokens
        .iter()
        .filter(|t| t.chars().any(|c| c.is_ascii_digit()))
        .count();
    let quant_score = ((numeric_tokens as f64) / 3.0).clamp(0.0, 1.0);

    let causal_bonus = if has_causal_markers(text) { 0.22 } else { 0.0 };
    let duration_sec = ((t_end_ms.saturating_sub(t_start_ms)) as f64 / 1000.0).max(0.5);
    let wps = (tokens.len() as f64) / duration_sec;
    let cadence_score = if (1.2..=5.0).contains(&wps) && tokens.len() >= 6 {
        0.20
    } else {
        0.05
    };

    (0.33 * lexical_density + 0.30 * quant_score + causal_bonus + cadence_score).clamp(0.05, 1.0)
}

#[allow(clippy::too_many_arguments)]
fn compute_claim_blake3(
    claim_id: &str,
    modality: ModalityTag,
    media_url: &str,
    t_start_ms: u64,
    t_end_ms: u64,
    quote: &str,
    speaker: Option<&str>,
    polarity: StancePolarity,
    stance_group: &str,
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"scholar-jouledb-morphic-claim/1\0");
    hasher.update(claim_id.as_bytes());
    hasher.update(b"\0");
    hasher.update(format!("{modality:?}").as_bytes());
    hasher.update(b"\0");
    hasher.update(media_url.as_bytes());
    hasher.update(&t_start_ms.to_le_bytes());
    hasher.update(&t_end_ms.to_le_bytes());
    hasher.update(quote.as_bytes());
    hasher.update(b"\0");
    hasher.update(speaker.unwrap_or("").as_bytes());
    hasher.update(b"\0");
    hasher.update(polarity.as_str().as_bytes());
    hasher.update(b"\0");
    hasher.update(stance_group.as_bytes());
    *hasher.finalize().as_bytes()
}

fn hex_prefix_8(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(16);
    for &b in bytes.iter().take(8) {
        use fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn derive_default_stance_group(quote: &str) -> String {
    let mut syms = extract_semantic_symbols(quote);
    syms.sort();
    syms.dedup();
    let top: Vec<&str> = syms.iter().map(String::as_str).take(4).collect();
    format!("topic:{}", top.join("+"))
}

fn has_causal_markers(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    const MARKERS: [&str; 9] = [
        "because",
        "therefore",
        "causes",
        "caused by",
        "leads to",
        "results in",
        "due to",
        "因为",
        "导致",
    ];
    MARKERS
        .iter()
        .any(|m| lower.contains(m) || text.contains(m))
}

fn infer_non_arbiter_polarity(text: &str) -> StancePolarity {
    let lower = text.to_ascii_lowercase();
    const CHALLENGE_MARKERS: [&str; 12] = [
        "disputed",
        "refute",
        "refutes",
        "artifact",
        "not reproducible",
        "failed to replicate",
        "contrary",
        "false",
        "质疑",
        "并非",
        "假象",
        "未证实",
    ];
    if CHALLENGE_MARKERS
        .iter()
        .any(|m| lower.contains(m) || text.contains(m))
    {
        return StancePolarity::Challenge;
    }
    if text.contains('?') || text.contains('？') {
        return StancePolarity::Question;
    }
    const SUPPORT_MARKERS: [&str; 8] = [
        "confirmed",
        "replicated",
        "verified",
        "demonstrates",
        "proves",
        "复现成功",
        "证实",
        "成了",
    ];
    if SUPPORT_MARKERS
        .iter()
        .any(|m| lower.contains(m) || text.contains(m))
    {
        return StancePolarity::Support;
    }
    StancePolarity::Observation
}

fn danmaku_mode_to_spatial(mode: u8, t_sec: f64) -> SpatialLocator {
    let phase = ((t_sec * 0.25).fract() as f32).clamp(0.0, 0.8);
    match mode {
        4 => SpatialLocator::Bbox2D {
            x0: 0.25,
            y0: 0.82,
            x1: 0.75,
            y1: 0.96,
        },
        5 => SpatialLocator::Bbox2D {
            x0: 0.25,
            y0: 0.04,
            x1: 0.75,
            y1: 0.18,
        },
        _ => SpatialLocator::Bbox2D {
            x0: phase,
            y0: 0.10,
            x1: (phase + 0.20).min(1.0),
            y1: 0.35,
        },
    }
}

fn min_max_slice(vals: &[f64]) -> (f64, f64) {
    if vals.is_empty() {
        return (0.0, 1.0);
    }
    let mut mn = f64::INFINITY;
    let mut mx = f64::NEG_INFINITY;
    for &v in vals {
        if v < mn {
            mn = v;
        }
        if v > mx {
            mx = v;
        }
    }
    (mn, mx)
}

fn unescape_xml_entities(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn parse_vtt_timestamp_ms(ts: &str) -> Option<u64> {
    let clean = ts.trim().replace(',', ".");
    let parts: Vec<&str> = clean.split(':').collect();
    let (hours, mins, secs_str) = match parts.as_slice() {
        [h, m, s] => (h.parse::<u64>().ok()?, m.parse::<u64>().ok()?, *s),
        [m, s] => (0u64, m.parse::<u64>().ok()?, *s),
        _ => return None,
    };
    let secs = secs_str.parse::<f64>().ok()?;
    let total_ms = (hours * 3_600_000) + (mins * 60_000) + ((secs * 1000.0).round() as u64);
    Some(total_ms)
}

fn extract_vtt_voice_tag(raw: &str) -> (Option<String>, String) {
    let trimmed = raw.trim();
    if let Some(after_v) = trimmed.strip_prefix("<v ") {
        if let Some(gt) = after_v.find('>') {
            let speaker = after_v[..gt].trim().to_string();
            let body = after_v[gt + 1..]
                .trim()
                .trim_end_matches("</v>")
                .trim()
                .to_string();
            let spk = if speaker.is_empty() {
                None
            } else {
                Some(speaker)
            };
            return (spk, body);
        }
    }
    (None, trimmed.to_string())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn five_axis_orthogonal_unbinding_proves_1280b_cross_domain_separability() {
        let media = "https://radio.openie.dev/episodes/ep42.opus";
        let spatial = SpatialLocator::Bbox2D {
            x0: 0.1,
            y0: 0.2,
            x1: 0.4,
            y1: 0.6,
        };
        let atom = MorphicClaimAtom::new(
            "claim:ep42:001",
            ModalityTag::Video,
            media,
            120_000,
            124_500,
            "Ambient pressure superconductivity requires flux pinning verification",
            Some("Dr. Lin".to_string()),
            StancePolarity::Support,
        )
        .with_frequency(Some((300, 3_400)), 0.88)
        .with_spatial(spatial.clone())
        .with_stance_group("lk99_flux_pinning");

        assert_eq!(atom.five_axis.byte_len(), HOLOGRAM_BYTES);
        assert_eq!(HOLOGRAM_BYTES, 1280);

        let (sem_probe, _) = encode_semantic_filler(
            "Ambient pressure superconductivity requires flux pinning verification",
        );
        let time_probe = encode_time_filler(media, 120_000, 124_500);
        let freq_probe = encode_frequency_filler(Some((300, 3_400)), 0.88);
        let spat_probe = encode_spatial_filler(&spatial);
        let stance_probe = encode_stance_filler(StancePolarity::Support, Some("Dr. Lin"));

        // Each matching axis filler resonates near 11/16 = 0.6875 (>30 sigma above 0.50).
        assert!(atom.axis_resonance(AxisRole::Semantic, &sem_probe) > 0.63);
        assert!(atom.axis_resonance(AxisRole::Time, &time_probe) > 0.63);
        assert!(atom.axis_resonance(AxisRole::Frequency, &freq_probe) > 0.63);
        assert!(atom.axis_resonance(AxisRole::Spatial, &spat_probe) > 0.63);
        assert!(atom.axis_resonance(AxisRole::Stance, &stance_probe) > 0.63);

        // Cross-axis probes and wrong-media time probes stay orthogonal (~0.50).
        let cross_sem_on_stance = atom.axis_resonance(AxisRole::Stance, &sem_probe);
        assert!(
            (0.44..=0.56).contains(&cross_sem_on_stance),
            "expected orthogonal cross-axis resonance, got {cross_sem_on_stance}"
        );
        let other_media_time =
            encode_time_filler("https://bilibili.com/video/BV1other", 120_000, 124_500);
        let wrong_media_res = atom.axis_resonance(AxisRole::Time, &other_media_time);
        assert!(
            (0.44..=0.56).contains(&wrong_media_res),
            "expected orthogonal media-shifted time resonance, got {wrong_media_res}"
        );
    }

    #[test]
    fn non_arbiter_opposing_claims_never_cancel_and_surface_together_with_retractions() {
        let mut store = MorphicClaimStore::new();
        let media = "https://radio.openie.dev/episodes/debate-09.opus";

        // Both claims route to CompetitiveComparison and share topic + timestamp window,
        // yet hold opposing stances (`Support` vs `Challenge`).
        let pro = MorphicClaimAtom::new(
            "claim:pro:1",
            ModalityTag::PodcastSeam,
            media,
            60_500,
            64_000,
            "Zero resistance transition confirmed at 400 Kelvin ambient pressure",
            Some("Lab Alpha".to_string()),
            StancePolarity::Support,
        )
        .with_stance_group("lk99_400k_transition")
        .with_preferred_attractor(AttractorKind::CompetitiveComparison);

        let con = MorphicClaimAtom::new(
            "claim:con:2",
            ModalityTag::PodcastSeam,
            media,
            61_000,
            64_500,
            " Sharp resistivity drop is a Cu2S phase transition artifact, not superconducting",
            Some("Replication Consortium".to_string()),
            StancePolarity::Challenge,
        )
        .with_stance_group("lk99_400k_transition")
        .with_contradicts(vec!["claim:pro:1".to_string()])
        .with_preferred_attractor(AttractorKind::CompetitiveComparison);

        let retracted_note = MorphicClaimAtom::new(
            "claim:retracted:3",
            ModalityTag::Document,
            "https://doi.org/10.1000/retracted-preprint",
            0,
            0,
            "Initial raw resistance table retracted due to calibration offset",
            Some("Lab Alpha".to_string()),
            StancePolarity::Challenge,
        )
        .with_stance_group("lk99_400k_transition")
        .with_retracted(true)
        .with_preferred_attractor(AttractorKind::CompetitiveComparison);

        let addr_pro = store.ingest_atom(pro);
        let addr_con = store.ingest_atom(con);
        let addr_ret = store.ingest_atom(retracted_note);

        // Opposing claims in CompetitiveComparison must occupy distinct sub-basins!
        assert_ne!(addr_pro.subbasin_idx, addr_con.subbasin_idx);
        assert!(addr_pro
            .basin_id()
            .starts_with("attractor:CompetitiveComparison#0:blake3:"));
        assert!(addr_con
            .basin_id()
            .starts_with("attractor:CompetitiveComparison#1:blake3:"));
        assert_eq!(addr_ret.subbasin_idx, 1);

        // Query specifically anchored to Support + Lab Alpha (`top_k = 1`).
        let query = MorphicQuery::for_text(
            "Zero resistance transition confirmed at 400 Kelvin ambient pressure",
            1,
        )
        .with_time(media, 60_500, 64_000)
        .with_stance(StancePolarity::Support, Some("Lab Alpha".to_string()));

        let outcome = store.distinguish(&query);
        assert!(outcome.non_arbiter);
        assert_eq!(outcome.states_distinguished, 1);
        assert_eq!(outcome.distinguished_claims[0].leaf.claim_id, "claim:pro:1");

        // Both opposing Challenge claims MUST surface in `contradictions_surfaced`,
        // and the retracted claim MUST be counted in `retracted_count` without deletion!
        let contra_ids: Vec<&str> = outcome
            .contradictions_surfaced
            .iter()
            .map(|c| c.claim_id.as_str())
            .collect();
        assert!(contra_ids.contains(&"claim:con:2"));
        assert!(contra_ids.contains(&"claim:retracted:3"));
        assert_eq!(outcome.retracted_count, 1);
    }

    #[test]
    fn local_subbasin_splits_in_o1_and_reports_honest_storage_footprint() {
        let mut store = MorphicClaimStore::with_subbasin_capacity(4);
        let spatial_atom = MorphicClaimAtom::new(
            "spatial:anchor:0",
            ModalityTag::Sensor3D,
            "lidar://scan-01",
            1_000,
            2_000,
            "Bridge pier deflection 3mm",
            None,
            StancePolarity::Observation,
        )
        .with_spatial(SpatialLocator::Struct3D {
            x_mm: 1200,
            y_mm: -450,
            z_mm: 300,
            radius_mm: 100,
        });
        let spatial_addr_before = store.ingest_atom(spatial_atom);

        for i in 0..10u64 {
            let atom = MorphicClaimAtom::new(
                format!("pod:seg:{i}"),
                ModalityTag::PodcastSeam,
                "https://radio.openie.dev/ep1.mp3",
                i * 10_000,
                i * 10_000 + 4_000,
                format!("Empirical throughput observation segment number {i}"),
                Some("Host".to_string()),
                StancePolarity::Observation,
            );
            let _ = store.ingest_atom(atom);
        }

        let temporal_basin = store
            .basin(AttractorKind::TemporalContextEncoding)
            .expect("temporal basin exists");
        assert_eq!(temporal_basin.subbasins.len(), 3); // 4 + 4 + 2
        assert_eq!(temporal_basin.local_splits, 2);

        // Unrelated SpatialTemplateMatch basin was never rebuilt or shifted.
        let spatial_leaf = store
            .leaf_by_claim_id("spatial:anchor:0")
            .expect("spatial leaf intact");
        assert_eq!(spatial_leaf.address, spatial_addr_before);

        let fp = store.footprint();
        assert_eq!(fp.active_attractors, 2);
        assert_eq!(fp.subbasin_count, 4); // 3 temporal + 1 spatial
        assert_eq!(fp.hologram_bytes, (4 * HOLOGRAM_BYTES) as u64);
        assert!(fp.codebook_bytes > 0);
        assert!(fp.materialized_leaf_bytes > 0);
    }

    #[test]
    fn bilibili_pbp_and_xml_danmaku_seam_weights_saliency_and_preserves_disputes() {
        let mut store = MorphicClaimStore::new();
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?><i>
            <d p="2.1,1,25,16777215,1710000001,0,1111aaaa,9001">前排打卡</d>
            <d p="11.4,1,25,16777215,1710000005,0,2222bbbb,9002">室温超导复现成功！零电阻稳了</d>
            <d p="12.8,5,25,16711680,1710000009,0,3333cccc,9003">质疑：其实是硫化亚铜相变假象，未证实</d>
        </i>"#;
        let packet = BilibiliSeamPacket {
            media_url: "https://www.bilibili.com/video/BV1ScholarSeam".to_string(),
            pbp_events: vec![10.0, 20.0, 110.0, 30.0],
            step_sec: 5.0,
            danmaku_xml: xml.to_string(),
            shared_topic_group: Some("bv1_superconductor_peak".to_string()),
        };

        let addrs = store.ingest_bilibili_seam(&packet);
        assert_eq!(addrs.len(), 3);

        let intro = store.leaf_by_claim_id("bilibili:dmid:9001").expect("9001");
        let peak_pro = store.leaf_by_claim_id("bilibili:dmid:9002").expect("9002");
        let peak_con = store.leaf_by_claim_id("bilibili:dmid:9003").expect("9003");

        assert!((intro.saliency_score - 0.0).abs() < 1e-9);
        assert!((peak_pro.saliency_score - 1.0).abs() < 1e-9);
        assert!((peak_con.saliency_score - 1.0).abs() < 1e-9);
        assert_eq!(peak_pro.stance_polarity, StancePolarity::Support);
        assert_eq!(peak_con.stance_polarity, StancePolarity::Challenge);

        let outcome = store.distinguish(&MorphicQuery::for_text("室温超导零电阻", 2));
        assert!(outcome.non_arbiter);
        assert!(!outcome.contradictions_surfaced.is_empty());
    }

    #[test]
    fn podcast_wai_seam_computes_structural_saliency_and_parses_webvtt() {
        let mut store = MorphicClaimStore::new();
        let vtt = "WEBVTT\n\n\
            00:00:01.000 --> 00:00:03.000\n\
            <v Host>Hello hello testing mic one two</v>\n\n\
            00:01:10.000 --> 00:01:18.000\n\
            <v Dr. Ada>Measured 287.33 mJ across 8 counterfactual branches at 2.58 ms p50 because copy-on-write avoids global index rebuilds</v>\n";

        let packet = PodcastWaiSeamPacket {
            enclosure_url: "https://radio.openie.dev/ep88.opus".to_string(),
            guid: "openie-radio-ep88".to_string(),
            wai1_blake3_hex: Some(
                "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90".to_string(),
            ),
            segments: Vec::new(),
            webvtt_transcript: Some(vtt.to_string()),
            json_transcript: Some(
                r#"{"segments":[{"startTime":95.0,"endTime":102.0,"speaker":"Dr. Bob","body":"Independent replication measured 290.1 mJ with zero schema DDL"}]}"#.to_string(),
            ),
        };

        let addrs = store.ingest_podcast_wai_seam(&packet);
        assert_eq!(addrs.len(), 3);

        let banter = store
            .leaf_by_claim_id("podcast:openie-radio-ep88:a1b2c3d4e5f60718:1000:0")
            .expect("banter leaf");
        let dense = store
            .leaf_by_claim_id("podcast:openie-radio-ep88:a1b2c3d4e5f60718:70000:1")
            .expect("dense leaf");

        assert!(
            dense.saliency_score > banter.saliency_score + 0.30,
            "expected structural claim saliency ({}) >> banter ({})",
            dense.saliency_score,
            banter.saliency_score
        );
        assert_eq!(dense.address.attractor, "ShallowCausalInference");
    }
}
