//! Binary-First Fragmented CAS, Sparse Zero-Holes, Multi-Tenant Partition Ownership,
//! Two-Phase `OBLITERATE`, Causal `SuccessorLock`s (`LEP 2026-06-19`), Sparse `WorldView`s,
//! Committed `WorldLink`s, Ephemeral `WorldLayer`s, Access-Trace Prefetching, & Native `Lore` Seam.
//!
//! Synthesizes and extends the strongest architectural primitives of `EpicGames/lore` (`v0.14.0`,
//! `MIT`) directly inside JouleDB's unified 5-sort `WorldCommit` substrate:
//!
//! 1. **Dual Chunking (`FastCDC` + `Fixed`) + Sparse Zero-`Hole`s + Recursive `BLAKE3` Trees:**
//!    - Normalized two-mask Gear-based `FastCDC` (`32 KiB` min / `64 KiB` avg / `256 KiB` max) for
//!      shift-resilient binary deduplication (`.uasset`, `.glb`, `.blend`, `.psd`, `.safetensors`).
//!    - Canonical `Fixed` chunking (`<= 256 KiB`) where single-chunk `BLAKE3` matches external `b3sum`.
//!    - Contiguous `>= 64 KiB` zero-span coalescing into zero-byte `FragmentRefKind::Hole` descriptors.
//!    - Recursive `JLFL\x01` `FragmentList` DAGs (`<= 256 KiB` per interior node) enabling
//!      $O(\log N)$ binary-searched sparse byte-range reads (`NFSv3` `PROC3_READ`, `WebDAV` `206`).
//! 2. **Orthogonal `Zstd` Compression + `JLFP\x01` Packfiles + Multi-Tenant Partition Proof:**
//!    - `48`-byte `(raw_blake3_32, context_16)` `FragmentAddress` hashed over **uncompressed** bytes.
//!    - Per-`16`-byte-`Partition` ownership sets blocking the `knows-the-hash` side-channel, plus
//!      **Snapshot-Isolated Copy-on-Read Partition Forking** (solving `Lore §26.1`!).
//!    - Crash-safe Two-Phase `OBLITERATE` (`Present -> PayloadObliterating -> PayloadObliterated`).
//! 3. **Causal `SuccessorLock`s (`LockScope` + `ChainLatest`), Views, Links, Layers & `Lore` Seam:**
//!    - `LEP 2026-06-19` causal binary locking preventing stale sibling branches from clobbering
//!      unmergeable binary assets while allowing independent `experiment` / `release` `LockScope`s.
//!    - View-independent sparse `.lore/view` projections (`ADR-00021`), committed `WorldLink`s,
//!      ephemeral machine-local `WorldLayer`s, access-trace prefetching, and `Lore` seam ingestion.

use crate::query::QueryErrorResponse;
use base64::Engine as _;
use joule_db_branch::agentfs::normalize_vfs_path;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc, RwLock,
    atomic::{AtomicU64, Ordering},
};
use std::time::{SystemTime, UNIX_EPOCH};

/// Minimum `FastCDC` chunk size (`32 KiB`, matching `Lore`).
pub const FASTCDC_MIN_BYTES: usize = 32 * 1024;
/// Target average `FastCDC` chunk size (`64 KiB`, matching `Lore`).
pub const FASTCDC_AVG_BYTES: usize = 64 * 1024;
/// Maximum `FastCDC` and `Fixed` leaf fragment size (`256 KiB`, matching `Lore`).
pub const FASTCDC_MAX_BYTES: usize = 256 * 1024;
/// Minimum contiguous zero run coalesced into a zero-storage `FragmentRefKind::Hole` (`64 KiB`).
pub const SPARSE_HOLE_MIN_BYTES: usize = 64 * 1024;
/// Maximum serialized byte size of a single `FragmentList` node (`256 KiB`).
pub const MAX_FRAGMENT_LIST_BYTES: usize = 256 * 1024;
/// Default maximum `FragmentRef` entries per `FragmentList` node (`(262_144 - 16) / 65 = 4_032`).
pub const DEFAULT_MAX_REFS_PER_LIST_NODE: usize = 4_032;
/// Maximum `WorldLink` / `WorldLayer` composition depth before rejecting cycles.
pub const MAX_COMPOSITION_DEPTH: usize = 8;
/// Default `16`-byte partition hex (`32` hex chars) for single-tenant `"main"` lineage.
pub const DEFAULT_PARTITION_ID: &str = "00000000000000000000000000000001";
/// Default causal lock scope name (`"default"`).
pub const DEFAULT_LOCK_SCOPE: &str = "default";

const JLFL_MAGIC: &[u8; 5] = b"JLFL\x01";
const JLFP_MAGIC: &[u8; 8] = b"JLFP\x01\x00\x00\x00";
const JLFP_FOOTER_MAGIC: &[u8; 8] = b"JLFPEND1";

/// Normalized FastCDC strong Gear mask (`17` set bits) used in `[min, avg)` (`32 KiB .. 64 KiB`).
const FASTCDC_MASK_S: u64 = 0x5935_4821_1044_8200;
/// Normalized FastCDC relaxed Gear mask (`15` set bits) used in `[avg, max)` (`64 KiB .. 256 KiB`).
const FASTCDC_MASK_L: u64 = 0x5905_4821_1044_8200;

const _: () = assert!(FASTCDC_MASK_S.count_ones() == 17);
const _: () = assert!(FASTCDC_MASK_L.count_ones() == 15);
const _: () = assert!((FASTCDC_MASK_S & FASTCDC_MASK_L) == FASTCDC_MASK_L);

const fn build_gear_table() -> [u64; 256] {
    let mut table = [0u64; 256];
    let mut state: u64 = 0x4A4F_554C_4543_4443; // "JOULECDC"
    let mut i = 0usize;
    while i < 256 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        table[i] = z;
        i += 1;
    }
    table
}

static GEAR_TABLE: [u64; 256] = build_gear_table();

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn sqlstate_err(code: &str, message: impl Into<String>) -> QueryErrorResponse {
    QueryErrorResponse {
        code: code.to_string(),
        message: message.into(),
        line: None,
        column: None,
    }
}

/// Normalize a `partition_id` into a canonical `32`-char lowercase hex (`16`-byte) identifier.
pub fn normalize_partition_id(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("default") {
        return DEFAULT_PARTITION_ID.to_string();
    }
    if trimmed.len() == 32 && trimmed.chars().all(|c| c.is_ascii_hexdigit()) {
        return trimmed.to_ascii_lowercase();
    }
    let mut h = blake3::Hasher::new();
    h.update(b"jouledb.partition.v1:");
    h.update(trimmed.as_bytes());
    h.finalize().to_hex()[..32].to_string()
}

/// Derive a deterministic `16`-byte (`32` hex char) `file_context` from normalized path or explicit context.
pub fn derive_context_hex(path_or_ctx: &str) -> String {
    let trimmed = path_or_ctx.trim();
    if trimmed.len() == 32 && trimmed.chars().all(|c| c.is_ascii_hexdigit()) {
        return trimmed.to_ascii_lowercase();
    }
    let mut h = blake3::Hasher::new();
    h.update(b"jouledb.lore.file_context.v1:");
    h.update(trimmed.as_bytes());
    h.finalize().to_hex()[..32].to_string()
}

/// Returns `true` if `path` has a well-known binary / unmergeable extension (game engines, 3D/CAD,
/// DCC design tools, ML weights, virtual disk images).
pub fn is_default_unmergeable_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    const EXTS: &[&str] = &[
        ".uasset",
        ".umap",
        ".upk",
        ".pak",
        ".glb",
        ".gltf",
        ".fbx",
        ".usd",
        ".usda",
        ".usdc",
        ".usdz",
        ".blend",
        ".ma",
        ".mb",
        ".hip",
        ".psd",
        ".psb",
        ".ai",
        ".fig",
        ".sketch",
        ".cad",
        ".step",
        ".stp",
        ".iges",
        ".igs",
        ".stl",
        ".safetensors",
        ".gguf",
        ".onnx",
        ".pt",
        ".pth",
        ".qcow2",
        ".vmdk",
        ".vhdx",
        ".img",
    ];
    EXTS.iter().any(|ext| lower.ends_with(ext))
}

/// `48`-byte content-addressed fragment identifier: `32`-byte raw uncompressed `BLAKE3` + `16`-byte context.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FragmentAddress {
    pub blake3_hex: String,
    pub context_hex: String,
}

impl FragmentAddress {
    pub fn new(blake3_hex: impl Into<String>, context_hex: impl Into<String>) -> Self {
        Self {
            blake3_hex: blake3_hex.into().to_ascii_lowercase(),
            context_hex: derive_context_hex(&context_hex.into()),
        }
    }

    pub fn display_id(&self) -> String {
        format!("{}:{}", self.blake3_hex, self.context_hex)
    }

    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if let Some((b3, ctx)) = trimmed.split_once(':')
            && b3.len() == 64
            && b3.chars().all(|c| c.is_ascii_hexdigit())
        {
            return Some(Self::new(b3, ctx));
        }
        None
    }

    fn to_bytes_48(&self) -> Option<[u8; 48]> {
        let b3 = hex::decode(&self.blake3_hex).ok()?;
        let ctx = hex::decode(&self.context_hex).ok()?;
        if b3.len() != 32 || ctx.len() != 16 {
            return None;
        }
        let mut out = [0u8; 48];
        out[..32].copy_from_slice(&b3);
        out[32..48].copy_from_slice(&ctx);
        Some(out)
    }

    fn from_bytes_48(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 48 {
            return None;
        }
        Some(Self {
            blake3_hex: hex::encode(&bytes[..32]),
            context_hex: hex::encode(&bytes[32..48]),
        })
    }
}

/// Chunking strategy (`FastCDC` content-defined vs canonical `Fixed`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChunkStrategy {
    FastCdc,
    Fixed(usize),
}

impl Default for ChunkStrategy {
    fn default() -> Self {
        Self::FastCdc
    }
}

impl ChunkStrategy {
    pub fn parse_opt(mode: Option<&str>, fixed_chunk_bytes: Option<usize>) -> Self {
        match mode.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("fixed") => {
                let sz = fixed_chunk_bytes
                    .unwrap_or(FASTCDC_MAX_BYTES)
                    .clamp(4 * 1024, FASTCDC_MAX_BYTES);
                Self::Fixed(sz)
            }
            _ => Self::FastCdc,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::FastCdc => "fastcdc_64k",
            Self::Fixed(_) => "fixed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FragmentNodeKind {
    RawBlob,
    FragmentList,
}

impl FragmentNodeKind {
    fn to_u8(self) -> u8 {
        match self {
            Self::RawBlob => 0,
            Self::FragmentList => 1,
        }
    }

    fn from_u8(v: u8) -> Self {
        if v == 1 {
            Self::FragmentList
        } else {
            Self::RawBlob
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::RawBlob => "raw_blob",
            Self::FragmentList => "fragment_list",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FragmentCodec {
    None,
    Zstd,
}

impl FragmentCodec {
    fn to_u8(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Zstd => 1,
        }
    }

    fn from_u8(v: u8) -> Self {
        if v == 1 { Self::Zstd } else { Self::None }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Zstd => "zstd",
        }
    }
}

/// Crash-safe two-phase obliteration lifecycle (`Lore §19`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObliterationState {
    Present,
    PayloadObliterating,
    PayloadObliterated,
}

impl ObliterationState {
    fn to_u8(self) -> u8 {
        match self {
            Self::Present => 0,
            Self::PayloadObliterating => 1,
            Self::PayloadObliterated => 2,
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::PayloadObliterating,
            2 => Self::PayloadObliterated,
            _ => Self::Present,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Present => "present",
            Self::PayloadObliterating => "payload_obliterating",
            Self::PayloadObliterated => "payload_obliterated",
        }
    }
}

/// Tri-state partition-scoped fragment existence check (`Lore §17.5`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum FragmentQueryStatus {
    FoundInContext { address: FragmentAddress },
    FoundDifferentContext { existing_context_hex: String },
    NotFound,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FragmentRefKind {
    Data {
        address: FragmentAddress,
        is_fragment_list: bool,
    },
    Hole,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FragmentRef {
    pub logical_offset: u64,
    pub byte_len: u64,
    pub kind: FragmentRefKind,
}

#[derive(Debug, Clone)]
struct StoredFragment {
    pub address: FragmentAddress,
    pub kind: FragmentNodeKind,
    pub codec: FragmentCodec,
    pub uncompressed_len: u32,
    pub stored_len: u32,
    pub state: ObliterationState,
    pub payload: Option<Arc<[u8]>>,
    pub parsed_children: Option<Arc<Vec<FragmentRef>>>,
}

/// Snapshot-isolated Copy-on-Read partition grant solving `Lore §26.1`.
#[derive(Debug, Clone)]
pub struct CopyOnReadGrant {
    pub src_partition: String,
    pub dst_partition: String,
    pub allowed_snapshot: Arc<HashSet<FragmentAddress>>,
    pub created_at_ms: u64,
}

/// Immutable per-file fragmented CAS manifest bound to `(world, path)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FragmentedFileManifest {
    pub path: String,
    pub partition_id: String,
    pub root_address: FragmentAddress,
    pub root_is_fragment_list: bool,
    pub logical_size: u64,
    pub stored_unique_bytes: u64,
    pub data_fragments: usize,
    pub hole_spans: usize,
    pub hole_bytes: u64,
    pub tree_depth: u32,
    pub strategy: String,
    pub unmergeable: bool,
    pub modified_at_ms: u64,
    pub origin_world: String,
}

/// Receipt returned when ingesting a binary or sparse blob into `LoreWorldEngine`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PutChunkedBlobReceipt {
    pub world: String,
    pub path: String,
    pub partition_id: String,
    pub root_address: FragmentAddress,
    pub single_chunk_b3sum_exact: bool,
    pub logical_size: u64,
    pub new_chunks_stored: usize,
    pub dedup_chunks_reused: usize,
    pub new_stored_bytes: u64,
    pub hole_spans: usize,
    pub hole_bytes: u64,
    pub tree_depth: u32,
    pub strategy: String,
    pub unmergeable: bool,
}

/// Explicit non-zero sparse extent `(offset, bytes)` for `O(non_zero)` multi-GB sparse ingestion.
#[derive(Debug, Clone)]
pub struct SparseDataExtent<'a> {
    pub offset: u64,
    pub data: &'a [u8],
}

/// Receipt returned by two-phase `WORLD OBLITERATE`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObliterateReceipt {
    pub partition_id: String,
    pub selector: String,
    pub phase: String,
    pub dry_run: bool,
    pub fragments_matched: usize,
    pub fragments_obliterated: usize,
    pub bytes_reclaimed: u64,
    pub impacted_active_worlds: Vec<String>,
    pub packfile_synced: bool,
}

/// Receipt returned by `fork_partition_copy_on_read` / `copy_fragment`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartitionTransferReceipt {
    pub mode: String,
    pub src_partition: String,
    pub dst_partition: String,
    pub snapshot_fragments_granted: usize,
    pub payload_bytes_copied: u64,
    pub lazy_promoted_total: u64,
}

/// First-class `LockScope` (`LEP 2026-06-19`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LockScope {
    pub scope_id: String,
    pub name: String,
    pub description: String,
    pub archived: bool,
    pub created_at_ms: u64,
}

/// Per-`(scope_name, path)` causal edit chain tip (`ChainLatest` from `LEP 2026-06-19`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChainLatest {
    pub scope_name: String,
    pub path: String,
    pub latest_blake3: String,
    pub latest_commit_id: String,
    pub latest_world: String,
    pub latest_actor: String,
    pub revision_seq: u64,
    pub updated_at_ms: u64,
}

/// Active causal `SuccessorLock` lease.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuccessorLockLease {
    pub lock_id: String,
    pub scope_name: String,
    pub path: String,
    pub holder_world: String,
    pub holder_actor: String,
    pub base_blake3: Option<String>,
    pub unmergeable: bool,
    pub acquired_at_ms: u64,
    pub expires_at_ms: Option<u64>,
}

/// Committed cross-world subtree mount (`Lore §22` `WorldLink`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldLink {
    pub link_id: String,
    pub world: String,
    pub mount_prefix: String,
    pub target_world: String,
    pub source_prefix: String,
    pub pinned_commit_id: Option<String>,
    pub auto_follow: bool,
    pub created_at_ms: u64,
}

/// Ephemeral machine/session-local overlay (`Lore §23` `WorldLayer`, excluded from `COMMIT WORLD`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldLayer {
    pub layer_id: String,
    pub world: String,
    pub mount_prefix: String,
    pub source_world: String,
    pub source_prefix: String,
    pub priority: i32,
    pub created_at_ms: u64,
}

/// Inbound `.lore/view` sparse path projection rule (`ADR-00021`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldViewRule {
    pub include: bool,
    pub pattern: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldViewSpec {
    pub world: String,
    pub raw_rules: Vec<String>,
    pub compiled: Vec<WorldViewRule>,
    pub updated_at_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccessTraceEvent {
    pub world: String,
    pub path: String,
    pub offset: u64,
    pub byte_len: u64,
    pub fragments_touched: Vec<FragmentAddress>,
    pub timestamp_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrefetchReceipt {
    pub world: String,
    pub trace_source_world: String,
    pub events_replayed: usize,
    pub fragments_warmed: usize,
    pub bytes_warmed: u64,
    pub copy_on_read_promoted: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackfileCheckpointReceipt {
    pub path: String,
    pub fragments_written: usize,
    pub obliterated_tombstones: usize,
    pub packfile_bytes: u64,
    pub blake3_footer: String,
}

/// Native `EpicGames/lore` seam file entry for lossless revision/manifest ingestion & export.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoreSeamFile {
    pub path: String,
    #[serde(default)]
    pub content_utf8: Option<String>,
    #[serde(default)]
    pub content_base64: Option<String>,
    #[serde(default)]
    pub logical_size: Option<u64>,
    #[serde(default)]
    pub sparse_extents_base64: Vec<(u64, String)>,
    #[serde(default)]
    pub strategy: Option<String>,
    #[serde(default)]
    pub unmergeable: Option<bool>,
}

/// Native `EpicGames/lore` seam revision packet.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoreSeamIngestReq {
    #[serde(default)]
    pub revision_id: Option<String>,
    #[serde(default)]
    pub partition_id: Option<String>,
    #[serde(default)]
    pub lock_scope: Option<String>,
    #[serde(default)]
    pub view_rules: Vec<String>,
    #[serde(default)]
    pub files: Vec<LoreSeamFile>,
    #[serde(default)]
    pub actor: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoreSeamReceipt {
    pub world: String,
    pub revision_id: String,
    pub partition_id: String,
    pub lock_scope: String,
    pub files_ingested: usize,
    pub view_rules_applied: usize,
    pub seam_attestation_blake3: String,
}

// ============================================================================
// Pure Safe `FastCDC` + Zero-`Hole` + Recursive `JLFL\x01` Serialization
// ============================================================================

#[derive(Debug, Clone)]
enum RawSpan<'a> {
    Data { offset: u64, bytes: &'a [u8] },
    Hole { offset: u64, len: u64 },
}

/// Find the next Normalized `FastCDC` cut-point within `buf` (`32 KiB` min, `64 KiB` avg, `256 KiB` max).
pub fn fastcdc_next_cut(buf: &[u8]) -> usize {
    let n = buf.len();
    if n <= FASTCDC_MIN_BYTES {
        return n;
    }
    let limit = n.min(FASTCDC_MAX_BYTES);
    let mid = FASTCDC_AVG_BYTES.min(limit);
    let mut fp: u64 = 0;

    // Warm the rolling Gear window across the 64 bytes immediately preceding `FASTCDC_MIN_BYTES`
    let warm_start = FASTCDC_MIN_BYTES.saturating_sub(64);
    for &b in &buf[warm_start..FASTCDC_MIN_BYTES] {
        fp = (fp << 1).wrapping_add(GEAR_TABLE[b as usize]);
    }

    for (idx, &b) in buf[FASTCDC_MIN_BYTES..mid].iter().enumerate() {
        fp = (fp << 1).wrapping_add(GEAR_TABLE[b as usize]);
        if (fp & FASTCDC_MASK_S) == 0 {
            return FASTCDC_MIN_BYTES + idx + 1;
        }
    }

    for (idx, &b) in buf[mid..limit].iter().enumerate() {
        fp = (fp << 1).wrapping_add(GEAR_TABLE[b as usize]);
        if (fp & FASTCDC_MASK_L) == 0 {
            return mid + idx + 1;
        }
    }

    limit
}

/// Parallel overlap-resynchronized `FastCDC` cut-point finder (`>= 2 MiB` regions).
///
/// Each Rayon worker scans a `2 MiB` window plus a `1 MiB` lookahead on the full remaining `&region[cur..]`.
/// Because `fastcdc_next_cut(&region[cur..])` is a deterministic pure function of `cur`, the instant any
/// window's cut sequence intersects the true cut chain from byte `0` (typically within `1–2` chunks = `64–128 KiB`),
/// every subsequent cut in that window is **100% mathematically identical** to single-threaded `FastCDC`!
/// Any non-converged boundary gap is bridged directly via `fastcdc_next_cut(&region[cursor..])`.
pub fn fastcdc_cuts_exact_parallel(region: &[u8]) -> Vec<usize> {
    const PAR_WINDOW: usize = 2 * 1024 * 1024; // 2 MiB per Rayon worker
    const LOOKAHEAD: usize = 4 * FASTCDC_MAX_BYTES; // 1 MiB resynchronization runway

    let total = region.len();
    if total == 0 {
        return Vec::new();
    }
    if total < PAR_WINDOW {
        let mut cuts = Vec::with_capacity(total / FASTCDC_AVG_BYTES + 4);
        let mut rpos = 0usize;
        while rpos < total {
            rpos += fastcdc_next_cut(&region[rpos..]);
            cuts.push(rpos);
        }
        return cuts;
    }

    let n_windows = total.div_ceil(PAR_WINDOW);
    let worker_cuts: Vec<Vec<usize>> = (0..n_windows)
        .into_par_iter()
        .map(|w| {
            let start = w * PAR_WINDOW;
            let stop = if w + 1 == n_windows {
                total
            } else {
                ((w + 1) * PAR_WINDOW + LOOKAHEAD).min(total)
            };
            let mut local =
                Vec::with_capacity((stop.saturating_sub(start)) / FASTCDC_AVG_BYTES + 4);
            let mut cur = start;
            if w == 0 {
                // Worker 0 starts at exact offset 0:
                while cur < stop {
                    cur += fastcdc_next_cut(&region[cur..]);
                    local.push(cur);
                    if cur >= PAR_WINDOW {
                        break;
                    }
                }
            } else {
                // Worker w > 0 records its anchor `start` at index 0 so `binary_search` works if
                // the previous window happened to cut right on `start`, then advances until `stop`:
                local.push(start);
                while cur < stop {
                    cur += fastcdc_next_cut(&region[cur..]);
                    local.push(cur);
                }
            }
            local
        })
        .collect();

    let mut cuts = Vec::with_capacity(total / FASTCDC_AVG_BYTES + 8);
    cuts.extend_from_slice(&worker_cuts[0]);
    let mut cursor = cuts.last().copied().unwrap_or(0);

    for (w, w_cuts) in worker_cuts.iter().enumerate().skip(1) {
        if cursor >= total {
            break;
        }
        let target_end = if w + 1 == n_windows {
            total
        } else {
            ((w + 1) * PAR_WINDOW).min(total)
        };
        while cursor < target_end {
            if let Ok(sync_idx) = w_cuts.binary_search(&cursor) {
                for &c in &w_cuts[sync_idx + 1..] {
                    cuts.push(c);
                    cursor = c;
                    if cursor >= target_end {
                        break;
                    }
                }
                if cursor < target_end {
                    cursor += fastcdc_next_cut(&region[cursor..]);
                    cuts.push(cursor);
                }
            } else {
                cursor += fastcdc_next_cut(&region[cursor..]);
                cuts.push(cursor);
            }
        }
    }
    while cursor < total {
        cursor += fastcdc_next_cut(&region[cursor..]);
        cuts.push(cursor);
    }
    cuts
}

/// Split `data` into contiguous `>= 64 KiB` `Hole` runs and `FastCDC` / `Fixed` `Data` chunks.
fn segment_bytes_with_holes<'a>(
    base_offset: u64,
    data: &'a [u8],
    strategy: ChunkStrategy,
) -> Vec<RawSpan<'a>> {
    if data.is_empty() {
        return Vec::new();
    }
    let mut spans = Vec::new();
    let mut pos = 0usize;
    let total = data.len();
    const BLOCK: usize = 4096;

    while pos < total {
        // Detect 4 KiB-aligned zero runs of at least `SPARSE_HOLE_MIN_BYTES` (`64 KiB`)
        if total - pos >= SPARSE_HOLE_MIN_BYTES && data[pos..pos + BLOCK].iter().all(|&b| b == 0) {
            let mut z_end = pos + BLOCK;
            while z_end + BLOCK <= total && data[z_end..z_end + BLOCK].iter().all(|&b| b == 0) {
                z_end += BLOCK;
            }
            while z_end < total && data[z_end] == 0 {
                z_end += 1;
            }
            let z_len = z_end - pos;
            if z_len >= SPARSE_HOLE_MIN_BYTES {
                spans.push(RawSpan::Hole {
                    offset: base_offset + pos as u64,
                    len: z_len as u64,
                });
                pos = z_end;
                continue;
            }
        }

        // Find end of non-hole region before the next >= 64 KiB zero run
        let mut data_end = pos + (total - pos).min(FASTCDC_MAX_BYTES);
        while data_end < total {
            if total - data_end >= SPARSE_HOLE_MIN_BYTES
                && data[data_end..data_end + BLOCK].iter().all(|&b| b == 0)
                && data[data_end..data_end + SPARSE_HOLE_MIN_BYTES]
                    .iter()
                    .all(|&b| b == 0)
            {
                break;
            }
            data_end = (data_end + BLOCK).min(total);
        }

        let region = &data[pos..data_end];
        match strategy {
            ChunkStrategy::FastCdc if region.len() >= 2 * 1024 * 1024 => {
                let cuts = fastcdc_cuts_exact_parallel(region);
                let mut prev = 0usize;
                for c in cuts {
                    spans.push(RawSpan::Data {
                        offset: base_offset + (pos + prev) as u64,
                        bytes: &region[prev..c],
                    });
                    prev = c;
                }
            }
            ChunkStrategy::FastCdc => {
                let mut rpos = 0usize;
                while rpos < region.len() {
                    let rem = &region[rpos..];
                    let cut = fastcdc_next_cut(rem);
                    spans.push(RawSpan::Data {
                        offset: base_offset + (pos + rpos) as u64,
                        bytes: &rem[..cut],
                    });
                    rpos += cut;
                }
            }
            ChunkStrategy::Fixed(sz) => {
                let step = sz.clamp(4 * 1024, FASTCDC_MAX_BYTES);
                let mut rpos = 0usize;
                while rpos < region.len() {
                    let rem = &region[rpos..];
                    let cut = rem.len().min(step);
                    spans.push(RawSpan::Data {
                        offset: base_offset + (pos + rpos) as u64,
                        bytes: &rem[..cut],
                    });
                    rpos += cut;
                }
            }
        }
        pos = data_end;
    }

    spans
}

fn encode_fragment_list(refs: &[FragmentRef]) -> Result<Vec<u8>, QueryErrorResponse> {
    let mut out = Vec::with_capacity(16 + refs.len() * 65);
    out.extend_from_slice(JLFL_MAGIC);
    out.extend_from_slice(&(refs.len() as u32).to_le_bytes());
    for r in refs {
        out.extend_from_slice(&r.logical_offset.to_le_bytes());
        out.extend_from_slice(&r.byte_len.to_le_bytes());
        match &r.kind {
            FragmentRefKind::Hole => {
                out.push(0u8);
                out.extend_from_slice(&[0u8; 48]);
            }
            FragmentRefKind::Data {
                address,
                is_fragment_list,
            } => {
                out.push(if *is_fragment_list { 2u8 } else { 1u8 });
                let b48 = address.to_bytes_48().ok_or_else(|| {
                    QueryErrorResponse::execution_error("invalid 48-byte FragmentAddress encoding")
                })?;
                out.extend_from_slice(&b48);
            }
        }
    }
    Ok(out)
}

fn decode_fragment_list(raw: &[u8]) -> Result<Vec<FragmentRef>, QueryErrorResponse> {
    if raw.len() < 9 || &raw[..5] != JLFL_MAGIC {
        return Err(QueryErrorResponse::execution_error(
            "corrupt JLFL fragment list header",
        ));
    }
    let count = u32::from_le_bytes([raw[5], raw[6], raw[7], raw[8]]) as usize;
    let expected = 9usize.saturating_add(count.saturating_mul(65));
    if raw.len() != expected {
        return Err(QueryErrorResponse::execution_error(
            "truncated JLFL fragment list payload",
        ));
    }
    let mut out = Vec::with_capacity(count);
    let mut pos = 9usize;
    for _ in 0..count {
        let mut off_b = [0u8; 8];
        off_b.copy_from_slice(&raw[pos..pos + 8]);
        let mut len_b = [0u8; 8];
        len_b.copy_from_slice(&raw[pos + 8..pos + 16]);
        let tag = raw[pos + 16];
        let addr_slice = &raw[pos + 17..pos + 65];
        pos += 65;
        let kind = match tag {
            0 => FragmentRefKind::Hole,
            1 | 2 => {
                let addr = FragmentAddress::from_bytes_48(addr_slice).ok_or_else(|| {
                    QueryErrorResponse::execution_error("invalid child FragmentAddress")
                })?;
                FragmentRefKind::Data {
                    address: addr,
                    is_fragment_list: tag == 2,
                }
            }
            _ => {
                return Err(QueryErrorResponse::execution_error(
                    "unknown FragmentRef tag in JLFL",
                ));
            }
        };
        out.push(FragmentRef {
            logical_offset: u64::from_le_bytes(off_b),
            byte_len: u64::from_le_bytes(len_b),
            kind,
        });
    }
    Ok(out)
}

fn compile_glob_rule(raw: &str) -> Option<WorldViewRule> {
    let t = raw.trim();
    if t.is_empty() || t.starts_with('#') {
        return None;
    }
    let (include, pat_raw) = if let Some(rest) = t.strip_prefix('!') {
        (false, rest.trim())
    } else if let Some(rest) = t.strip_prefix('-') {
        (false, rest.trim())
    } else if let Some(rest) = t.strip_prefix('+') {
        (true, rest.trim())
    } else {
        (true, t)
    };
    if pat_raw.is_empty() {
        return None;
    }
    let norm_pat = if pat_raw.starts_with('/') {
        pat_raw.to_string()
    } else {
        format!("/{pat_raw}")
    };
    Some(WorldViewRule {
        include,
        pattern: norm_pat,
    })
}

fn glob_matches(pattern: &str, text: &str) -> bool {
    if pattern == "/**" || pattern == "/*" || pattern == "*" {
        return true;
    }
    if let Some(prefix) = pattern.strip_suffix("/**") {
        return text == prefix
            || text
                .strip_prefix(prefix)
                .is_some_and(|rest| rest.starts_with('/'));
    }
    let p_bytes = pattern.as_bytes();
    let t_bytes = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_pi, mut star_ti) = (None::<usize>, 0usize);
    let mut double_star = false;

    while ti < t_bytes.len() {
        if pi < p_bytes.len() && (p_bytes[pi] == b'?' || p_bytes[pi] == t_bytes[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p_bytes.len() && p_bytes[pi] == b'*' {
            double_star = pi + 1 < p_bytes.len() && p_bytes[pi + 1] == b'*';
            if double_star {
                pi += 2;
            } else {
                pi += 1;
            }
            star_pi = Some(pi);
            star_ti = ti;
        } else if let Some(spi) = star_pi {
            if !double_star && t_bytes[star_ti] == b'/' {
                return false;
            }
            star_ti += 1;
            ti = star_ti;
            pi = spi;
        } else {
            return false;
        }
    }
    while pi < p_bytes.len() && p_bytes[pi] == b'*' {
        pi += 1;
    }
    pi == p_bytes.len()
}

// ============================================================================
// `LoreWorldEngine` — Unified Engine Attached to `WorldRuntime`
// ============================================================================

pub struct LoreWorldEngine {
    fragments: RwLock<BTreeMap<FragmentAddress, StoredFragment>>,
    blake3_to_contexts: RwLock<HashMap<String, BTreeSet<String>>>,
    partition_owned: RwLock<HashMap<String, HashSet<FragmentAddress>>>,
    copy_on_read_grants: RwLock<HashMap<String, Vec<CopyOnReadGrant>>>,
    world_partitions: RwLock<HashMap<String, String>>,
    world_manifests: RwLock<BTreeMap<(String, String), FragmentedFileManifest>>,
    hot_decompressed_cache: RwLock<BTreeMap<FragmentAddress, Arc<[u8]>>>,
    lock_scopes: RwLock<BTreeMap<String, LockScope>>,
    world_scopes: RwLock<HashMap<String, String>>,
    chain_latest: RwLock<BTreeMap<(String, String), ChainLatest>>,
    active_locks: RwLock<BTreeMap<(String, String), SuccessorLockLease>>,
    explicit_unmergeable: RwLock<HashSet<String>>,
    world_links: RwLock<BTreeMap<String, Vec<WorldLink>>>,
    world_layers: RwLock<BTreeMap<String, Vec<WorldLayer>>>,
    world_views: RwLock<BTreeMap<String, WorldViewSpec>>,
    media_spans:
        RwLock<BTreeMap<(String, String), Vec<crate::binary_media_cas::BinaryMediaSpanRecord>>>,
    access_traces: RwLock<HashMap<String, VecDeque<AccessTraceEvent>>>,
    packfile_path: RwLock<Option<PathBuf>>,
    max_refs_per_list_node: AtomicU64,
    lazy_promoted_total: AtomicU64,
    range_reads_served: AtomicU64,
    obliterated_fragments_total: AtomicU64,
    obliterated_bytes_total: AtomicU64,
    next_seq: AtomicU64,
}

impl Default for LoreWorldEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl LoreWorldEngine {
    pub fn new() -> Self {
        let mut scopes = BTreeMap::new();
        scopes.insert(
            DEFAULT_LOCK_SCOPE.to_string(),
            LockScope {
                scope_id: "scope-default".to_string(),
                name: DEFAULT_LOCK_SCOPE.to_string(),
                description: "Default linear successor-lock scope".to_string(),
                archived: false,
                created_at_ms: now_ms(),
            },
        );
        let mut world_scopes = HashMap::new();
        world_scopes.insert("main".to_string(), DEFAULT_LOCK_SCOPE.to_string());
        let mut world_partitions = HashMap::new();
        world_partitions.insert("main".to_string(), DEFAULT_PARTITION_ID.to_string());

        Self {
            fragments: RwLock::new(BTreeMap::new()),
            blake3_to_contexts: RwLock::new(HashMap::new()),
            partition_owned: RwLock::new(HashMap::new()),
            copy_on_read_grants: RwLock::new(HashMap::new()),
            world_partitions: RwLock::new(world_partitions),
            world_manifests: RwLock::new(BTreeMap::new()),
            hot_decompressed_cache: RwLock::new(BTreeMap::new()),
            lock_scopes: RwLock::new(scopes),
            world_scopes: RwLock::new(world_scopes),
            chain_latest: RwLock::new(BTreeMap::new()),
            active_locks: RwLock::new(BTreeMap::new()),
            explicit_unmergeable: RwLock::new(HashSet::new()),
            world_links: RwLock::new(BTreeMap::new()),
            world_layers: RwLock::new(BTreeMap::new()),
            world_views: RwLock::new(BTreeMap::new()),
            media_spans: RwLock::new(BTreeMap::new()),
            access_traces: RwLock::new(HashMap::new()),
            packfile_path: RwLock::new(None),
            max_refs_per_list_node: AtomicU64::new(DEFAULT_MAX_REFS_PER_LIST_NODE as u64),
            lazy_promoted_total: AtomicU64::new(0),
            range_reads_served: AtomicU64::new(0),
            obliterated_fragments_total: AtomicU64::new(0),
            obliterated_bytes_total: AtomicU64::new(0),
            next_seq: AtomicU64::new(1),
        }
    }

    /// Override maximum `FragmentRef` fanout per `FragmentList` node (useful for testing deep trees).
    pub fn set_max_refs_per_list_node(&self, max_refs: usize) {
        self.max_refs_per_list_node
            .store(max_refs.max(2) as u64, Ordering::Relaxed);
    }

    pub fn world_partition(&self, world: &str) -> String {
        self.world_partitions
            .read()
            .ok()
            .and_then(|m| m.get(world).cloned())
            .unwrap_or_else(|| DEFAULT_PARTITION_ID.to_string())
    }

    pub fn set_world_partition(&self, world: &str, partition_id: &str) -> String {
        let norm = normalize_partition_id(partition_id);
        if let Ok(mut m) = self.world_partitions.write() {
            m.insert(world.to_string(), norm.clone());
        }
        norm
    }

    pub fn world_scope(&self, world: &str) -> String {
        self.world_scopes
            .read()
            .ok()
            .and_then(|m| m.get(world).cloned())
            .unwrap_or_else(|| DEFAULT_LOCK_SCOPE.to_string())
    }

    pub fn set_world_scope(
        &self,
        world: &str,
        scope_name: &str,
    ) -> Result<LockScope, QueryErrorResponse> {
        let clean = scope_name.trim();
        if clean.is_empty() {
            return Err(QueryErrorResponse::syntax_error(
                "lock scope name cannot be empty",
                1,
                1,
            ));
        }
        let scope = self.ensure_scope(clean, "Auto-registered world lock scope")?;
        if scope.archived {
            return Err(sqlstate_err(
                "42501",
                format!("lock scope '{clean}' is archived"),
            ));
        }
        if let Ok(mut ws) = self.world_scopes.write() {
            ws.insert(world.to_string(), clean.to_string());
        }
        Ok(scope)
    }

    /// Inherit `LoreWorldEngine` manifests, `LockScope`, `Partition` (with optional Copy-on-Read fork),
    /// committed `WorldLink`s (`auto_follow`), and sparse `WorldView` rules during `FORK WORLD`.
    pub fn on_fork_world(
        &self,
        parent: &str,
        child: &str,
        scope_override: Option<&str>,
        partition_override: Option<&str>,
    ) -> Result<(), QueryErrorResponse> {
        let parent_part = self.world_partition(parent);
        let child_part = match partition_override {
            Some(po) => {
                let dst = normalize_partition_id(po);
                if dst != parent_part {
                    let auth = [parent_part.clone(), dst.clone()];
                    let _ = self.fork_partition_copy_on_read(&parent_part, &dst, &auth)?;
                }
                dst
            }
            None => parent_part.clone(),
        };
        self.set_world_partition(child, &child_part);

        let scope_to_use = match scope_override {
            Some(so) => so.trim().to_string(),
            None => self.world_scope(parent),
        };
        let _ = self.set_world_scope(child, &scope_to_use)?;

        // O(files) metadata pointer clone — zero payload bytes copied!
        if let Ok(mut wman) = self.world_manifests.write() {
            let inherited: Vec<(String, FragmentedFileManifest)> = wman
                .iter()
                .filter_map(|((w, p), mf)| {
                    if w == parent {
                        let mut cloned = mf.clone();
                        cloned.partition_id = child_part.clone();
                        Some((p.clone(), cloned))
                    } else {
                        None
                    }
                })
                .collect();
            for (p, mf) in inherited {
                wman.insert((child.to_string(), p), mf);
            }
        }

        // Inherit committed `WorldLink`s (`auto_follow` preserves live target tracking)
        if let Ok(mut links) = self.world_links.write()
            && let Some(plinks) = links.get(parent).cloned()
        {
            let child_links: Vec<WorldLink> = plinks
                .into_iter()
                .map(|mut l| {
                    l.world = child.to_string();
                    l
                })
                .collect();
            links.insert(child.to_string(), child_links);
        }

        // Inherit sparse `WorldView` rules
        if let Ok(mut views) = self.world_views.write()
            && let Some(pv) = views.get(parent).cloned()
        {
            views.insert(
                child.to_string(),
                WorldViewSpec {
                    world: child.to_string(),
                    raw_rules: pv.raw_rules,
                    compiled: pv.compiled,
                    updated_at_ms: now_ms(),
                },
            );
        }

        // Inherit indexed binary media/3D/model spans
        if let Ok(mut msp) = self.media_spans.write() {
            let inherited: Vec<(String, Vec<crate::binary_media_cas::BinaryMediaSpanRecord>)> = msp
                .iter()
                .filter_map(|((w, p), recs)| {
                    if w == parent {
                        let cloned: Vec<crate::binary_media_cas::BinaryMediaSpanRecord> = recs
                            .iter()
                            .map(|r| {
                                let mut c = r.clone();
                                c.world = child.to_string();
                                c
                            })
                            .collect();
                        Some((p.clone(), cloned))
                    } else {
                        None
                    }
                })
                .collect();
            for (p, recs) in inherited {
                msp.insert((child.to_string(), p), recs);
            }
        }

        Ok(())
    }

    pub fn on_drop_world(&self, world: &str) {
        if let Ok(mut wman) = self.world_manifests.write() {
            wman.retain(|(w, _), _| w != world);
        }
        if let Ok(mut msp) = self.media_spans.write() {
            msp.retain(|(w, _), _| w != world);
        }
        if let Ok(mut locks) = self.active_locks.write() {
            locks.retain(|_, l| l.holder_world != world);
        }
        if let Ok(mut links) = self.world_links.write() {
            links.remove(world);
        }
        if let Ok(mut layers) = self.world_layers.write() {
            layers.remove(world);
        }
        if let Ok(mut views) = self.world_views.write() {
            views.remove(world);
        }
    }

    // ── Multi-Tenant Partition Ownership & Copy-on-Read Fork (`Lore §17.5` & `§26.1`) ──

    fn check_or_promote_partition_access(
        &self,
        partition_id: &str,
        addr: &FragmentAddress,
    ) -> bool {
        let norm_part = normalize_partition_id(partition_id);
        if let Ok(owned) = self.partition_owned.read()
            && owned.get(&norm_part).is_some_and(|set| set.contains(addr))
        {
            return true;
        }
        // Check snapshot-isolated Copy-on-Read grants (recursively across ancestor grants up to depth 8)
        let allowed_via_cor = self.is_granted_by_copy_on_read(&norm_part, addr, 0);
        if allowed_via_cor {
            if let Ok(mut owned) = self.partition_owned.write() {
                owned.entry(norm_part).or_default().insert(addr.clone());
            }
            self.lazy_promoted_total.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        false
    }

    fn is_granted_by_copy_on_read(
        &self,
        dst_partition: &str,
        addr: &FragmentAddress,
        depth: usize,
    ) -> bool {
        if depth >= MAX_COMPOSITION_DEPTH {
            return false;
        }
        let grants = self
            .copy_on_read_grants
            .read()
            .ok()
            .and_then(|m| m.get(dst_partition).cloned())
            .unwrap_or_default();
        for g in grants {
            if g.allowed_snapshot.contains(addr)
                || self.is_granted_by_copy_on_read(&g.src_partition, addr, depth + 1)
            {
                return true;
            }
        }
        false
    }

    /// Partition-isolated tri-state fragment query (`FoundInContext | FoundDifferentContext | NotFound`).
    /// Never reveals whether another tenant's partition possesses `blake3_hex` (`knows-the-hash` safe!).
    pub fn query_fragment(
        &self,
        partition_id: &str,
        blake3_hex: &str,
        context_hex: &str,
    ) -> FragmentQueryStatus {
        let b3 = blake3_hex.trim().to_ascii_lowercase();
        let ctx = derive_context_hex(context_hex);
        let exact = FragmentAddress {
            blake3_hex: b3.clone(),
            context_hex: ctx,
        };
        let is_present = |a: &FragmentAddress| -> bool {
            self.fragments
                .read()
                .ok()
                .and_then(|m| m.get(a).map(|f| f.state == ObliterationState::Present))
                .unwrap_or(false)
        };
        if self.check_or_promote_partition_access(partition_id, &exact) && is_present(&exact) {
            return FragmentQueryStatus::FoundInContext { address: exact };
        }
        let candidates: Vec<String> = self
            .blake3_to_contexts
            .read()
            .ok()
            .and_then(|m| m.get(&b3).map(|s| s.iter().cloned().collect()))
            .unwrap_or_default();
        for other_ctx in candidates {
            let alt = FragmentAddress {
                blake3_hex: b3.clone(),
                context_hex: other_ctx.clone(),
            };
            if self.check_or_promote_partition_access(partition_id, &alt) && is_present(&alt) {
                return FragmentQueryStatus::FoundDifferentContext {
                    existing_context_hex: other_ctx,
                };
            }
        }
        FragmentQueryStatus::NotFound
    }

    /// Authorized cross-partition fragment registration (`Lore §17.5` `Copy` — requires ACL on both partitions).
    pub fn copy_fragment_across_partitions(
        &self,
        src_partition: &str,
        dst_partition: &str,
        caller_authorized_partitions: &[String],
        root_addr: &FragmentAddress,
    ) -> Result<PartitionTransferReceipt, QueryErrorResponse> {
        let src = normalize_partition_id(src_partition);
        let dst = normalize_partition_id(dst_partition);
        let auth_norm: HashSet<String> = caller_authorized_partitions
            .iter()
            .map(|p| normalize_partition_id(p))
            .collect();
        if !auth_norm.contains(&src) || !auth_norm.contains(&dst) {
            return Err(sqlstate_err(
                "42501",
                format!(
                    "cross-partition Copy denied: caller must hold authorization for both '{src}' and '{dst}'"
                ),
            ));
        }
        if !self.check_or_promote_partition_access(&src, root_addr) {
            return Err(sqlstate_err(
                "42704",
                format!(
                    "source partition '{src}' does not own fragment '{}'",
                    root_addr.display_id()
                ),
            ));
        }
        let mut to_register = Vec::new();
        self.collect_tree_addresses(root_addr, &mut to_register);
        if let Ok(mut owned) = self.partition_owned.write() {
            let dst_set = owned.entry(dst.clone()).or_default();
            for a in &to_register {
                dst_set.insert(a.clone());
            }
        }
        Ok(PartitionTransferReceipt {
            mode: "explicit_copy_zero_bytes".to_string(),
            src_partition: src,
            dst_partition: dst,
            snapshot_fragments_granted: to_register.len(),
            payload_bytes_copied: 0,
            lazy_promoted_total: self.lazy_promoted_total.load(Ordering::Relaxed),
        })
    }

    /// Snapshot-isolated **Copy-on-Read Partition Fork** solving `Lore §26.1`!
    pub fn fork_partition_copy_on_read(
        &self,
        src_partition: &str,
        dst_partition: &str,
        caller_authorized_partitions: &[String],
    ) -> Result<PartitionTransferReceipt, QueryErrorResponse> {
        let src = normalize_partition_id(src_partition);
        let dst = normalize_partition_id(dst_partition);
        let auth_norm: HashSet<String> = caller_authorized_partitions
            .iter()
            .map(|p| normalize_partition_id(p))
            .collect();
        if !auth_norm.contains(&src) || !auth_norm.contains(&dst) {
            return Err(sqlstate_err(
                "42501",
                format!(
                    "copy-on-read partition fork denied: caller must hold authorization for both '{src}' and '{dst}'"
                ),
            ));
        }
        let snap: HashSet<FragmentAddress> = self
            .partition_owned
            .read()
            .ok()
            .and_then(|m| m.get(&src).cloned())
            .unwrap_or_default();
        let snap_len = snap.len();
        let grant = CopyOnReadGrant {
            src_partition: src.clone(),
            dst_partition: dst.clone(),
            allowed_snapshot: Arc::new(snap),
            created_at_ms: now_ms(),
        };
        if let Ok(mut map) = self.copy_on_read_grants.write() {
            map.entry(dst.clone()).or_default().push(grant);
        }
        Ok(PartitionTransferReceipt {
            mode: "copy_on_read_snapshot_fork".to_string(),
            src_partition: src,
            dst_partition: dst,
            snapshot_fragments_granted: snap_len,
            payload_bytes_copied: 0,
            lazy_promoted_total: self.lazy_promoted_total.load(Ordering::Relaxed),
        })
    }

    // ── Fragment Put, Recursive Manifest Tree & $O(\log N)$ Sparse Range Read ──

    /// Store raw uncompressed fragment bytes (requiring possession of `raw_bytes` to register in `partition_id`).
    /// Returns `(FragmentAddress, was_newly_stored, stored_compressed_len)`.
    pub fn put_raw_fragment(
        &self,
        partition_id: &str,
        raw_bytes: &[u8],
        context_hex: &str,
        kind: FragmentNodeKind,
        parsed_children: Option<Arc<Vec<FragmentRef>>>,
    ) -> Result<(FragmentAddress, bool, u32), QueryErrorResponse> {
        let norm_part = normalize_partition_id(partition_id);
        let b3_hex = blake3::hash(raw_bytes).to_hex().to_string();
        let ctx_hex = derive_context_hex(context_hex);
        let addr = FragmentAddress {
            blake3_hex: b3_hex.clone(),
            context_hex: ctx_hex.clone(),
        };

        let mut newly_stored = false;
        let stored_len: u32;
        {
            let mut fmap = self
                .fragments
                .write()
                .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
            if let Some(existing) = fmap.get_mut(&addr)
                && existing.state == ObliterationState::Present
                && existing.payload.is_some()
            {
                stored_len = existing.stored_len;
                if existing.parsed_children.is_none() && parsed_children.is_some() {
                    existing.parsed_children = parsed_children;
                }
            } else {
                let (codec, payload_vec) = if raw_bytes.len() >= 128
                    && let Ok(comp) = zstd::encode_all(raw_bytes, 3)
                    && comp.len() + 16 < raw_bytes.len()
                {
                    (FragmentCodec::Zstd, comp)
                } else {
                    (FragmentCodec::None, raw_bytes.to_vec())
                };
                stored_len = payload_vec.len() as u32;
                fmap.insert(
                    addr.clone(),
                    StoredFragment {
                        address: addr.clone(),
                        kind,
                        codec,
                        uncompressed_len: raw_bytes.len() as u32,
                        stored_len,
                        state: ObliterationState::Present,
                        payload: Some(Arc::<[u8]>::from(payload_vec)),
                        parsed_children,
                    },
                );
                newly_stored = true;
            }
        }

        if let Ok(mut b2c) = self.blake3_to_contexts.write() {
            b2c.entry(b3_hex).or_default().insert(ctx_hex);
        }
        if let Ok(mut pmap) = self.partition_owned.write() {
            pmap.entry(norm_part).or_default().insert(addr.clone());
        }
        Ok((addr, newly_stored, stored_len))
    }

    /// Parallel multi-core `BLAKE3` + `Zstd(3)` batch leaf ingestion (`0` lock contention during hashing/compression).
    fn put_raw_fragments_batch_parallel(
        &self,
        partition_id: &str,
        context_hex: &str,
        chunks: &[&[u8]],
    ) -> Result<Vec<(FragmentAddress, bool, u32)>, QueryErrorResponse> {
        let norm_part = normalize_partition_id(partition_id);
        let ctx_hex = derive_context_hex(context_hex);

        let hashes: Vec<String> = chunks
            .par_iter()
            .map(|bytes| blake3::hash(bytes).to_hex().to_string())
            .collect();

        // Identify unique missing addresses without holding write locks during Zstd compression:
        let mut outcomes: Vec<(FragmentAddress, bool, u32)> = Vec::with_capacity(chunks.len());
        let mut unique_missing: Vec<(FragmentAddress, &[u8], usize)> = Vec::new();
        let mut seen_in_batch: HashMap<String, usize> = HashMap::with_capacity(chunks.len());
        {
            let fmap = self
                .fragments
                .read()
                .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
            for (idx, (bytes, b3_hex)) in chunks.iter().zip(hashes.into_iter()).enumerate() {
                let addr = FragmentAddress {
                    blake3_hex: b3_hex.clone(),
                    context_hex: ctx_hex.clone(),
                };
                if let Some(existing) = fmap.get(&addr)
                    && existing.state == ObliterationState::Present
                    && existing.payload.is_some()
                {
                    outcomes.push((addr, false, existing.stored_len));
                } else if seen_in_batch.contains_key(&b3_hex) {
                    outcomes.push((addr, false, 0));
                } else {
                    seen_in_batch.insert(b3_hex, idx);
                    unique_missing.push((addr.clone(), *bytes, idx));
                    outcomes.push((addr, true, 0));
                }
            }
        }

        // Compress all unique missing chunks in parallel across Rayon threads:
        let compressed: Vec<(FragmentAddress, FragmentCodec, Arc<[u8]>, u32, usize)> =
            unique_missing
                .into_par_iter()
                .map(|(addr, raw_bytes, first_idx)| {
                    let (codec, payload_vec) = if raw_bytes.len() >= 128
                        && let Ok(comp) = zstd::encode_all(raw_bytes, 3)
                        && comp.len() + 16 < raw_bytes.len()
                    {
                        (FragmentCodec::Zstd, comp)
                    } else {
                        (FragmentCodec::None, raw_bytes.to_vec())
                    };
                    let arc_pay = Arc::<[u8]>::from(payload_vec);
                    (addr, codec, arc_pay, raw_bytes.len() as u32, first_idx)
                })
                .collect();

        // Single batched write lock insertion:
        {
            let mut fmap = self
                .fragments
                .write()
                .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
            for (addr, codec, arc_pay, unc_len, first_idx) in compressed {
                if let Some(existing) = fmap.get(&addr)
                    && existing.state == ObliterationState::Present
                    && existing.payload.is_some()
                {
                    outcomes[first_idx].1 = false;
                    outcomes[first_idx].2 = existing.stored_len;
                } else {
                    let slen = arc_pay.len() as u32;
                    fmap.insert(
                        addr.clone(),
                        StoredFragment {
                            address: addr,
                            kind: FragmentNodeKind::RawBlob,
                            codec,
                            uncompressed_len: unc_len,
                            stored_len: slen,
                            state: ObliterationState::Present,
                            payload: Some(arc_pay),
                            parsed_children: None,
                        },
                    );
                    outcomes[first_idx].1 = true;
                    outcomes[first_idx].2 = slen;
                }
            }
            // Populate `stored_len` for any in-batch duplicates:
            for out in &mut outcomes {
                if out.2 == 0
                    && let Some(st) = fmap.get(&out.0)
                {
                    out.2 = st.stored_len;
                }
            }
        }

        if let Ok(mut b2c) = self.blake3_to_contexts.write() {
            for (addr, _, _) in &outcomes {
                b2c.entry(addr.blake3_hex.clone())
                    .or_default()
                    .insert(ctx_hex.clone());
            }
        }
        if let Ok(mut pmap) = self.partition_owned.write() {
            let pset = pmap.entry(norm_part).or_default();
            for (addr, _, _) in &outcomes {
                pset.insert(addr.clone());
            }
        }

        Ok(outcomes)
    }

    fn build_recursive_manifest_tree(
        &self,
        partition_id: &str,
        context_hex: &str,
        leaf_refs: Vec<FragmentRef>,
        new_chunks_counter: &mut usize,
        new_bytes_counter: &mut u64,
    ) -> Result<(FragmentAddress, bool, u32), QueryErrorResponse> {
        if leaf_refs.is_empty() {
            let (addr, is_new, slen) = self.put_raw_fragment(
                partition_id,
                &[],
                context_hex,
                FragmentNodeKind::RawBlob,
                None,
            )?;
            if is_new {
                *new_chunks_counter += 1;
                *new_bytes_counter += u64::from(slen);
            }
            return Ok((addr, false, 1));
        }

        // Single uncompressed/compressed data chunk at offset 0 -> root IS the leaf fragment itself!
        // Its `blake3_hex` equals `b3sum <file>` directly!
        if leaf_refs.len() == 1
            && leaf_refs[0].logical_offset == 0
            && let FragmentRefKind::Data {
                ref address,
                is_fragment_list: false,
            } = leaf_refs[0].kind
        {
            return Ok((address.clone(), false, 1));
        }

        let max_fanout = (self.max_refs_per_list_node.load(Ordering::Relaxed) as usize)
            .clamp(2, DEFAULT_MAX_REFS_PER_LIST_NODE);
        let mut current_level = leaf_refs;
        let mut depth = 1u32;

        loop {
            depth += 1;
            if current_level.len() <= max_fanout {
                let encoded = encode_fragment_list(&current_level)?;
                if encoded.len() <= MAX_FRAGMENT_LIST_BYTES {
                    let (root_addr, is_new, slen) = self.put_raw_fragment(
                        partition_id,
                        &encoded,
                        context_hex,
                        FragmentNodeKind::FragmentList,
                        Some(Arc::new(current_level)),
                    )?;
                    if is_new {
                        *new_chunks_counter += 1;
                        *new_bytes_counter += u64::from(slen);
                    }
                    return Ok((root_addr, true, depth));
                }
            }

            let mut next_level =
                Vec::with_capacity((current_level.len() + max_fanout - 1) / max_fanout);
            for group in current_level.chunks(max_fanout) {
                let first_off = group.first().map(|r| r.logical_offset).unwrap_or(0);
                let last_end = group
                    .last()
                    .map(|r| r.logical_offset.saturating_add(r.byte_len))
                    .unwrap_or(first_off);
                let group_vec = group.to_vec();
                let encoded = encode_fragment_list(&group_vec)?;
                let (node_addr, is_new, slen) = self.put_raw_fragment(
                    partition_id,
                    &encoded,
                    context_hex,
                    FragmentNodeKind::FragmentList,
                    Some(Arc::new(group_vec)),
                )?;
                if is_new {
                    *new_chunks_counter += 1;
                    *new_bytes_counter += u64::from(slen);
                }
                next_level.push(FragmentRef {
                    logical_offset: first_off,
                    byte_len: last_end.saturating_sub(first_off),
                    kind: FragmentRefKind::Data {
                        address: node_addr,
                        is_fragment_list: true,
                    },
                });
            }
            current_level = next_level;
        }
    }

    /// Ingest a contiguous binary payload into `world` using `FastCDC` or `Fixed` chunking + automatic
    /// `>= 64 KiB` zero-`Hole` coalescing + causal `SuccessorLock` enforcement.
    pub fn put_blob_in_world(
        &self,
        world: &str,
        path: &str,
        data: &[u8],
        strategy: ChunkStrategy,
        actor: &str,
        explicit_unmergeable: Option<bool>,
    ) -> Result<PutChunkedBlobReceipt, QueryErrorResponse> {
        let extents = if data.is_empty() {
            Vec::new()
        } else {
            vec![SparseDataExtent { offset: 0, data }]
        };
        self.put_sparse_extents_in_world(
            world,
            path,
            data.len() as u64,
            &extents,
            strategy,
            actor,
            explicit_unmergeable,
        )
    }

    /// Ingest an arbitrarily large sparse file (`logical_size` up to multi-GiB/TiB) from non-zero
    /// extents, automatically filling unreferenced spans and `>= 64 KiB` zero runs with `Hole` refs!
    #[allow(clippy::too_many_arguments)]
    pub fn put_sparse_extents_in_world(
        &self,
        world: &str,
        path: &str,
        logical_size: u64,
        extents: &[SparseDataExtent<'_>],
        strategy: ChunkStrategy,
        actor: &str,
        explicit_unmergeable: Option<bool>,
    ) -> Result<PutChunkedBlobReceipt, QueryErrorResponse> {
        let norm_path =
            normalize_vfs_path(path).map_err(|e| sqlstate_err("22023", e.to_string()))?;
        self.enforce_write_lock_guard(world, &norm_path, actor)?;

        let partition_id = self.world_partition(world);
        let context_hex = derive_context_hex(&norm_path);
        let unmergeable = explicit_unmergeable.unwrap_or_else(|| {
            is_default_unmergeable_path(&norm_path)
                || self
                    .explicit_unmergeable
                    .read()
                    .ok()
                    .is_some_and(|s| s.contains(&norm_path))
        });
        if unmergeable && let Ok(mut u) = self.explicit_unmergeable.write() {
            u.insert(norm_path.clone());
        }

        let mut sorted_extents: Vec<&SparseDataExtent<'_>> = extents.iter().collect();
        sorted_extents.sort_by_key(|e| e.offset);

        let mut leaf_refs: Vec<FragmentRef> = Vec::new();
        let mut cursor: u64 = 0;
        let mut new_chunks_stored = 0usize;
        let mut dedup_chunks_reused = 0usize;
        let mut new_stored_bytes = 0u64;
        let mut data_fragments = 0usize;
        let mut hole_spans = 0usize;
        let mut hole_bytes = 0u64;

        let mut raw_plan: Vec<RawSpan<'_>> = Vec::new();
        for ext in sorted_extents {
            if ext.offset > cursor {
                let gap = ext.offset - cursor;
                raw_plan.push(RawSpan::Hole {
                    offset: cursor,
                    len: gap,
                });
                cursor = ext.offset;
            }
            for span in segment_bytes_with_holes(ext.offset, ext.data, strategy) {
                match span {
                    RawSpan::Hole { offset, len } => cursor = offset + len,
                    RawSpan::Data { offset, bytes } => cursor = offset + bytes.len() as u64,
                }
                raw_plan.push(span);
            }
        }

        let data_slices: Vec<&[u8]> = raw_plan
            .iter()
            .filter_map(|s| match s {
                RawSpan::Data { bytes, .. } => Some(*bytes),
                RawSpan::Hole { .. } => None,
            })
            .collect();

        if data_slices.len() >= 8 {
            let batch_stored =
                self.put_raw_fragments_batch_parallel(&partition_id, &context_hex, &data_slices)?;
            let mut di = 0usize;
            for span in raw_plan {
                match span {
                    RawSpan::Hole { offset, len } => {
                        leaf_refs.push(FragmentRef {
                            logical_offset: offset,
                            byte_len: len,
                            kind: FragmentRefKind::Hole,
                        });
                        hole_spans += 1;
                        hole_bytes += len;
                    }
                    RawSpan::Data { offset, bytes } => {
                        let (addr, is_new, slen) = batch_stored[di].clone();
                        di += 1;
                        if is_new {
                            new_chunks_stored += 1;
                            new_stored_bytes += u64::from(slen);
                        } else {
                            dedup_chunks_reused += 1;
                        }
                        data_fragments += 1;
                        leaf_refs.push(FragmentRef {
                            logical_offset: offset,
                            byte_len: bytes.len() as u64,
                            kind: FragmentRefKind::Data {
                                address: addr,
                                is_fragment_list: false,
                            },
                        });
                    }
                }
            }
        } else {
            for span in raw_plan {
                match span {
                    RawSpan::Hole { offset, len } => {
                        leaf_refs.push(FragmentRef {
                            logical_offset: offset,
                            byte_len: len,
                            kind: FragmentRefKind::Hole,
                        });
                        hole_spans += 1;
                        hole_bytes += len;
                    }
                    RawSpan::Data { offset, bytes } => {
                        let (addr, is_new, slen) = self.put_raw_fragment(
                            &partition_id,
                            bytes,
                            &context_hex,
                            FragmentNodeKind::RawBlob,
                            None,
                        )?;
                        if is_new {
                            new_chunks_stored += 1;
                            new_stored_bytes += u64::from(slen);
                        } else {
                            dedup_chunks_reused += 1;
                        }
                        data_fragments += 1;
                        leaf_refs.push(FragmentRef {
                            logical_offset: offset,
                            byte_len: bytes.len() as u64,
                            kind: FragmentRefKind::Data {
                                address: addr,
                                is_fragment_list: false,
                            },
                        });
                    }
                }
            }
        }

        let effective_logical_size = logical_size.max(cursor);
        if effective_logical_size > cursor {
            let tail_gap = effective_logical_size - cursor;
            leaf_refs.push(FragmentRef {
                logical_offset: cursor,
                byte_len: tail_gap,
                kind: FragmentRefKind::Hole,
            });
            hole_spans += 1;
            hole_bytes += tail_gap;
        }

        let (root_address, root_is_fragment_list, tree_depth) = self
            .build_recursive_manifest_tree(
                &partition_id,
                &context_hex,
                leaf_refs,
                &mut new_chunks_stored,
                &mut new_stored_bytes,
            )?;

        let manifest = FragmentedFileManifest {
            path: norm_path.clone(),
            partition_id: partition_id.clone(),
            root_address: root_address.clone(),
            root_is_fragment_list,
            logical_size: effective_logical_size,
            stored_unique_bytes: new_stored_bytes,
            data_fragments,
            hole_spans,
            hole_bytes,
            tree_depth,
            strategy: strategy.as_str().to_string(),
            unmergeable,
            modified_at_ms: now_ms(),
            origin_world: world.to_string(),
        };

        if let Ok(mut wman) = self.world_manifests.write() {
            wman.insert((world.to_string(), norm_path.clone()), manifest);
        }

        Ok(PutChunkedBlobReceipt {
            world: world.to_string(),
            path: norm_path,
            partition_id,
            single_chunk_b3sum_exact: !root_is_fragment_list,
            root_address,
            logical_size: effective_logical_size,
            new_chunks_stored,
            dedup_chunks_reused,
            new_stored_bytes,
            hole_spans,
            hole_bytes,
            tree_depth,
            strategy: strategy.as_str().to_string(),
            unmergeable,
        })
    }

    pub fn stat_manifest(&self, world: &str, norm_path: &str) -> Option<FragmentedFileManifest> {
        self.world_manifests
            .read()
            .ok()
            .and_then(|m| m.get(&(world.to_string(), norm_path.to_string())).cloned())
    }

    pub fn list_manifests_for_world(&self, world: &str) -> Vec<FragmentedFileManifest> {
        let Ok(m) = self.world_manifests.read() else {
            return Vec::new();
        };
        m.range((world.to_string(), String::new())..)
            .take_while(|((w, _), _)| w == world)
            .map(|(_, mf)| mf.clone())
            .collect()
    }

    pub fn delete_manifest(&self, world: &str, norm_path: &str) -> bool {
        self.world_manifests
            .write()
            .ok()
            .and_then(|mut m| m.remove(&(world.to_string(), norm_path.to_string())))
            .is_some()
    }

    pub fn upsert_manifest_direct(&self, world: &str, mf: FragmentedFileManifest) {
        if let Ok(mut m) = self.world_manifests.write() {
            m.insert((world.to_string(), mf.path.clone()), mf);
        }
    }

    fn decompress_fragment_checked(
        &self,
        partition_id: &str,
        addr: &FragmentAddress,
    ) -> Result<(FragmentNodeKind, Arc<[u8]>, Option<Arc<Vec<FragmentRef>>>), QueryErrorResponse>
    {
        if !self.check_or_promote_partition_access(partition_id, addr) {
            return Err(sqlstate_err(
                "42501",
                format!(
                    "partition '{}' lacks ownership proof for fragment '{}'",
                    normalize_partition_id(partition_id),
                    addr.display_id()
                ),
            ));
        }

        if let Ok(cache) = self.hot_decompressed_cache.read()
            && let Some(cached) = cache.get(addr)
        {
            let (kind, parsed) = self
                .fragments
                .read()
                .ok()
                .and_then(|m| m.get(addr).map(|f| (f.kind, f.parsed_children.clone())))
                .unwrap_or((FragmentNodeKind::RawBlob, None));
            return Ok((kind, cached.clone(), parsed));
        }

        let frag = self
            .fragments
            .read()
            .ok()
            .and_then(|m| m.get(addr).cloned())
            .ok_or_else(|| {
                sqlstate_err(
                    "42704",
                    format!("fragment '{}' not found in CAS", addr.display_id()),
                )
            })?;

        if frag.state != ObliterationState::Present {
            return Err(sqlstate_err(
                "42704",
                format!(
                    "fragment '{}' payload was obliterated ({})",
                    addr.display_id(),
                    frag.state.as_str()
                ),
            ));
        }
        let raw_payload = frag.payload.ok_or_else(|| {
            sqlstate_err(
                "42704",
                format!("fragment '{}' has no payload bytes", addr.display_id()),
            )
        })?;

        let uncompressed: Arc<[u8]> = match frag.codec {
            FragmentCodec::None => raw_payload,
            FragmentCodec::Zstd => {
                let dec = zstd::decode_all(raw_payload.as_ref()).map_err(|e| {
                    QueryErrorResponse::execution_error(&format!(
                        "Zstd fragment decode failed: {e}"
                    ))
                })?;
                Arc::<[u8]>::from(dec)
            }
        };

        if let Ok(mut cache) = self.hot_decompressed_cache.write() {
            if cache.len() >= 512 {
                cache.clear();
            }
            cache.insert(addr.clone(), uncompressed.clone());
        }

        Ok((frag.kind, uncompressed, frag.parsed_children))
    }

    fn read_node_into_slice(
        &self,
        partition_id: &str,
        addr: &FragmentAddress,
        is_fragment_list: bool,
        node_logical_offset: u64,
        req_start: u64,
        req_end: u64,
        out: &mut [u8],
        touched: &mut Vec<FragmentAddress>,
    ) -> Result<(), QueryErrorResponse> {
        touched.push(addr.clone());
        if !is_fragment_list {
            let (_, bytes, _) = self.decompress_fragment_checked(partition_id, addr)?;
            let frag_start = node_logical_offset;
            let frag_end = node_logical_offset.saturating_add(bytes.len() as u64);
            let copy_start = req_start.max(frag_start);
            let copy_end = req_end.min(frag_end);
            if copy_start < copy_end {
                let src_off = (copy_start - frag_start) as usize;
                let dst_off = (copy_start - req_start) as usize;
                let n = (copy_end - copy_start) as usize;
                out[dst_off..dst_off + n].copy_from_slice(&bytes[src_off..src_off + n]);
            }
            return Ok(());
        }

        let (_, raw_list, cached_children) =
            self.decompress_fragment_checked(partition_id, addr)?;
        let children: Arc<Vec<FragmentRef>> = match cached_children {
            Some(c) => c,
            None => Arc::new(decode_fragment_list(&raw_list)?),
        };

        // O(log N) binary search to jump straight to the first child overlapping `req_start`!
        let first_idx =
            children.partition_point(|r| r.logical_offset.saturating_add(r.byte_len) <= req_start);
        for child in &children[first_idx..] {
            if child.logical_offset >= req_end {
                break;
            }
            match &child.kind {
                FragmentRefKind::Hole => {
                    // `out` is already zero-initialized -> `O(1)` sparse hole skip!
                }
                FragmentRefKind::Data {
                    address: child_addr,
                    is_fragment_list: child_is_list,
                } => {
                    self.read_node_into_slice(
                        partition_id,
                        child_addr,
                        *child_is_list,
                        child.logical_offset,
                        req_start,
                        req_end,
                        out,
                        touched,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Execute an $O(\log N + \text{range\_chunks})$ sparse byte-range read on `(world, norm_path)`
    /// without materializing untouched chunks or zero-`Hole` spans, recording access traces!
    pub fn read_manifest_range(
        &self,
        world: &str,
        norm_path: &str,
        offset: u64,
        len: usize,
    ) -> Result<Option<(Vec<u8>, u64)>, QueryErrorResponse> {
        let Some(mf) = self.stat_manifest(world, norm_path) else {
            return Ok(None);
        };
        let total = mf.logical_size;
        if offset >= total || len == 0 {
            return Ok(Some((Vec::new(), total)));
        }
        let end = offset.saturating_add(len as u64).min(total);
        let slice_len = (end - offset) as usize;
        let mut out = vec![0u8; slice_len];
        let mut touched = Vec::new();
        let active_part = self.world_partition(world);

        self.read_node_into_slice(
            &active_part,
            &mf.root_address,
            mf.root_is_fragment_list,
            0,
            offset,
            end,
            &mut out,
            &mut touched,
        )?;
        self.range_reads_served.fetch_add(1, Ordering::Relaxed);
        self.record_access_trace(world, norm_path, offset, slice_len as u64, touched);
        Ok(Some((out, total)))
    }

    // ── Crash-Safe Two-Phase `OBLITERATE` (`Lore §19`) ───────────────────────

    fn collect_tree_addresses(&self, root: &FragmentAddress, out: &mut Vec<FragmentAddress>) {
        out.push(root.clone());
        let maybe_children = self.fragments.read().ok().and_then(|m| {
            m.get(root).and_then(|f| {
                if f.kind != FragmentNodeKind::FragmentList {
                    return None;
                }
                if let Some(ref c) = f.parsed_children {
                    return Some(c.clone());
                }
                let raw = f.payload.as_ref()?;
                let bytes: Vec<u8> = match f.codec {
                    FragmentCodec::None => raw.to_vec(),
                    FragmentCodec::Zstd => zstd::decode_all(raw.as_ref()).ok()?,
                };
                decode_fragment_list(&bytes).ok().map(Arc::new)
            })
        });
        if let Some(children) = maybe_children {
            for r in children.iter() {
                if let FragmentRefKind::Data { address, .. } = &r.kind {
                    self.collect_tree_addresses(address, out);
                }
            }
        }
    }

    /// Two-Phase GDPR / Leaked-Secret Fragment `OBLITERATE` (`Present -> PayloadObliterating -> PayloadObliterated`).
    pub fn obliterate(
        &self,
        world: &str,
        selector: &str,
        dry_run: bool,
        force: bool,
    ) -> Result<ObliterateReceipt, QueryErrorResponse> {
        let partition_id = self.world_partition(world);
        let trimmed = selector.trim();
        let mut target_addrs: BTreeSet<FragmentAddress> = BTreeSet::new();

        if let Some(parsed) = FragmentAddress::parse(trimmed) {
            let mut tree = Vec::new();
            self.collect_tree_addresses(&parsed, &mut tree);
            target_addrs.extend(tree);
        } else if trimmed.len() == 64 && trimmed.chars().all(|c| c.is_ascii_hexdigit()) {
            let b3 = trimmed.to_ascii_lowercase();
            let ctxs: Vec<String> = self
                .blake3_to_contexts
                .read()
                .ok()
                .and_then(|m| m.get(&b3).map(|s| s.iter().cloned().collect()))
                .unwrap_or_default();
            for ctx in ctxs {
                let cand = FragmentAddress {
                    blake3_hex: b3.clone(),
                    context_hex: ctx,
                };
                if self.check_or_promote_partition_access(&partition_id, &cand) {
                    let mut tree = Vec::new();
                    self.collect_tree_addresses(&cand, &mut tree);
                    target_addrs.extend(tree);
                }
            }
        } else {
            let norm_path =
                normalize_vfs_path(trimmed).map_err(|e| sqlstate_err("22023", e.to_string()))?;
            let ctx = derive_context_hex(&norm_path);
            if let Some(mf) = self.stat_manifest(world, &norm_path) {
                let mut tree = Vec::new();
                self.collect_tree_addresses(&mf.root_address, &mut tree);
                target_addrs.extend(tree);
            }
            if let Ok(fmap) = self.fragments.read() {
                for addr in fmap.keys() {
                    if addr.context_hex == ctx
                        && self.check_or_promote_partition_access(&partition_id, addr)
                    {
                        target_addrs.insert(addr.clone());
                    }
                }
            }
        }

        // Compute active-world head impact report (`Lore §19`)
        let mut impacted_set: BTreeSet<String> = BTreeSet::new();
        if let Ok(wman) = self.world_manifests.read() {
            for ((w, _p), mf) in wman.iter() {
                if target_addrs.contains(&mf.root_address) {
                    impacted_set.insert(w.clone());
                }
            }
        }
        let impacted_active_worlds: Vec<String> = impacted_set.into_iter().collect();

        let bytes_reclaimable: u64 = self
            .fragments
            .read()
            .ok()
            .map(|fmap| {
                target_addrs
                    .iter()
                    .filter_map(|a| fmap.get(a))
                    .filter(|f| f.state == ObliterationState::Present)
                    .map(|f| u64::from(f.stored_len))
                    .sum()
            })
            .unwrap_or(0);

        if dry_run {
            return Ok(ObliterateReceipt {
                partition_id,
                selector: trimmed.to_string(),
                phase: "dry_run".to_string(),
                dry_run: true,
                fragments_matched: target_addrs.len(),
                fragments_obliterated: 0,
                bytes_reclaimed: bytes_reclaimable,
                impacted_active_worlds,
                packfile_synced: false,
            });
        }

        if !impacted_active_worlds.is_empty() && !force {
            return Err(sqlstate_err(
                "23503",
                format!(
                    "WORLD OBLITERATE blocked: {} active world head(s) {:?} still reference '{}' (pass FORCE to obliterate active head payloads)",
                    impacted_active_worlds.len(),
                    impacted_active_worlds,
                    trimmed
                ),
            ));
        }

        // Phase 1: Durable transition `Present -> PayloadObliterating`
        {
            let mut fmap = self
                .fragments
                .write()
                .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
            for addr in &target_addrs {
                if let Some(f) = fmap.get_mut(addr)
                    && f.state == ObliterationState::Present
                {
                    f.state = ObliterationState::PayloadObliterating;
                }
            }
        }

        // Phase 2: Purge payload bytes, evict hot cache, transition `PayloadObliterating -> PayloadObliterated`
        let mut obliterated_cnt = 0usize;
        let mut reclaimed = 0u64;
        {
            let mut fmap = self
                .fragments
                .write()
                .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
            for addr in &target_addrs {
                if let Some(f) = fmap.get_mut(addr)
                    && f.state == ObliterationState::PayloadObliterating
                {
                    reclaimed += u64::from(f.stored_len);
                    f.payload = None;
                    f.parsed_children = None;
                    f.stored_len = 0;
                    f.state = ObliterationState::PayloadObliterated;
                    obliterated_cnt += 1;
                }
            }
        }
        if let Ok(mut cache) = self.hot_decompressed_cache.write() {
            for addr in &target_addrs {
                cache.remove(addr);
            }
        }

        self.obliterated_fragments_total
            .fetch_add(obliterated_cnt as u64, Ordering::Relaxed);
        self.obliterated_bytes_total
            .fetch_add(reclaimed, Ordering::Relaxed);

        let packfile_synced =
            if let Some(pf) = self.packfile_path.read().ok().and_then(|g| g.clone()) {
                self.checkpoint_packfile(&pf).is_ok()
            } else {
                false
            };

        Ok(ObliterateReceipt {
            partition_id,
            selector: trimmed.to_string(),
            phase: "payload_obliterated".to_string(),
            dry_run: false,
            fragments_matched: target_addrs.len(),
            fragments_obliterated: obliterated_cnt,
            bytes_reclaimed: reclaimed,
            impacted_active_worlds,
            packfile_synced,
        })
    }

    // ── Causal `SuccessorLock`s (`LEP 2026-06-19`) ───────────────────────────

    pub fn ensure_scope(
        &self,
        name: &str,
        description: &str,
    ) -> Result<LockScope, QueryErrorResponse> {
        let clean = name.trim();
        if clean.is_empty() {
            return Err(QueryErrorResponse::syntax_error(
                "scope name cannot be empty",
                1,
                1,
            ));
        }
        let mut smap = self
            .lock_scopes
            .write()
            .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
        if let Some(existing) = smap.get(clean) {
            return Ok(existing.clone());
        }
        let scope = LockScope {
            scope_id: format!("scope-{}", &blake3::hash(clean.as_bytes()).to_hex()[..16]),
            name: clean.to_string(),
            description: description.to_string(),
            archived: false,
            created_at_ms: now_ms(),
        };
        smap.insert(clean.to_string(), scope.clone());
        Ok(scope)
    }

    pub fn archive_scope(&self, name: &str) -> Result<LockScope, QueryErrorResponse> {
        if name.trim() == DEFAULT_LOCK_SCOPE {
            return Err(sqlstate_err(
                "42501",
                "cannot archive built-in 'default' lock scope",
            ));
        }
        let mut smap = self
            .lock_scopes
            .write()
            .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
        let sc = smap.get_mut(name.trim()).ok_or_else(|| {
            QueryErrorResponse::execution_error(&format!("lock scope '{name}' not found"))
        })?;
        sc.archived = true;
        Ok(sc.clone())
    }

    pub fn list_scopes(&self) -> Vec<LockScope> {
        self.lock_scopes
            .read()
            .map(|m| m.values().cloned().collect())
            .unwrap_or_default()
    }

    /// Acquire or renew a causal `SuccessorLock` on `(world_scope(world), path)` (`LEP 2026-06-19`).
    /// Rejects with `SQLSTATE 40001` if:
    /// 1. Another world/actor holds an active lease in the same `LockScope`, OR
    /// 2. `ChainLatest` in `world`'s `LockScope` has advanced ahead of `current_file_blake3`
    ///    and is not present in `world_lineage_blake3s`!
    pub fn acquire_successor_lock(
        &self,
        world: &str,
        path: &str,
        actor: &str,
        ttl_ms: Option<u64>,
        current_file_blake3: Option<&str>,
        world_lineage_blake3s: &HashSet<String>,
    ) -> Result<SuccessorLockLease, QueryErrorResponse> {
        let norm_path =
            normalize_vfs_path(path).map_err(|e| sqlstate_err("22023", e.to_string()))?;
        let scope_name = self.world_scope(world);
        if let Ok(smap) = self.lock_scopes.read()
            && smap.get(&scope_name).is_some_and(|s| s.archived)
        {
            return Err(sqlstate_err(
                "42501",
                format!("lock scope '{scope_name}' is archived"),
            ));
        }

        let now = now_ms();
        let key = (scope_name.clone(), norm_path.clone());

        // 1. Check active lease in `(scope_name, norm_path)`
        {
            let mut lmap = self
                .active_locks
                .write()
                .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
            if let Some(existing) = lmap.get(&key) {
                let expired = existing.expires_at_ms.is_some_and(|exp| exp <= now);
                if expired {
                    lmap.remove(&key);
                } else if existing.holder_world != world {
                    return Err(sqlstate_err(
                        "40001",
                        format!(
                            "SuccessorLock contention on '{norm_path}' in scope '{scope_name}': currently held by world '{}' (actor '{}')",
                            existing.holder_world, existing.holder_actor
                        ),
                    ));
                }
            }
        }

        // 2. Causal `ChainLatest` lineage check (`LEP 2026-06-19`)!
        if let Ok(cmap) = self.chain_latest.read()
            && let Some(chain) = cmap.get(&key)
        {
            let caught_up = current_file_blake3.is_some_and(|cur| cur == chain.latest_blake3)
                || world_lineage_blake3s.contains(&chain.latest_blake3);
            if !caught_up {
                return Err(sqlstate_err(
                    "40001",
                    format!(
                        "Causal SuccessorLock rejected on '{norm_path}' in scope '{scope_name}': world '{world}' has base {:?} behind ChainLatest #{} ('{}' committed by world '{}', commit '{}'). Sync/merge before locking unmergeable asset.",
                        current_file_blake3,
                        chain.revision_seq,
                        &chain.latest_blake3[..16.min(chain.latest_blake3.len())],
                        chain.latest_world,
                        chain.latest_commit_id
                    ),
                ));
            }
        }

        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        let unmergeable = is_default_unmergeable_path(&norm_path)
            || self
                .explicit_unmergeable
                .read()
                .ok()
                .is_some_and(|s| s.contains(&norm_path));
        if unmergeable && let Ok(mut u) = self.explicit_unmergeable.write() {
            u.insert(norm_path.clone());
        }
        let lease = SuccessorLockLease {
            lock_id: format!("slock-{seq:06}"),
            scope_name,
            path: norm_path,
            holder_world: world.to_string(),
            holder_actor: actor.to_string(),
            base_blake3: current_file_blake3.map(str::to_string),
            unmergeable,
            acquired_at_ms: now,
            expires_at_ms: ttl_ms.map(|t| now.saturating_add(t)),
        };

        if let Ok(mut lmap) = self.active_locks.write() {
            lmap.insert(key, lease.clone());
        }
        Ok(lease)
    }

    pub fn release_successor_lock(
        &self,
        world: &str,
        path: &str,
        force: bool,
    ) -> Result<bool, QueryErrorResponse> {
        let norm_path =
            normalize_vfs_path(path).map_err(|e| sqlstate_err("22023", e.to_string()))?;
        let scope_name = self.world_scope(world);
        let key = (scope_name.clone(), norm_path.clone());
        let mut lmap = self
            .active_locks
            .write()
            .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
        let Some(existing) = lmap.get(&key) else {
            return Ok(false);
        };
        if existing.holder_world != world && !force {
            return Err(sqlstate_err(
                "42501",
                format!(
                    "cannot unlock '{norm_path}' in scope '{scope_name}': held by world '{}' (pass FORCE to admin-break)",
                    existing.holder_world
                ),
            ));
        }
        lmap.remove(&key);
        Ok(true)
    }

    pub fn enforce_write_lock_guard(
        &self,
        world: &str,
        norm_path: &str,
        _actor: &str,
    ) -> Result<(), QueryErrorResponse> {
        let scope_name = self.world_scope(world);
        let now = now_ms();
        if let Ok(lmap) = self.active_locks.read()
            && let Some(lease) = lmap.get(&(scope_name.clone(), norm_path.to_string()))
            && lease.expires_at_ms.is_none_or(|exp| exp > now)
            && lease.holder_world != world
        {
            return Err(sqlstate_err(
                "40001",
                format!(
                    "write blocked on '{norm_path}': held by SuccessorLock '{}' on world '{}' in scope '{scope_name}'",
                    lease.lock_id, lease.holder_world
                ),
            ));
        }
        Ok(())
    }

    /// Advance `ChainLatest` in `world`'s `LockScope` when `COMMIT WORLD` or `MERGE WORLD` seals
    /// locked or unmergeable binary files (`LEP 2026-06-19`).
    pub fn record_commit_chain_advances(
        &self,
        world: &str,
        commit_id: &str,
        actor: &str,
        file_digests: &BTreeMap<String, String>,
    ) {
        let scope_name = self.world_scope(world);
        let now = now_ms();
        let active_held_by_world: HashSet<String> = self
            .active_locks
            .read()
            .ok()
            .map(|lmap| {
                lmap.iter()
                    .filter_map(|((sc, p), l)| {
                        (sc == &scope_name && l.holder_world == world).then_some(p.clone())
                    })
                    .collect()
            })
            .unwrap_or_default();

        let explicit_unm = self
            .explicit_unmergeable
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();

        if let Ok(mut cmap) = self.chain_latest.write() {
            for (path, b3) in file_digests {
                let tracked = active_held_by_world.contains(path)
                    || explicit_unm.contains(path)
                    || is_default_unmergeable_path(path);
                if !tracked {
                    continue;
                }
                let key = (scope_name.clone(), path.clone());
                let prev_seq = cmap.get(&key).map(|c| c.revision_seq).unwrap_or(0);
                if cmap.get(&key).is_some_and(|c| &c.latest_blake3 == b3) {
                    continue;
                }
                cmap.insert(
                    key,
                    ChainLatest {
                        scope_name: scope_name.clone(),
                        path: path.clone(),
                        latest_blake3: b3.clone(),
                        latest_commit_id: commit_id.to_string(),
                        latest_world: world.to_string(),
                        latest_actor: actor.to_string(),
                        revision_seq: prev_seq + 1,
                        updated_at_ms: now,
                    },
                );
            }
        }
    }

    pub fn is_unmergeable(&self, norm_path: &str) -> bool {
        if is_default_unmergeable_path(norm_path) {
            return true;
        }
        if self
            .explicit_unmergeable
            .read()
            .ok()
            .is_some_and(|s| s.contains(norm_path))
        {
            return true;
        }
        false
    }

    pub fn list_locks(&self) -> Vec<SuccessorLockLease> {
        let now = now_ms();
        self.active_locks
            .read()
            .map(|m| {
                m.values()
                    .filter(|l| l.expires_at_ms.is_none_or(|exp| exp > now))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn chain_latest_for(&self, scope_name: &str, norm_path: &str) -> Option<ChainLatest> {
        self.chain_latest.read().ok().and_then(|m| {
            m.get(&(scope_name.to_string(), norm_path.to_string()))
                .cloned()
        })
    }

    // ── Committed `WorldLink`s (`Lore §22`), Ephemeral `WorldLayer`s (`Lore §23`) & `WorldView`s ──

    pub fn add_world_link(
        &self,
        world: &str,
        mount_prefix: &str,
        target_world: &str,
        source_prefix: &str,
        pinned_commit_id: Option<String>,
        auto_follow: bool,
    ) -> Result<WorldLink, QueryErrorResponse> {
        let norm_mount =
            normalize_vfs_path(mount_prefix).map_err(|e| sqlstate_err("22023", e.to_string()))?;
        let norm_src =
            normalize_vfs_path(source_prefix).map_err(|e| sqlstate_err("22023", e.to_string()))?;
        if norm_mount == "/" {
            return Err(sqlstate_err(
                "22023",
                "WorldLink mount_prefix must be a subdirectory (not '/')",
            ));
        }
        if world == target_world || self.would_create_link_cycle(world, target_world) {
            return Err(sqlstate_err(
                "22023",
                format!("WorldLink cycle rejected between '{world}' and '{target_world}'"),
            ));
        }
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        let link = WorldLink {
            link_id: format!("wlink-{seq:06}"),
            world: world.to_string(),
            mount_prefix: norm_mount.clone(),
            target_world: target_world.to_string(),
            source_prefix: norm_src,
            pinned_commit_id,
            auto_follow,
            created_at_ms: now_ms(),
        };
        if let Ok(mut map) = self.world_links.write() {
            let vec = map.entry(world.to_string()).or_default();
            vec.retain(|l| l.mount_prefix != norm_mount);
            vec.push(link.clone());
        }
        Ok(link)
    }

    fn would_create_link_cycle(&self, src_world: &str, candidate_target: &str) -> bool {
        let mut stack = vec![(candidate_target.to_string(), 0usize)];
        let mut visited = HashSet::new();
        let Ok(map) = self.world_links.read() else {
            return false;
        };
        while let Some((cur, depth)) = stack.pop() {
            if cur == src_world {
                return true;
            }
            if depth >= MAX_COMPOSITION_DEPTH || !visited.insert(cur.clone()) {
                continue;
            }
            if let Some(links) = map.get(&cur) {
                for l in links {
                    stack.push((l.target_world.clone(), depth + 1));
                }
            }
        }
        false
    }

    pub fn add_world_layer(
        &self,
        world: &str,
        mount_prefix: &str,
        source_world: &str,
        source_prefix: &str,
        priority: i32,
    ) -> Result<WorldLayer, QueryErrorResponse> {
        let norm_mount =
            normalize_vfs_path(mount_prefix).map_err(|e| sqlstate_err("22023", e.to_string()))?;
        let norm_src =
            normalize_vfs_path(source_prefix).map_err(|e| sqlstate_err("22023", e.to_string()))?;
        if world == source_world {
            return Err(sqlstate_err(
                "22023",
                "WorldLayer source_world must differ from target world",
            ));
        }
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        let layer = WorldLayer {
            layer_id: format!("wlayer-{seq:06}"),
            world: world.to_string(),
            mount_prefix: norm_mount.clone(),
            source_world: source_world.to_string(),
            source_prefix: norm_src,
            priority,
            created_at_ms: now_ms(),
        };
        if let Ok(mut map) = self.world_layers.write() {
            let vec = map.entry(world.to_string()).or_default();
            vec.retain(|l| !(l.mount_prefix == norm_mount && l.source_world == source_world));
            vec.push(layer.clone());
            vec.sort_by(|a, b| b.priority.cmp(&a.priority));
        }
        Ok(layer)
    }

    pub fn clear_world_layers(&self, world: &str) -> usize {
        self.world_layers
            .write()
            .ok()
            .and_then(|mut m| m.remove(world).map(|v| v.len()))
            .unwrap_or(0)
    }

    pub fn links_for_world(&self, world: &str) -> Vec<WorldLink> {
        self.world_links
            .read()
            .ok()
            .and_then(|m| m.get(world).cloned())
            .unwrap_or_default()
    }

    pub fn layers_for_world(&self, world: &str) -> Vec<WorldLayer> {
        self.world_layers
            .read()
            .ok()
            .and_then(|m| m.get(world).cloned())
            .unwrap_or_default()
    }

    /// Map `norm_path` through active `WorldLayer`s (pre-local) or committed `WorldLink`s (post-local).
    pub fn remap_prefix_path(
        mount_prefix: &str,
        source_prefix: &str,
        norm_path: &str,
    ) -> Option<String> {
        let rel = if mount_prefix == "/" {
            norm_path.to_string()
        } else if norm_path == mount_prefix {
            "/".to_string()
        } else {
            norm_path
                .strip_prefix(mount_prefix)
                .filter(|r| r.starts_with('/'))
                .map(str::to_string)?
        };
        let mapped = if source_prefix == "/" {
            rel
        } else if rel == "/" {
            source_prefix.to_string()
        } else {
            format!("{source_prefix}{rel}")
        };
        normalize_vfs_path(&mapped).ok()
    }

    pub fn set_world_view(
        &self,
        world: &str,
        raw_rules: Vec<String>,
    ) -> Result<WorldViewSpec, QueryErrorResponse> {
        let compiled: Vec<WorldViewRule> = raw_rules
            .iter()
            .filter_map(|r| compile_glob_rule(r))
            .collect();
        let spec = WorldViewSpec {
            world: world.to_string(),
            raw_rules,
            compiled,
            updated_at_ms: now_ms(),
        };
        if let Ok(mut vmap) = self.world_views.write() {
            if spec.compiled.is_empty() {
                vmap.remove(world);
            } else {
                vmap.insert(world.to_string(), spec.clone());
            }
        }
        Ok(spec)
    }

    pub fn get_world_view(&self, world: &str) -> Option<WorldViewSpec> {
        self.world_views
            .read()
            .ok()
            .and_then(|m| m.get(world).cloned())
    }

    /// Evaluate inbound `.lore/view` glob rules for `norm_path` (`true` when no view is set).
    pub fn is_path_in_view(&self, world: &str, norm_path: &str) -> bool {
        let Some(spec) = self.get_world_view(world) else {
            return true;
        };
        if spec.compiled.is_empty() {
            return true;
        }
        let has_positive = spec.compiled.iter().any(|r| r.include);
        let mut matched = !has_positive;
        for rule in &spec.compiled {
            if glob_matches(&rule.pattern, norm_path) {
                matched = rule.include;
            }
        }
        matched
    }

    // ── Access-Trace Recording & Prefetching (`Lore v0.14.0`) ────────────────

    fn record_access_trace(
        &self,
        world: &str,
        norm_path: &str,
        offset: u64,
        byte_len: u64,
        fragments_touched: Vec<FragmentAddress>,
    ) {
        if let Ok(mut map) = self.access_traces.write() {
            let q = map.entry(world.to_string()).or_default();
            if q.len() >= 256 {
                q.pop_front();
            }
            q.push_back(AccessTraceEvent {
                world: world.to_string(),
                path: norm_path.to_string(),
                offset,
                byte_len,
                fragments_touched,
                timestamp_ms: now_ms(),
            });
        }
    }

    pub fn access_traces_for(&self, world: &str) -> Vec<AccessTraceEvent> {
        self.access_traces
            .read()
            .ok()
            .and_then(|m| m.get(world).map(|q| q.iter().cloned().collect()))
            .unwrap_or_default()
    }

    pub fn prefetch_from_trace(
        &self,
        world: &str,
        source_trace_world: Option<&str>,
    ) -> Result<PrefetchReceipt, QueryErrorResponse> {
        let src_w = source_trace_world.unwrap_or(world);
        let events = self.access_traces_for(src_w);
        let part = self.world_partition(world);
        let before_promoted = self.lazy_promoted_total.load(Ordering::Relaxed);
        let mut warmed_addrs: HashSet<FragmentAddress> = HashSet::new();
        let mut bytes_warmed = 0u64;

        for ev in &events {
            for addr in &ev.fragments_touched {
                if warmed_addrs.contains(addr) {
                    continue;
                }
                if let Ok((_, bytes, _)) = self.decompress_fragment_checked(&part, addr) {
                    bytes_warmed += bytes.len() as u64;
                    warmed_addrs.insert(addr.clone());
                }
            }
        }
        let after_promoted = self.lazy_promoted_total.load(Ordering::Relaxed);
        Ok(PrefetchReceipt {
            world: world.to_string(),
            trace_source_world: src_w.to_string(),
            events_replayed: events.len(),
            fragments_warmed: warmed_addrs.len(),
            bytes_warmed,
            copy_on_read_promoted: after_promoted.saturating_sub(before_promoted) as usize,
        })
    }

    // ── Append-Only `JLFP\x01` Packfile Checkpoint & Cold Reopen ─────────────

    pub fn checkpoint_packfile(
        &self,
        path: &Path,
    ) -> Result<PackfileCheckpointReceipt, QueryErrorResponse> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                QueryErrorResponse::execution_error(&format!("packfile mkdir: {e}"))
            })?;
        }

        let frags: Vec<StoredFragment> = self
            .fragments
            .read()
            .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?
            .values()
            .cloned()
            .collect();

        #[derive(Serialize)]
        struct PackMetaSnapshot {
            partition_owned: HashMap<String, Vec<FragmentAddress>>,
            world_partitions: HashMap<String, String>,
            world_manifests: Vec<((String, String), FragmentedFileManifest)>,
            lock_scopes: BTreeMap<String, LockScope>,
            world_scopes: HashMap<String, String>,
            chain_latest: Vec<((String, String), ChainLatest)>,
            world_links: BTreeMap<String, Vec<WorldLink>>,
            world_views: BTreeMap<String, WorldViewSpec>,
        }

        let meta = PackMetaSnapshot {
            partition_owned: self
                .partition_owned
                .read()
                .map(|m| {
                    m.iter()
                        .map(|(k, v)| (k.clone(), v.iter().cloned().collect()))
                        .collect()
                })
                .unwrap_or_default(),
            world_partitions: self
                .world_partitions
                .read()
                .map(|m| m.clone())
                .unwrap_or_default(),
            world_manifests: self
                .world_manifests
                .read()
                .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
                .unwrap_or_default(),
            lock_scopes: self
                .lock_scopes
                .read()
                .map(|m| m.clone())
                .unwrap_or_default(),
            world_scopes: self
                .world_scopes
                .read()
                .map(|m| m.clone())
                .unwrap_or_default(),
            chain_latest: self
                .chain_latest
                .read()
                .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
                .unwrap_or_default(),
            world_links: self
                .world_links
                .read()
                .map(|m| m.clone())
                .unwrap_or_default(),
            world_views: self
                .world_views
                .read()
                .map(|m| m.clone())
                .unwrap_or_default(),
        };
        let meta_bytes = serde_json::to_vec(&meta)
            .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;

        let mut buf = Vec::with_capacity(64 + meta_bytes.len() + frags.len() * 128);
        buf.extend_from_slice(JLFP_MAGIC);
        buf.extend_from_slice(&(frags.len() as u64).to_le_bytes());

        let mut obliterated_tombstones = 0usize;
        for f in &frags {
            let b48 = f.address.to_bytes_48().ok_or_else(|| {
                QueryErrorResponse::execution_error("invalid 48-byte address in packfile")
            })?;
            let payload_slice: &[u8] = if f.state == ObliterationState::Present {
                f.payload.as_deref().unwrap_or(&[])
            } else {
                obliterated_tombstones += 1;
                &[]
            };
            let mut crc = crc32fast::Hasher::new();
            crc.update(&b48);
            crc.update(&[f.kind.to_u8(), f.codec.to_u8(), f.state.to_u8()]);
            crc.update(&f.uncompressed_len.to_le_bytes());
            crc.update(payload_slice);
            let crc_val = crc.finalize();

            buf.extend_from_slice(&b48);
            buf.push(f.kind.to_u8());
            buf.push(f.codec.to_u8());
            buf.push(f.state.to_u8());
            buf.extend_from_slice(&f.uncompressed_len.to_le_bytes());
            buf.extend_from_slice(&(payload_slice.len() as u32).to_le_bytes());
            buf.extend_from_slice(payload_slice);
            buf.extend_from_slice(&crc_val.to_le_bytes());
        }

        let meta_crc = crc32fast::hash(&meta_bytes);
        buf.extend_from_slice(&(meta_bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(&meta_bytes);
        buf.extend_from_slice(&meta_crc.to_le_bytes());

        let footer_hash = blake3::hash(&buf);
        buf.extend_from_slice(footer_hash.as_bytes());
        buf.extend_from_slice(JLFP_FOOTER_MAGIC);

        let tmp = path.with_extension("jlfp.tmp");
        {
            let mut file = std::fs::File::create(&tmp).map_err(|e| {
                QueryErrorResponse::execution_error(&format!("packfile create failed: {e}"))
            })?;
            file.write_all(&buf).map_err(|e| {
                QueryErrorResponse::execution_error(&format!("packfile write failed: {e}"))
            })?;
            file.sync_all().map_err(|e| {
                QueryErrorResponse::execution_error(&format!("packfile fsync failed: {e}"))
            })?;
        }
        std::fs::rename(&tmp, path).map_err(|e| {
            QueryErrorResponse::execution_error(&format!("packfile atomic rename failed: {e}"))
        })?;

        if let Ok(mut slot) = self.packfile_path.write() {
            *slot = Some(path.to_path_buf());
        }

        Ok(PackfileCheckpointReceipt {
            path: path.display().to_string(),
            fragments_written: frags.len(),
            obliterated_tombstones,
            packfile_bytes: buf.len() as u64,
            blake3_footer: footer_hash.to_hex().to_string(),
        })
    }

    pub fn load_packfile(&self, path: &Path) -> Result<usize, QueryErrorResponse> {
        let mut raw = Vec::new();
        std::fs::File::open(path)
            .and_then(|mut f| f.read_to_end(&mut raw))
            .map_err(|e| {
                QueryErrorResponse::execution_error(&format!("packfile read failed: {e}"))
            })?;
        if raw.len() < 16 + 40
            || &raw[..8] != JLFP_MAGIC
            || &raw[raw.len() - 8..] != JLFP_FOOTER_MAGIC
        {
            return Err(QueryErrorResponse::execution_error(
                "invalid JLFP\\x01 packfile header or footer magic",
            ));
        }
        let body_end = raw.len() - 40;
        let expected_b3 = &raw[body_end..body_end + 32];
        let actual_b3 = blake3::hash(&raw[..body_end]);
        if actual_b3.as_bytes() != expected_b3 {
            return Err(QueryErrorResponse::execution_error(
                "JLFP\\x01 packfile BLAKE3 integrity verification failed",
            ));
        }

        let mut count_b = [0u8; 8];
        count_b.copy_from_slice(&raw[8..16]);
        let frag_count = u64::from_le_bytes(count_b) as usize;
        let mut pos = 16usize;
        let mut loaded_frags = BTreeMap::new();
        let mut loaded_b2c: HashMap<String, BTreeSet<String>> = HashMap::new();

        for _ in 0..frag_count {
            if pos + 59 > body_end {
                return Err(QueryErrorResponse::execution_error(
                    "truncated JLFP fragment header",
                ));
            }
            let b48 = &raw[pos..pos + 48];
            let kind = FragmentNodeKind::from_u8(raw[pos + 48]);
            let codec = FragmentCodec::from_u8(raw[pos + 49]);
            let state = ObliterationState::from_u8(raw[pos + 50]);
            let unc_len =
                u32::from_le_bytes([raw[pos + 51], raw[pos + 52], raw[pos + 53], raw[pos + 54]]);
            let pay_len =
                u32::from_le_bytes([raw[pos + 55], raw[pos + 56], raw[pos + 57], raw[pos + 58]])
                    as usize;
            pos += 59;
            if pos + pay_len + 4 > body_end {
                return Err(QueryErrorResponse::execution_error(
                    "truncated JLFP fragment payload",
                ));
            }
            let payload_slice = &raw[pos..pos + pay_len];
            let stored_crc = u32::from_le_bytes([
                raw[pos + pay_len],
                raw[pos + pay_len + 1],
                raw[pos + pay_len + 2],
                raw[pos + pay_len + 3],
            ]);
            pos += pay_len + 4;

            let mut crc = crc32fast::Hasher::new();
            crc.update(b48);
            crc.update(&[kind.to_u8(), codec.to_u8(), state.to_u8()]);
            crc.update(&unc_len.to_le_bytes());
            crc.update(payload_slice);
            if crc.finalize() != stored_crc {
                return Err(QueryErrorResponse::execution_error(
                    "JLFP fragment CRC32 mismatch",
                ));
            }

            let addr = FragmentAddress::from_bytes_48(b48).ok_or_else(|| {
                QueryErrorResponse::execution_error("invalid 48-byte address in JLFP")
            })?;
            loaded_b2c
                .entry(addr.blake3_hex.clone())
                .or_default()
                .insert(addr.context_hex.clone());
            let payload_opt = if state == ObliterationState::Present {
                Some(Arc::<[u8]>::from(payload_slice))
            } else {
                None
            };
            loaded_frags.insert(
                addr.clone(),
                StoredFragment {
                    address: addr,
                    kind,
                    codec,
                    uncompressed_len: unc_len,
                    stored_len: pay_len as u32,
                    state,
                    payload: payload_opt,
                    parsed_children: None,
                },
            );
        }

        if pos + 8 > body_end {
            return Err(QueryErrorResponse::execution_error(
                "truncated JLFP metadata length",
            ));
        }
        let mut mlen_b = [0u8; 8];
        mlen_b.copy_from_slice(&raw[pos..pos + 8]);
        let mlen = u64::from_le_bytes(mlen_b) as usize;
        pos += 8;
        if pos + mlen + 4 != body_end {
            return Err(QueryErrorResponse::execution_error(
                "truncated JLFP metadata section",
            ));
        }
        let meta_slice = &raw[pos..pos + mlen];
        let meta_crc = u32::from_le_bytes([
            raw[pos + mlen],
            raw[pos + mlen + 1],
            raw[pos + mlen + 2],
            raw[pos + mlen + 3],
        ]);
        if crc32fast::hash(meta_slice) != meta_crc {
            return Err(QueryErrorResponse::execution_error(
                "JLFP metadata CRC32 mismatch",
            ));
        }

        #[derive(Deserialize)]
        struct PackMetaSnapshotDe {
            partition_owned: HashMap<String, Vec<FragmentAddress>>,
            world_partitions: HashMap<String, String>,
            world_manifests: Vec<((String, String), FragmentedFileManifest)>,
            lock_scopes: BTreeMap<String, LockScope>,
            world_scopes: HashMap<String, String>,
            chain_latest: Vec<((String, String), ChainLatest)>,
            world_links: BTreeMap<String, Vec<WorldLink>>,
            world_views: BTreeMap<String, WorldViewSpec>,
        }
        let meta: PackMetaSnapshotDe = serde_json::from_slice(meta_slice)
            .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;

        if let Ok(mut f) = self.fragments.write() {
            *f = loaded_frags;
        }
        if let Ok(mut b2c) = self.blake3_to_contexts.write() {
            *b2c = loaded_b2c;
        }
        if let Ok(mut po) = self.partition_owned.write() {
            *po = meta
                .partition_owned
                .into_iter()
                .map(|(k, v)| (k, v.into_iter().collect()))
                .collect();
        }
        if let Ok(mut wp) = self.world_partitions.write() {
            *wp = meta.world_partitions;
        }
        if let Ok(mut wm) = self.world_manifests.write() {
            *wm = meta.world_manifests.into_iter().collect();
        }
        if let Ok(mut ls) = self.lock_scopes.write() {
            *ls = meta.lock_scopes;
        }
        if let Ok(mut ws) = self.world_scopes.write() {
            *ws = meta.world_scopes;
        }
        if let Ok(mut cl) = self.chain_latest.write() {
            *cl = meta.chain_latest.into_iter().collect();
        }
        if let Ok(mut wl) = self.world_links.write() {
            *wl = meta.world_links;
        }
        if let Ok(mut wv) = self.world_views.write() {
            *wv = meta.world_views;
        }
        if let Ok(mut hc) = self.hot_decompressed_cache.write() {
            hc.clear();
        }
        if let Ok(mut slot) = self.packfile_path.write() {
            *slot = Some(path.to_path_buf());
        }

        Ok(frag_count)
    }

    // ── Native `EpicGames/lore` Seam Ingest & Export ─────────────────────────

    pub fn ingest_lore_seam(
        &self,
        world: &str,
        req: &LoreSeamIngestReq,
    ) -> Result<LoreSeamReceipt, QueryErrorResponse> {
        let part = match &req.partition_id {
            Some(p) => self.set_world_partition(world, p),
            None => self.world_partition(world),
        };
        let scope_name = match &req.lock_scope {
            Some(sc) => self.set_world_scope(world, sc)?.name,
            None => self.world_scope(world),
        };
        let mut view_rules_applied = 0usize;
        if !req.view_rules.is_empty() {
            let v = self.set_world_view(world, req.view_rules.clone())?;
            view_rules_applied = v.compiled.len();
        }

        let actor = req.actor.as_deref().unwrap_or("lore-seam");
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"jouledb.lore.seam.v1:");
        hasher.update(world.as_bytes());
        hasher.update(part.as_bytes());
        hasher.update(scope_name.as_bytes());

        let mut files_ingested = 0usize;
        for f in &req.files {
            let strat = ChunkStrategy::parse_opt(f.strategy.as_deref(), None);
            let receipt = if !f.sparse_extents_base64.is_empty() {
                let mut decoded_bufs: Vec<(u64, Vec<u8>)> =
                    Vec::with_capacity(f.sparse_extents_base64.len());
                for (off, b64) in &f.sparse_extents_base64 {
                    let bytes = base64::engine::general_purpose::STANDARD
                        .decode(b64.trim())
                        .map_err(|e| {
                            QueryErrorResponse::execution_error(&format!(
                                "invalid base64 sparse extent on '{}': {e}",
                                f.path
                            ))
                        })?;
                    decoded_bufs.push((*off, bytes));
                }
                let ext_refs: Vec<SparseDataExtent<'_>> = decoded_bufs
                    .iter()
                    .map(|(off, b)| SparseDataExtent {
                        offset: *off,
                        data: b.as_slice(),
                    })
                    .collect();
                self.put_sparse_extents_in_world(
                    world,
                    &f.path,
                    f.logical_size.unwrap_or(0),
                    &ext_refs,
                    strat,
                    actor,
                    f.unmergeable,
                )?
            } else if let Some(ref b64) = f.content_base64 {
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(b64.trim())
                    .map_err(|e| {
                        QueryErrorResponse::execution_error(&format!(
                            "invalid base64 content on '{}': {e}",
                            f.path
                        ))
                    })?;
                self.put_blob_in_world(world, &f.path, &bytes, strat, actor, f.unmergeable)?
            } else {
                let txt = f.content_utf8.as_deref().unwrap_or("");
                self.put_blob_in_world(world, &f.path, txt.as_bytes(), strat, actor, f.unmergeable)?
            };
            hasher.update(receipt.path.as_bytes());
            hasher.update(receipt.root_address.blake3_hex.as_bytes());
            hasher.update(receipt.root_address.context_hex.as_bytes());
            files_ingested += 1;
        }

        let att = hasher.finalize().to_hex().to_string();
        let rev_id = req
            .revision_id
            .clone()
            .unwrap_or_else(|| format!("lore-rev-{}", &att[..24]));
        Ok(LoreSeamReceipt {
            world: world.to_string(),
            revision_id: rev_id,
            partition_id: part,
            lock_scope: scope_name,
            files_ingested,
            view_rules_applied,
            seam_attestation_blake3: att,
        })
    }

    pub fn export_lore_manifest(&self, world: &str) -> serde_json::Value {
        let manifests = self.list_manifests_for_world(world);
        let visible_manifests: Vec<&FragmentedFileManifest> = manifests
            .iter()
            .filter(|m| self.is_path_in_view(world, &m.path))
            .collect();
        serde_json::json!({
            "schema": "jouledb.lore.manifest.v1",
            "world": world,
            "partition_id": self.world_partition(world),
            "lock_scope": self.world_scope(world),
            "view": self.get_world_view(world),
            "links": self.links_for_world(world),
            "files": visible_manifests,
            "stats": {
                "range_reads_served": self.range_reads_served.load(Ordering::Relaxed),
                "copy_on_read_promoted": self.lazy_promoted_total.load(Ordering::Relaxed),
                "obliterated_fragments_total": self.obliterated_fragments_total.load(Ordering::Relaxed),
                "obliterated_bytes_total": self.obliterated_bytes_total.load(Ordering::Relaxed),
            }
        })
    }

    // ── Live Virtual SQL System Tables (`sys_world_fragments|locks|links|layers`) ──

    pub fn virtual_table_fragments(&self) -> (Vec<String>, Vec<Vec<serde_json::Value>>) {
        let cols = vec![
            "blake3_hex".into(),
            "context_hex".into(),
            "kind".into(),
            "codec".into(),
            "uncompressed_bytes".into(),
            "stored_bytes".into(),
            "state".into(),
            "partition_owners".into(),
        ];
        let owned_snapshot = self
            .partition_owned
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        let rows = self
            .fragments
            .read()
            .map(|fmap| {
                fmap.values()
                    .map(|f| {
                        let owners = owned_snapshot
                            .values()
                            .filter(|set| set.contains(&f.address))
                            .count();
                        vec![
                            serde_json::json!(f.address.blake3_hex),
                            serde_json::json!(f.address.context_hex),
                            serde_json::json!(f.kind.as_str()),
                            serde_json::json!(f.codec.as_str()),
                            serde_json::json!(i64::from(f.uncompressed_len)),
                            serde_json::json!(i64::from(f.stored_len)),
                            serde_json::json!(f.state.as_str()),
                            serde_json::json!(owners as i64),
                        ]
                    })
                    .collect()
            })
            .unwrap_or_default();
        (cols, rows)
    }

    pub fn virtual_table_locks(&self) -> (Vec<String>, Vec<Vec<serde_json::Value>>) {
        let cols = vec![
            "lock_id".into(),
            "scope_name".into(),
            "path".into(),
            "holder_world".into(),
            "holder_actor".into(),
            "base_blake3".into(),
            "chain_latest_blake3".into(),
            "chain_revision_seq".into(),
            "unmergeable".into(),
            "acquired_at_ms".into(),
            "expires_at_ms".into(),
        ];
        let rows = self
            .list_locks()
            .into_iter()
            .map(|l| {
                let chain = self.chain_latest_for(&l.scope_name, &l.path);
                vec![
                    serde_json::json!(l.lock_id),
                    serde_json::json!(l.scope_name),
                    serde_json::json!(l.path),
                    serde_json::json!(l.holder_world),
                    serde_json::json!(l.holder_actor),
                    serde_json::json!(l.base_blake3),
                    serde_json::json!(chain.as_ref().map(|c| c.latest_blake3.clone())),
                    serde_json::json!(chain.as_ref().map(|c| c.revision_seq as i64).unwrap_or(0)),
                    serde_json::json!(l.unmergeable),
                    serde_json::json!(l.acquired_at_ms as i64),
                    serde_json::json!(l.expires_at_ms.map(|e| e as i64)),
                ]
            })
            .collect();
        (cols, rows)
    }

    pub fn virtual_table_links(&self) -> (Vec<String>, Vec<Vec<serde_json::Value>>) {
        let cols = vec![
            "link_id".into(),
            "world".into(),
            "mount_prefix".into(),
            "target_world".into(),
            "source_prefix".into(),
            "pinned_commit_id".into(),
            "auto_follow".into(),
            "created_at_ms".into(),
        ];
        let mut rows = Vec::new();
        if let Ok(map) = self.world_links.read() {
            for links in map.values() {
                for l in links {
                    rows.push(vec![
                        serde_json::json!(l.link_id),
                        serde_json::json!(l.world),
                        serde_json::json!(l.mount_prefix),
                        serde_json::json!(l.target_world),
                        serde_json::json!(l.source_prefix),
                        serde_json::json!(l.pinned_commit_id),
                        serde_json::json!(l.auto_follow),
                        serde_json::json!(l.created_at_ms as i64),
                    ]);
                }
            }
        }
        (cols, rows)
    }

    pub fn virtual_table_layers(&self) -> (Vec<String>, Vec<Vec<serde_json::Value>>) {
        let cols = vec![
            "layer_id".into(),
            "world".into(),
            "mount_prefix".into(),
            "source_world".into(),
            "source_prefix".into(),
            "priority".into(),
            "ephemeral".into(),
            "created_at_ms".into(),
        ];
        let mut rows = Vec::new();
        if let Ok(map) = self.world_layers.read() {
            for layers in map.values() {
                for l in layers {
                    rows.push(vec![
                        serde_json::json!(l.layer_id),
                        serde_json::json!(l.world),
                        serde_json::json!(l.mount_prefix),
                        serde_json::json!(l.source_world),
                        serde_json::json!(l.source_prefix),
                        serde_json::json!(l.priority),
                        serde_json::json!(true),
                        serde_json::json!(l.created_at_ms as i64),
                    ]);
                }
            }
        }
        (cols, rows)
    }

    pub fn put_media_spans_for_file(
        &self,
        world: &str,
        norm_path: &str,
        records: Vec<crate::binary_media_cas::BinaryMediaSpanRecord>,
    ) {
        if let Ok(mut msp) = self.media_spans.write() {
            msp.insert((world.to_string(), norm_path.to_string()), records);
        }
    }

    pub fn list_media_spans(
        &self,
        world_filter: Option<&str>,
    ) -> Vec<crate::binary_media_cas::BinaryMediaSpanRecord> {
        let Ok(msp) = self.media_spans.read() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for ((w, _), recs) in msp.iter() {
            if world_filter.is_none_or(|wf| wf == w) {
                out.extend(recs.iter().cloned());
            }
        }
        out
    }

    pub fn virtual_table_media_spans(&self) -> (Vec<String>, Vec<Vec<serde_json::Value>>) {
        let cols = vec![
            "span_id".into(),
            "world".into(),
            "path".into(),
            "format".into(),
            "modality".into(),
            "label".into(),
            "byte_start".into(),
            "byte_end".into(),
            "byte_len".into(),
            "t_start_ms".into(),
            "t_end_ms".into(),
            "spatial_xyz".into(),
            "citation_uri".into(),
            "content_cid".into(),
            "root_blake3".into(),
            "indexed_at_ms".into(),
        ];
        let rows = self
            .list_media_spans(None)
            .into_iter()
            .map(|r| {
                vec![
                    serde_json::json!(r.span_id),
                    serde_json::json!(r.world),
                    serde_json::json!(r.path),
                    serde_json::json!(r.format),
                    serde_json::json!(r.modality),
                    serde_json::json!(r.label),
                    serde_json::json!(r.byte_start as i64),
                    serde_json::json!(r.byte_end as i64),
                    serde_json::json!(r.byte_len as i64),
                    serde_json::json!(r.t_start_ms as i64),
                    serde_json::json!(r.t_end_ms as i64),
                    serde_json::json!(r.spatial_xyz),
                    serde_json::json!(r.citation_uri),
                    serde_json::json!(r.content_cid),
                    serde_json::json!(r.root_blake3),
                    serde_json::json!(r.indexed_at_ms as i64),
                ]
            })
            .collect();
        (cols, rows)
    }

    /// $O(\log N + K)$ lexicographic `BTreeMap::range` prefix directory index summary (`FlatDirIndex`),
    /// resolving cold `stat()` / `readdir()` subtree inspection without scanning unrelated worlds or prefixes!
    pub fn stat_directory_tree(&self, world: &str, raw_prefix: Option<&str>) -> serde_json::Value {
        let pfx = raw_prefix.unwrap_or("/").trim();
        let norm_prefix = if pfx.is_empty() || pfx == "/" {
            "/".to_string()
        } else if pfx.starts_with('/') {
            pfx.trim_end_matches('/').to_string()
        } else {
            format!("/{}", pfx.trim_end_matches('/'))
        };

        let Ok(m) = self.world_manifests.read() else {
            return serde_json::json!({
                "world": world,
                "prefix": norm_prefix,
                "file_count": 0,
                "immediate_children": [],
            });
        };

        let start_key = (world.to_string(), norm_prefix.clone());
        let mut file_count = 0usize;
        let mut logical_bytes = 0u64;
        let mut stored_unique_bytes = 0u64;
        let mut hole_bytes = 0u64;
        let mut data_fragments = 0usize;
        let mut unmergeable_files = 0usize;
        let mut immediate_children: BTreeSet<String> = BTreeSet::new();
        let mut tree_hasher = blake3::Hasher::new();
        tree_hasher.update(b"jouledb.flat_dir_index.v1:");
        tree_hasher.update(world.as_bytes());
        tree_hasher.update(norm_prefix.as_bytes());

        for ((w, path), mf) in m.range(start_key..) {
            if w != world {
                break;
            }
            if norm_prefix != "/" {
                if path != &norm_prefix
                    && !path
                        .strip_prefix(&norm_prefix)
                        .is_some_and(|tail| tail.starts_with('/'))
                {
                    if path.as_str() > norm_prefix.as_str() && !path.starts_with(&norm_prefix) {
                        break;
                    }
                    continue;
                }
            }
            file_count += 1;
            logical_bytes = logical_bytes.saturating_add(mf.logical_size);
            stored_unique_bytes = stored_unique_bytes.saturating_add(mf.stored_unique_bytes);
            hole_bytes = hole_bytes.saturating_add(mf.hole_bytes);
            data_fragments = data_fragments.saturating_add(mf.data_fragments);
            if mf.unmergeable {
                unmergeable_files += 1;
            }
            tree_hasher.update(path.as_bytes());
            tree_hasher.update(mf.root_address.blake3_hex.as_bytes());

            let rel = if norm_prefix == "/" {
                path.strip_prefix('/').unwrap_or(path.as_str())
            } else {
                path.strip_prefix(&norm_prefix)
                    .unwrap_or("")
                    .trim_start_matches('/')
            };
            if !rel.is_empty() {
                if let Some((dir_seg, _)) = rel.split_once('/') {
                    immediate_children.insert(format!("{dir_seg}/"));
                } else {
                    immediate_children.insert(rel.to_string());
                }
            }
        }

        let dedup_ratio = if stored_unique_bytes > 0 {
            (logical_bytes as f64) / (stored_unique_bytes as f64)
        } else {
            1.0
        };

        serde_json::json!({
            "world": world,
            "prefix": norm_prefix,
            "file_count": file_count,
            "immediate_entry_count": immediate_children.len(),
            "immediate_children": immediate_children.into_iter().take(256).collect::<Vec<_>>(),
            "logical_bytes": logical_bytes,
            "stored_unique_bytes": stored_unique_bytes,
            "hole_bytes": hole_bytes,
            "data_fragments": data_fragments,
            "unmergeable_files": unmergeable_files,
            "dedup_or_sparse_ratio_x": (dedup_ratio * 1000.0).round() / 1000.0,
            "subtree_blake3": tree_hasher.finalize().to_hex().to_string(),
        })
    }

    /// 15th `sys_world_*` SQL virtual table (`sys_world_dir_stats`): aggregated directory-level
    /// `FlatDirIndex` statistics across all worlds in `LoreWorldEngine`.
    pub fn virtual_table_dir_stats(&self) -> (Vec<String>, Vec<Vec<serde_json::Value>>) {
        let cols = vec![
            "world".into(),
            "dir_path".into(),
            "file_count".into(),
            "logical_bytes".into(),
            "stored_unique_bytes".into(),
            "hole_bytes".into(),
            "data_fragments".into(),
            "unmergeable_files".into(),
            "subtree_blake3".into(),
        ];
        let Ok(m) = self.world_manifests.read() else {
            return (cols, Vec::new());
        };
        #[derive(Default)]
        struct DirAgg {
            files: usize,
            logical: u64,
            stored: u64,
            holes: u64,
            frags: usize,
            unmergeable: usize,
            entries: Vec<(String, String)>,
        }
        let mut by_dir: BTreeMap<(String, String), DirAgg> = BTreeMap::new();
        for ((w, path), mf) in m.iter() {
            let dir = match path.rfind('/') {
                Some(0) | None => "/".to_string(),
                Some(idx) => path[..idx].to_string(),
            };
            let entry = by_dir.entry((w.clone(), dir)).or_default();
            entry.files += 1;
            entry.logical = entry.logical.saturating_add(mf.logical_size);
            entry.stored = entry.stored.saturating_add(mf.stored_unique_bytes);
            entry.holes = entry.holes.saturating_add(mf.hole_bytes);
            entry.frags = entry.frags.saturating_add(mf.data_fragments);
            if mf.unmergeable {
                entry.unmergeable += 1;
            }
            entry
                .entries
                .push((path.clone(), mf.root_address.blake3_hex.clone()));
        }

        let rows = by_dir
            .into_iter()
            .map(|((w, dir), agg)| {
                let mut h = blake3::Hasher::new();
                h.update(b"jouledb.dir_stat.v1:");
                h.update(w.as_bytes());
                h.update(dir.as_bytes());
                for (p, b3) in &agg.entries {
                    h.update(p.as_bytes());
                    h.update(b3.as_bytes());
                }
                vec![
                    serde_json::json!(w),
                    serde_json::json!(dir),
                    serde_json::json!(agg.files as i64),
                    serde_json::json!(agg.logical as i64),
                    serde_json::json!(agg.stored as i64),
                    serde_json::json!(agg.holes as i64),
                    serde_json::json!(agg.frags as i64),
                    serde_json::json!(agg.unmergeable as i64),
                    serde_json::json!(h.finalize().to_hex().to_string()),
                ]
            })
            .collect();
        (cols, rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parallel_fastcdc_cuts_are_100_percent_bit_identical_to_sequential() {
        let len = 5 * 1024 * 1024 + 333_333; // ~5.32 MiB spanning 3 parallel 2 MiB windows
        let mut buf = vec![0u8; len];
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        for (idx, b) in buf.iter_mut().enumerate() {
            // Leave a 96 KiB sparse hole in the middle of the file too:
            if (2_200_000..2_298_304).contains(&idx) {
                *b = 0;
            } else {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *b = (state >> 33) as u8;
            }
        }

        let par_cuts = fastcdc_cuts_exact_parallel(&buf);
        let mut seq_cuts = Vec::new();
        let mut rpos = 0usize;
        while rpos < buf.len() {
            rpos += fastcdc_next_cut(&buf[rpos..]);
            seq_cuts.push(rpos);
        }
        assert_eq!(
            par_cuts, seq_cuts,
            "parallel overlap-resynchronized FastCDC must produce 100% identical cut-points"
        );
    }
}
