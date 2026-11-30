#![cfg_attr(not(test), deny(clippy::unwrap_used))]

//! # Amorphic Database
//!
//! A database without fixed structure. Data exists in a hyperdimensional hologram
//! and materializes into the structure you need at query time.
//!
//! ## The Core Insight
//!
//! Traditional databases force you to choose a structure upfront:
//! - Relational: Tables with fixed schemas
//! - Document: JSON-like nested structures
//! - Graph: Nodes and edges
//! - Vector: Embeddings for similarity
//! - Time-series: Timestamped sequences
//!
//! **Amorphic** stores data as hyperdimensional holograms that contain ALL potential
//! structures simultaneously. Your query determines what form the data takes.
//!
//! ```text
//!                     ┌─────────────────┐
//!                     │  HDC Hologram   │
//!                     │  (Amorphic)     │
//!                     └────────┬────────┘
//!                              │
//!          ┌───────────────────┼───────────────────┐
//!          │                   │                   │
//!          ▼                   ▼                   ▼
//!    ┌──────────┐       ┌──────────┐       ┌──────────┐
//!    │Relational│       │  Graph   │       │  Vector  │
//!    │   View   │       │   View   │       │   View   │
//!    └──────────┘       └──────────┘       └──────────┘
//! ```
//!
//! ## Quick Start
//!
//! ```rust,ignore
//! use joule_db_amorphic::{AmorphicStore, Query};
//!
//! let mut store = AmorphicStore::new();
//!
//! // Ingest data - any format
//! store.ingest_json(r#"{"name": "Alice", "age": 30, "friends": ["Bob"]}"#)?;
//! store.ingest_row(&["name", "age"], &["Bob", "25"])?;
//! store.ingest_edge("Alice", "KNOWS", "Bob")?;
//!
//! // Query as relational
//! let rows = store.query_sql("SELECT name WHERE age > 25")?;
//!
//! // Query as graph (same data!)
//! let paths = store.query_graph("Alice", "KNOWS", 2)?;
//!
//! // Query as vector (same data!)
//! let similar = store.query_similar("Alice", 5)?;
//! ```

use joule_db_hdc::{BinaryHV, BundleAccumulator, DistanceMetric, HNSWIndex};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use std::collections::{BTreeMap, HashMap};
use thiserror::Error;

// GPU acceleration module
pub mod gpu;
/// Programmable user-authored semantic morphing rules & algebraic VSA role unbinding.
pub mod morph_rules;
/// Bounded-memory multi-gigabyte streaming amorphous continuum & LSH hologram index.
pub mod streaming_continuum;
/// Un-Siloed Amorphous Semantic Continuum (`AmorphicSemanticContinuum`, `SemanticHologram10K`).
pub mod unsilo;
/// Scholar × JouleDB Morphic Claim & Seam Persistence Layer (`MorphicClaimStore`, `FiveAxisHologram`).
pub mod scholar_morphic;
pub use scholar_morphic::{
    AttractorSubBasin, AxisRole, BilibiliSeamPacket, DEFAULT_MAX_ATOMS_PER_SUBBASIN,
    DanmakuXmlEvent, DeformableAttractorBasin, DistinctionOutcome, DistinguishedClaim,
    FiveAxisHologram, HOLOGRAM_BITS, HOLOGRAM_BYTES, HOLOGRAM_WORDS, ModalityTag, MorphicAddress,
    MorphicClaimAtom, MorphicClaimLeaf, MorphicClaimStore, MorphicFootprint, MorphicQuery,
    PodcastTranscriptSegment, PodcastWaiSeamPacket, SpatialLocator, StancePolarity,
};
/// Deformable Attractor Landscape, 4-Axis Cross-Domain Separability, Gravity-Well Seams &
/// `PricePerDistinctionReceipt` (`Scholar × JouleDB` native searchable world substrate).
pub mod morphic_distinction;

// Batch feature serving for content recommendation
pub mod batch;
pub use batch::{BatchFeatureRequest, BatchFeatureResponse, BatchGetRequest, BatchGetResponse};

// Content event schema and user profile management
pub mod events;
pub use events::{ContentEvent, EventProcessor, UserProfile, UserStats};

// Trending/hot-content index with time-decayed scoring
pub mod trending;
pub use trending::{TrendWindow, TrendingIndex, TrendingItem};

// Content moderation workflow (trust & safety)
pub mod moderation;
pub use moderation::{
    FlaggedItem, ModerationAction, ModerationMatch, ModerationPolicy, ModerationQueue, ReviewStatus,
};

// ContentID: live fingerprint matching for copyright detection
pub mod content_id;
pub use content_id::{ContentIdIndex, ContentMatch, ContentReference, MatchPolicy};

// Temporal field validity for rights/licensing
pub mod temporal_fields;
pub use temporal_fields::{TemporalField, TemporalStore};

// JouleDB CDN — broadcast and streaming protocol adapters
pub mod cdn;

// JouleDB AI — tiered inference runtime (holographic → embedded → local → frontier)
pub mod ai;
pub use ai::{AiReceipt, InferenceTier, JouleDbAi, TierConstraints};

// Authentication & authorization — token-based auth with RBAC
pub mod auth;
pub use auth::{AuthStore, Identity, Operation, Permission, Role};

// Multi-tenancy — tenant isolation at storage layer
pub mod tenant;
pub use tenant::{MultiTenantStore, TenantConfig, TenantStats, TenantStatus};

// Module persistence — checkpoint/restore for all content infrastructure modules
pub mod persistence;
pub use persistence::{CheckpointManager, Persistable};

// Hologram delta sync for edge replication + client cache
pub mod hologram_sync;
pub use hologram_sync::{CatalogEntry, CatalogSync, HologramDelta};

// VoIP: voiceprint store, call quality analytics, CDR, deepfake detection
pub mod voiceprint;
pub use voiceprint::{
    CallDetailRecord, CallDirection, CallQualityMetrics, SyntheticRisk, VerificationResult,
    VoiceFeatures, Voiceprint, VoiceprintStore,
};

// Semantic hybrid search (vector + keyword + metadata fusion)
pub mod hybrid_search;
pub use hybrid_search::{HybridQuery, HybridResult, hybrid_search};

// Accessibility infrastructure (captions, scoring, epilepsy detection)
pub mod accessibility;
pub use accessibility::{
    AccessibilityGrade, AccessibilityScore, Caption, CaptionSource, CaptionStore, CaptionTrack,
    EpilepsyRisk,
};

// Distribution manifest system (multi-platform syndication)
pub mod distribution;
pub use distribution::{
    DistributionManager, DistributionManifest, DistributionStatus, PlatformDistribution,
};

// Selective replication + edge query routing
pub mod selective_replication;
pub use selective_replication::{ContentFilter, EdgeRouter, QueryRoute, ReplicationPolicy};

pub use gpu::{GpuContext, GpuVectorStore};

// Tiered storage module (memory -> mmap -> disk)
pub mod tiered;
pub use tiered::{StorageTier, TieredConfig, TieredStats, TieredStore};

// Entropy-based auto-partitioning module
pub mod partition;
pub use partition::{
    BIT_ENTROPY_THRESHOLD,
    HologramHealth,
    MAX_PARTITIONS_WARNING,
    Partition,
    PartitionConfig,
    PartitionEvent,
    PartitionEventType,
    PartitionHealthStatus,
    PartitionManager,
    PartitionManagerStats,
    PartitionedAmorphicStore,
    RETRIEVAL_PROBABILITY_THRESHOLD,
    RoutingStrategy,
    SNR_THRESHOLD,
    ShardConfig,
    // Fine-grained concurrency
    ShardedAmorphicStore,
    ShardedStoreStats,
    TARGET_PARTITION_SIZE,
};

// Platform detection and optimization module
pub mod platform;
pub use platform::{
    CpuArch, ParallelConfig, PlatformCapabilities, SimdCapabilities, SimdLevel,
    hamming_distance_optimized, hamming_distances_batch_optimized, hamming_top_k_optimized,
    parallel_map, parallel_reduce, platform,
};

// Columnar projections for OLAP analytics
pub mod columnar;
pub use columnar::{
    Column, ColumnStats, ColumnarStats, ColumnarStore, GroupAggregates, JoinResult,
};

// Query optimizer for cost-based decisions
pub mod optimizer;
pub use optimizer::{
    AggregateFunc,
    ColumnCostStats,
    JoinType,
    // Logical planning
    LogicalPlan,
    LogicalPlanBuilder,
    OptimizerStats,
    // Physical planning
    PhysicalPlan,
    PlanStep,
    Predicate,
    QueryOptimizer,
    QueryPlan,
    // Rule-based optimizer
    RuleBasedOptimizer,
    SortOrder,
};

// Memory manager with eviction policies
pub mod memory;
pub use memory::{
    AutoEvictionConfig,
    EvictionCandidate,
    EvictionPolicy,
    EvictionResult,
    ManagedStore,
    ManagedStoreBuilder,
    ManagedStoreStats,
    MemoryEstimator,
    // Auto-eviction integration
    MemoryManagedStore,
    MemoryManager,
    MemoryStats,
    StorePriority,
};

// SQL parser and executor
pub mod sql;
pub use sql::{
    CompareOp, FromClause, JoinClause, OrderByItem, SelectColumn, SelectStatement, SqlExecutor,
    SqlParser, SqlResult, SqlStatement, SqlValue, WhereClause,
};

// WAL-based durable storage module (requires "durable" feature)
#[cfg(feature = "durable")]
pub mod column_batch;
#[cfg(feature = "durable")]
pub mod durable;
#[cfg(feature = "durable")]
pub mod wal_codec;
#[cfg(feature = "durable")]
pub use durable::DurableAmorphicStore;

// MVCC transaction module (requires "durable" feature for full functionality)
#[cfg(feature = "durable")]
pub mod tx;
#[cfg(feature = "durable")]
pub use tx::{AmorphicTransaction, AmorphicTransactionManager};

// Materialized views for pre-computed aggregations
pub mod materialized;
pub use materialized::{MaterializedView, MaterializedViewManager, RefreshPolicy};

// Space-filling curves for spatial queries
pub mod spatial;
pub use spatial::{CurveType, SpatialIndex, SpatialIndexExt};

// Streaming ingestion with backpressure
pub mod streaming;
pub use streaming::{IngestItem, IngestStatus, StreamConfig, StreamMetrics, StreamingIngester};

// Knowledge Core: compressed structural skeleton of human knowledge
pub mod knowledge;

// Distributed mode with consistent hashing
pub mod distributed;
pub use distributed::{
    ConsistentHashRing, DistributedQueryResult, DistributedStore, NodeConfig, NodeId,
};

/// Ordered key for B-tree index (handles NaN properly)
#[derive(Clone, Copy, PartialEq)]
struct OrderedFloat(f64);

impl Eq for OrderedFloat {}

impl PartialOrd for OrderedFloat {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedFloat {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0
            .partial_cmp(&other.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    }
}

/// Dimension for holographic storage
pub const DIMENSION: usize = 10000;

// =============================================================================
// ENGINEERING GUARDRAILS - Capacity Limits
// =============================================================================

/// Maximum fields per record before similarity degrades significantly
/// Based on capacity theorem: P(correct) ≈ 1 - N²/D, at N=316, P≈90%
pub const MAX_FIELDS_WARNING: usize = 200;
pub const MAX_FIELDS_ERROR: usize = 316;

/// Chunk size for hierarchical bundling of high-field-count records
/// Each chunk stays well under the capacity limit for good similarity
pub const HIERARCHICAL_CHUNK_SIZE: usize = 100;

/// Maximum records before global hologram becomes unusable for similarity
/// After this, use LSH index instead of global hologram
pub const GLOBAL_HOLOGRAM_SATURATION_WARNING: usize = 200;
pub const GLOBAL_HOLOGRAM_SATURATION_LIMIT: usize = 316;

/// Health status of the store
#[derive(Debug, Clone, PartialEq)]
pub enum HealthStatus {
    /// All systems nominal
    Healthy,
    /// Approaching limits, consider mitigation
    Warning(Vec<String>),
    /// Exceeding limits, some features degraded
    Degraded(Vec<String>),
}

/// Errors from the amorphic store
#[derive(Error, Debug)]
pub enum AmorphicError {
    #[error("Ingestion failed: {0}")]
    IngestionError(String),

    #[error("Query failed: {0}")]
    QueryError(String),

    #[error("JSON parse error: {0}")]
    JsonError(#[from] serde_json::Error),

    #[error("No results found")]
    NotFound,

    #[error("Invalid query syntax: {0}")]
    InvalidQuery(String),

    // NEW: Capacity guardrails
    #[error(
        "Record has {0} fields, exceeds safe limit of {1}. Similarity matching will be degraded."
    )]
    FieldCountExceeded(usize, usize),

    #[error(
        "Store has {0} records, global hologram saturated (limit: {1}). Use LSH for similarity queries."
    )]
    HologramSaturated(usize, usize),

    #[error("Record {0} not found")]
    RecordNotFound(RecordId),

    #[error("Delete operation failed: {0}")]
    DeleteError(String),

    #[error("Concurrent access violation: {0}")]
    ConcurrencyError(String),
}

pub type AmorphicResult<T> = Result<T, AmorphicError>;

/// A record ID in the amorphic store
pub type RecordId = u64;

/// Primitive value types supported
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Array(Vec<Value>),
    Object(HashMap<String, Value>),
}

impl Value {
    /// Convert from JSON value
    pub fn from_json(json: &JsonValue) -> Self {
        match json {
            JsonValue::Null => Value::Null,
            JsonValue::Bool(b) => Value::Bool(*b),
            JsonValue::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Value::Int(i)
                } else if let Some(f) = n.as_f64() {
                    Value::Float(f)
                } else {
                    Value::Null
                }
            }
            JsonValue::String(s) => Value::String(s.clone()),
            JsonValue::Array(arr) => Value::Array(arr.iter().map(Value::from_json).collect()),
            JsonValue::Object(obj) => {
                let map: HashMap<String, Value> = obj
                    .iter()
                    .map(|(k, v)| (k.clone(), Value::from_json(v)))
                    .collect();
                Value::Object(map)
            }
        }
    }

    /// Get as string if possible
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }

    /// Get as i64 if possible
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            Value::Float(f) => Some(*f as i64),
            _ => None,
        }
    }

    /// Get as f64 if possible
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Float(f) => Some(*f),
            Value::Int(i) => Some(*i as f64),
            _ => None,
        }
    }
}

/// An amorphic record - data in its encoded form
#[derive(Clone)]
pub struct AmorphicRecord {
    /// Unique ID
    pub id: RecordId,
    /// The holographic encoding (amorphic form)
    pub hologram: BinaryHV,
    /// Field-value pairs for materialization
    fields: HashMap<String, Value>,
    /// Graph edges from this record
    edges: Vec<(String, RecordId)>, // (relation, target)
    /// Timestamp if applicable
    timestamp: Option<u64>,
}

impl AmorphicRecord {
    /// Get a field value
    pub fn get(&self, field: &str) -> Option<&Value> {
        self.fields.get(field)
    }

    /// Get all field names
    pub fn field_names(&self) -> impl Iterator<Item = &str> {
        self.fields.keys().map(|s| s.as_str())
    }

    /// Iterate over field name-value pairs
    pub fn fields_iter(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.fields.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Get edges
    pub fn edges(&self) -> &[(String, RecordId)] {
        &self.edges
    }
}

/// Query result that can be viewed in multiple ways
pub struct QueryResult {
    records: Vec<AmorphicRecord>,
}

impl QueryResult {
    /// View as rows (relational)
    pub fn as_rows(&self, columns: &[&str]) -> Vec<Vec<Option<Value>>> {
        self.records
            .iter()
            .map(|r| columns.iter().map(|c| r.fields.get(*c).cloned()).collect())
            .collect()
    }

    /// View as JSON documents
    pub fn as_documents(&self) -> Vec<HashMap<String, Value>> {
        self.records.iter().map(|r| r.fields.clone()).collect()
    }

    /// View as graph edges
    pub fn as_edges(&self) -> Vec<(RecordId, String, RecordId)> {
        self.records
            .iter()
            .flat_map(|r| {
                r.edges
                    .iter()
                    .map(|(rel, target)| (r.id, rel.clone(), *target))
            })
            .collect()
    }

    /// Get record count
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Get records
    pub fn records(&self) -> &[AmorphicRecord] {
        &self.records
    }

    /// Consume and return records (for aggregation)
    pub fn into_records(self) -> Vec<AmorphicRecord> {
        self.records
    }
}

/// Result of a holographic join operation.
///
/// Contains the XOR-joined hologram (for further similarity queries)
/// and merged materialized fields (for human-readable output).
#[derive(Debug, Clone)]
pub struct HolographicJoinResult {
    /// The joined hologram: left.hologram ⊗ right.hologram.
    /// Can be used for further similarity searches or joins.
    pub joined_hologram: BinaryHV,
    /// Merged fields from both records (right fields prefixed with "right.").
    pub merged_fields: HashMap<String, Value>,
    /// Quality of the join (similarity of join field values, 0.0-1.0).
    pub join_quality: f32,
    /// ID of the left record.
    pub left_id: RecordId,
    /// ID of the right record.
    pub right_id: RecordId,
}

/// Number of LSH hash tables for approximate similarity search
const LSH_NUM_TABLES: usize = 32;
/// Number of bits sampled per LSH hash table (fewer bits = more collisions = more candidates)
const LSH_BITS_PER_TABLE: usize = 12;
/// Minimum number of tables a candidate must appear in (higher = more selective)
const LSH_MIN_TABLES: usize = 4;

/// HNSW default parameters
const HNSW_MAX_CONNECTIONS: usize = 16;
const HNSW_EF_CONSTRUCTION: usize = 200;
const HNSW_EF_SEARCH: usize = 50;

/// Similarity index strategy for approximate nearest neighbor queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexStrategy {
    /// Locality-Sensitive Hashing only (O(1) lookup, lower recall).
    Lsh,
    /// Hierarchical Navigable Small World graph only (O(log n), higher recall).
    Hnsw,
    /// LSH for fast candidate generation, HNSW for accurate re-ranking.
    Hybrid,
}

impl Default for IndexStrategy {
    fn default() -> Self {
        IndexStrategy::Hybrid
    }
}

/// The global hologram as a list of bundles. A single superposition of N
/// random hypervectors stops being decodable past ~sqrt(D) items
/// (GLOBAL_HOLOGRAM_SATURATION_LIMIT), so records go into the newest segment
/// until it is full and a fresh segment opens. Each record's segment is
/// remembered, so updates and deletes subtract exactly.
///
/// Adds are off the write path: ingest records the (segment, vector) pair,
/// and pending vectors are folded in with [`BundleAccumulator::add_batch`]
/// every `FLUSH_AT` records, or before any read of the hologram. Readers
/// always see every committed record, and the primary record store never
/// waits on this.
pub struct SegmentedHologram {
    inner: std::sync::Mutex<HoloInner>,
}

#[derive(Clone)]
struct HoloInner {
    segments: Vec<BundleAccumulator>,
    counts: Vec<usize>,
    of: HashMap<RecordId, usize>,
    pending: Vec<(usize, BinaryHV)>,
    /// Bumped on every add/remove/replace: a cheap "records changed" token
    generation: u64,
}

const FLUSH_AT: usize = 1024;

impl HoloInner {
    fn flush(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let mut pending = std::mem::take(&mut self.pending);
        pending.sort_by_key(|(s, _)| *s);
        for group in pending.chunk_by(|a, b| a.0 == b.0) {
            let hvs: Vec<&BinaryHV> = group.iter().map(|(_, h)| h).collect();
            self.segments[group[0].0].add_batch(&hvs);
        }
    }
}

impl std::fmt::Debug for SegmentedHologram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let g = self.lock();
        f.debug_struct("SegmentedHologram")
            .field("segments", &g.segments.len())
            .field("pending", &g.pending.len())
            .finish()
    }
}

impl Clone for SegmentedHologram {
    fn clone(&self) -> Self {
        Self {
            inner: std::sync::Mutex::new(self.lock().clone()),
        }
    }
}

impl Default for SegmentedHologram {
    fn default() -> Self {
        Self::new()
    }
}

impl SegmentedHologram {
    pub fn new() -> Self {
        Self {
            inner: std::sync::Mutex::new(HoloInner {
                segments: vec![BundleAccumulator::new(DIMENSION)],
                counts: vec![0],
                of: HashMap::new(),
                pending: Vec::new(),
                generation: 0,
            }),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HoloInner> {
        // a poisoned lock still holds consistent counters (no partial adds)
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn inner_mut(&mut self) -> &mut HoloInner {
        self.inner.get_mut().unwrap_or_else(|e| e.into_inner())
    }

    pub fn add(&mut self, id: RecordId, hv: &BinaryHV) {
        let g = self.inner_mut();
        g.generation += 1;
        let s = match g.of.get(&id) {
            // re-ingest of an existing id lands in the same segment
            Some(&s) => s,
            None => {
                if *g.counts.last().unwrap_or(&usize::MAX) >= GLOBAL_HOLOGRAM_SATURATION_LIMIT {
                    g.segments.push(BundleAccumulator::new(DIMENSION));
                    g.counts.push(0);
                }
                let s = g.segments.len() - 1;
                g.counts[s] += 1;
                g.of.insert(id, s);
                s
            }
        };
        g.pending.push((s, hv.clone()));
        if g.pending.len() >= FLUSH_AT {
            g.flush();
        }
    }

    pub fn remove(&mut self, id: RecordId, hv: &BinaryHV) {
        let g = self.inner_mut();
        g.generation += 1;
        g.flush();
        if let Some(s) = g.of.remove(&id) {
            g.segments[s].subtract(hv);
            g.counts[s] = g.counts[s].saturating_sub(1);
        }
    }

    /// Remove many records at once. A segment that loses all its records is
    /// reset in O(D) instead of subtracting each one, so dropping a bulk-
    /// loaded table costs O(segments); partly emptied segments subtract
    /// their records, in parallel across segments.
    pub fn remove_batch(&mut self, items: Vec<(RecordId, BinaryHV)>) {
        use rayon::prelude::*;
        if items.is_empty() {
            return;
        }
        let g = self.inner_mut();
        g.generation += 1;
        g.flush();
        let mut per: HashMap<usize, Vec<BinaryHV>> = HashMap::new();
        for (id, hv) in items {
            if let Some(s) = g.of.remove(&id) {
                per.entry(s).or_default().push(hv);
            }
        }
        let counts = &mut g.counts;
        let mut work: Vec<(usize, Vec<BinaryHV>, bool)> = per
            .into_iter()
            .map(|(s, hvs)| {
                let empty = hvs.len() >= counts[s];
                counts[s] = counts[s].saturating_sub(hvs.len());
                (s, hvs, empty)
            })
            .collect();
        work.sort_unstable_by_key(|w| w.0);
        let segs: Vec<(usize, BundleAccumulator)> = {
            let segments = &g.segments;
            work.par_iter_mut()
                .map(|(s, hvs, empty)| {
                    if *empty {
                        (*s, BundleAccumulator::new(DIMENSION))
                    } else {
                        let mut acc = segments[*s].clone();
                        for hv in hvs.iter() {
                            acc.subtract(hv);
                        }
                        (*s, acc)
                    }
                })
                .collect()
        };
        for (s, acc) in segs {
            g.segments[s] = acc;
        }
    }

    pub fn replace(&mut self, id: RecordId, old: &BinaryHV, new: &BinaryHV) {
        let g = self.inner_mut();
        g.generation += 1;
        g.flush();
        match g.of.get(&id) {
            Some(&s) => {
                g.segments[s].subtract(old);
                g.segments[s].add(new);
            }
            None => self.add(id, new),
        }
    }

    pub fn remove_one(&mut self, id: RecordId, old: &BinaryHV) {
        let g = self.inner_mut();
        g.generation += 1;
        g.flush();
        if let Some(s) = g.of.remove(&id) {
            g.segments[s].subtract(old);
            g.counts[s] = g.counts[s].saturating_sub(1);
        }
    }

    /// The active (newest) segment, caught up.
    pub fn active(&self) -> BundleAccumulator {
        let mut g = self.lock();
        g.flush();
        g.segments
            .last()
            .cloned()
            .unwrap_or_else(|| BundleAccumulator::new(DIMENSION))
    }

    pub fn generation(&self) -> u64 {
        self.lock().generation
    }

    pub fn segment_count(&self) -> usize {
        self.lock().segments.len()
    }

    pub fn active_segment_len(&self) -> usize {
        self.lock().counts.last().copied().unwrap_or(0)
    }

    pub fn segment_holograms(&self) -> Vec<BinaryHV> {
        let mut g = self.lock();
        g.flush();
        g.segments.iter().map(|s| s.threshold()).collect()
    }

    /// One summary vector: the segment itself when there is one, else the
    /// bundle of segment summaries (a hierarchical superposition).
    pub fn threshold(&self) -> BinaryHV {
        let mut g = self.lock();
        g.flush();
        if g.segments.len() == 1 {
            return g.segments[0].threshold();
        }
        let mut acc = BundleAccumulator::new(DIMENSION);
        for s in &g.segments {
            acc.add(&s.threshold());
        }
        acc.threshold()
    }
}

const VI_SHARDS: usize = 64;

/// `value hash -> ids` split into shards by the hash's top bits. Same
/// contents and per-key id order as one map; batch ingest updates the
/// shards in parallel.
/// Ids per (field, value) key. Most keys of a bulk load hold one or two
/// ids (ids, timestamps, measurements), so they stay inline: no heap
/// allocation per distinct value. High-cardinality buckets touched by
/// OLTP `UPDATE`/`DELETE` lazily promote once to a `BTreeSet` for `O(log n)`
/// removal instead of `O(n)` memmove.
#[derive(Debug, Clone)]
pub(crate) enum ValueIds {
    Small(smallvec::SmallVec<[RecordId; 2]>),
    Tree(Box<std::collections::BTreeSet<RecordId>>),
}

impl Default for ValueIds {
    #[inline]
    fn default() -> Self {
        Self::Small(smallvec::SmallVec::new())
    }
}

pub(crate) enum ValueIdsIter<'a> {
    Slice(std::slice::Iter<'a, RecordId>),
    Tree(std::collections::btree_set::Iter<'a, RecordId>),
}

impl<'a> Iterator for ValueIdsIter<'a> {
    type Item = &'a RecordId;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Slice(it) => it.next(),
            Self::Tree(it) => it.next(),
        }
    }
}

impl ValueIds {
    #[inline]
    pub(crate) fn push(&mut self, id: RecordId) {
        match self {
            Self::Small(sv) => sv.push(id),
            Self::Tree(bt) => {
                bt.insert(id);
            }
        }
    }

    #[inline]
    pub(crate) fn remove_one(&mut self, id: RecordId) {
        match self {
            Self::Small(sv) => {
                if sv.len() > 64 {
                    let bt: std::collections::BTreeSet<RecordId> =
                        sv.drain(..).filter(|&x| x != id).collect();
                    *self = Self::Tree(Box::new(bt));
                } else {
                    sv.retain(|x| *x != id);
                }
            }
            Self::Tree(bt) => {
                bt.remove(&id);
            }
        }
    }

    #[inline]
    pub(crate) fn retain<F: FnMut(&RecordId) -> bool>(&mut self, mut f: F) {
        match self {
            Self::Small(sv) => sv.retain(|x| f(&*x)),
            Self::Tree(bt) => bt.retain(|x| f(x)),
        }
    }

    #[inline]
    pub(crate) fn iter(&self) -> ValueIdsIter<'_> {
        match self {
            Self::Small(sv) => ValueIdsIter::Slice(sv.iter()),
            Self::Tree(bt) => ValueIdsIter::Tree(bt.iter()),
        }
    }
}

#[derive(Debug, Clone)]

pub(crate) struct ShardedValueIndex {
    shards: Vec<rustc_hash::FxHashMap<u64, ValueIds>>,
}

impl Default for ShardedValueIndex {
    fn default() -> Self {
        Self {
            shards: (0..VI_SHARDS).map(|_| Default::default()).collect(),
        }
    }
}

impl ShardedValueIndex {
    #[inline]
    fn shard_of(h: u64) -> usize {
        (h >> 58) as usize % VI_SHARDS
    }
    pub(crate) fn entry(&mut self, h: u64) -> std::collections::hash_map::Entry<'_, u64, ValueIds> {
        self.shards[Self::shard_of(h)].entry(h)
    }
    pub(crate) fn get(&self, h: &u64) -> Option<&ValueIds> {
        self.shards[Self::shard_of(*h)].get(h)
    }
    pub(crate) fn get_mut(&mut self, h: &u64) -> Option<&mut ValueIds> {
        self.shards[Self::shard_of(*h)].get_mut(h)
    }
    pub(crate) fn reserve(&mut self, additional: usize) {
        let per = additional / VI_SHARDS + 1;
        for m in &mut self.shards {
            m.reserve(per);
        }
    }
    pub(crate) fn len(&self) -> usize {
        self.shards.iter().map(|m| m.len()).sum()
    }
}

/// Deferred secondary/columnar index mutation queued by PostgreSQL `HOT`-style OLTP RAM commits
/// (`apply_oltp_hot_insert` / `apply_oltp_hot_update`) so `COMMIT` mutates only primary `records`
/// and `deferred` under the write lock while secondary `field_index`, `value_index`,
/// `numeric_index`, `name_to_id`, and `columnar` indexes coalesce hot-row updates and flush
/// lazily on secondary reads or write-idle catch-up.
#[derive(Debug, Clone)]
enum DeferredSecOp {
    Insert(RecordId),
    Update {
        id: RecordId,
        /// Original value prior to the first un-flushed update (`None` if the field did not exist).
        old_values: HashMap<String, Option<Value>>,
        /// Latest net value for each modified field.
        changed_updates: HashMap<String, Value>,
    },
}

/// The Amorphic Store - a database without fixed structure
pub struct AmorphicStore {
    /// The holographic superposition of all records, in segments that each
    /// stay below the single-bundle capacity
    hologram: SegmentedHologram,

    /// Bulk-ingested records whose primary data and value/field/numeric/
    /// columnar indexes are live, but whose hypervector (record hologram,
    /// global hologram, LSH, HNSW, hologram array) is still to be built by
    /// `catch_up_holograms`, in ingest order.
    deferred: std::collections::VecDeque<RecordId>,
    /// O(1) membership companion to `deferred` so OLTP `update_fields` / `delete`
    /// never scan `deferred` linearly.
    deferred_set: rustc_hash::FxHashSet<RecordId>,
    /// Queued `HOT`-style secondary/columnar index operations.
    deferred_sec_ops: Vec<DeferredSecOp>,
    /// Records with an un-flushed `DeferredSecOp::Insert` (subsequent `HOT` updates coalesce into it).
    deferred_sec_inserted: rustc_hash::FxHashSet<RecordId>,
    /// Slot index inside `deferred_sec_ops` for records with an un-flushed `DeferredSecOp::Update`.
    deferred_sec_updated: rustc_hash::FxHashMap<RecordId, usize>,

    /// Bumped whenever primary data changes without touching the hologram
    /// (deferred bulk ingest), so `generation()` still moves.
    data_generation: u64,

    /// Hologram generation bumps caused by catch-up (not data changes),
    /// excluded from `generation()` so caches keyed on it stay valid.
    catchup_generation: u64,

    /// Individual record storage (for materialization)
    pub(crate) records: rustc_hash::FxHashMap<RecordId, AmorphicRecord>,

    /// Index: field name -> records containing that field
    field_index: HashMap<String, Vec<RecordId>>,

    /// Index: value hash -> records with that value (sharded by hash so
    /// batch ingest fills shards in parallel)
    value_index: ShardedValueIndex,

    /// Graph index: source -> [(relation, target)]
    graph_index: HashMap<RecordId, Vec<(String, RecordId)>>,

    /// Reverse graph index: target -> [(relation, source)]
    reverse_graph_index: HashMap<RecordId, Vec<(String, RecordId)>>,

    /// Name-to-ID mapping for graph queries
    pub(crate) name_to_id: HashMap<String, RecordId>,

    /// B-tree index for numeric range queries: field -> (value -> record_ids)
    /// Enables O(log N) range queries instead of O(N)
    numeric_index: HashMap<String, BTreeMap<OrderedFloat, ValueIds>>,

    /// LSH hash tables for O(1) approximate similarity search
    /// Each table maps a hash (from sampled bits) to record IDs
    lsh_tables: Vec<HashMap<u64, Vec<RecordId>>>,

    /// Bit positions sampled for each LSH table
    lsh_bit_positions: Vec<Vec<usize>>,

    /// Contiguous hologram storage for cache-efficient similarity search
    /// holograms[i] corresponds to record with ID (i+1)
    hologram_array: Vec<BinaryHV>,

    /// Field vectors for encoding
    field_vectors: HashMap<String, BinaryHV>,

    /// Type vectors
    type_vectors: HashMap<String, BinaryHV>,

    /// Scalar base for numeric encoding
    scalar_base: BinaryHV,

    /// Next record ID (atomic so OLTP batches can reserve IDs without holding `AmorphicStore` write lock)
    next_id: std::sync::Arc<std::sync::atomic::AtomicU64>,

    /// RNG for vector generation
    rng: StdRng,

    /// Columnar projections for fast OLAP queries
    columnar: ColumnarStore,

    /// HNSW index for O(log n) approximate nearest neighbor search.
    /// Populated alongside LSH during ingest when strategy includes HNSW.
    hnsw_index: Option<HNSWIndex>,

    /// Active similarity index strategy
    index_strategy: IndexStrategy,
}

impl AmorphicStore {
    /// Create a new amorphic store
    pub fn new() -> Self {
        type DefaultSeedState = (
            HashMap<String, BinaryHV>,
            BinaryHV,
            Vec<Vec<usize>>,
            u64,
        );
        static DEFAULT_SEED_STATE: std::sync::OnceLock<DefaultSeedState> =
            std::sync::OnceLock::new();

        let (type_vectors_ref, scalar_base_ref, lsh_bit_positions_ref, post_seed) =
            DEFAULT_SEED_STATE.get_or_init(|| {
                let mut rng = StdRng::seed_from_u64(0xA0F0_0F1C);

                let mut type_vectors = HashMap::with_capacity(8);
                type_vectors.insert(
                    "null".to_string(),
                    BinaryHV::from_hash(b"TYPE_NULL", DIMENSION),
                );
                type_vectors.insert(
                    "bool".to_string(),
                    BinaryHV::from_hash(b"TYPE_BOOL", DIMENSION),
                );
                type_vectors.insert(
                    "int".to_string(),
                    BinaryHV::from_hash(b"TYPE_INT", DIMENSION),
                );
                type_vectors.insert(
                    "float".to_string(),
                    BinaryHV::from_hash(b"TYPE_FLOAT", DIMENSION),
                );
                type_vectors.insert(
                    "string".to_string(),
                    BinaryHV::from_hash(b"TYPE_STRING", DIMENSION),
                );
                type_vectors.insert(
                    "array".to_string(),
                    BinaryHV::from_hash(b"TYPE_ARRAY", DIMENSION),
                );
                type_vectors.insert(
                    "object".to_string(),
                    BinaryHV::from_hash(b"TYPE_OBJECT", DIMENSION),
                );
                type_vectors.insert(
                    "edge".to_string(),
                    BinaryHV::from_hash(b"TYPE_EDGE", DIMENSION),
                );

                let scalar_base = BinaryHV::random(DIMENSION, rng.random());

                let mut lsh_bit_positions = Vec::with_capacity(LSH_NUM_TABLES);
                for _ in 0..LSH_NUM_TABLES {
                    let mut positions: Vec<usize> = (0..DIMENSION).collect();
                    for i in (1..DIMENSION).rev() {
                        let j = rng.random_range(0..=i);
                        positions.swap(i, j);
                    }
                    positions.truncate(LSH_BITS_PER_TABLE);
                    positions.sort_unstable();
                    lsh_bit_positions.push(positions);
                }

                let next_rng_seed: u64 = rng.random();
                (type_vectors, scalar_base, lsh_bit_positions, next_rng_seed)
            });

        let type_vectors = type_vectors_ref.clone();
        let scalar_base = scalar_base_ref.clone();
        let lsh_bit_positions = lsh_bit_positions_ref.clone();
        let rng = StdRng::seed_from_u64(*post_seed);

        let mut lsh_tables = Vec::with_capacity(LSH_NUM_TABLES);
        for _ in 0..LSH_NUM_TABLES {
            lsh_tables.push(HashMap::new());
        }

        Self {
            hologram: SegmentedHologram::new(),
            deferred: std::collections::VecDeque::new(),
            deferred_set: Default::default(),
            deferred_sec_ops: Vec::new(),
            deferred_sec_inserted: Default::default(),
            deferred_sec_updated: Default::default(),
            data_generation: 0,
            catchup_generation: 0,
            records: Default::default(),
            field_index: HashMap::new(),
            value_index: Default::default(),
            graph_index: HashMap::new(),
            reverse_graph_index: HashMap::new(),
            name_to_id: HashMap::new(),
            numeric_index: HashMap::new(),
            lsh_tables,
            lsh_bit_positions,
            hologram_array: Vec::new(),
            field_vectors: HashMap::new(),
            type_vectors,
            scalar_base,
            next_id: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(1)),
            rng,
            columnar: ColumnarStore::new(),
            hnsw_index: None,
            index_strategy: IndexStrategy::default(),
        }
    }

    /// Create a new amorphic store with a specific index strategy.
    pub fn with_index_strategy(strategy: IndexStrategy) -> Self {
        let mut store = Self::new();
        store.index_strategy = strategy;
        // HNSW dimension = 2 * number of u64 words (each u64 split into two u32 packed as f32)
        let hnsw_dim = (DIMENSION + 63) / 64 * 2;
        if matches!(strategy, IndexStrategy::Hnsw | IndexStrategy::Hybrid) {
            store.hnsw_index = Some(HNSWIndex::with_metric(
                hnsw_dim,
                HNSW_MAX_CONNECTIONS,
                HNSW_EF_CONSTRUCTION,
                DistanceMetric::Hamming,
            ));
        }
        store
    }

    /// Enable HNSW indexing on an existing store (builds index from existing records).
    pub fn enable_hnsw(&mut self) {
        self.catch_up_holograms(usize::MAX);
        let hnsw_dim = (DIMENSION + 63) / 64 * 2;
        let mut hnsw = HNSWIndex::with_metric(
            hnsw_dim,
            HNSW_MAX_CONNECTIONS,
            HNSW_EF_CONSTRUCTION,
            DistanceMetric::Hamming,
        );
        // Backfill existing records
        for (&id, record) in &self.records {
            let packed = record.hologram.to_f32_packed();
            let _ = hnsw.insert(id.to_string(), packed);
        }
        self.hnsw_index = Some(hnsw);
        if self.index_strategy == IndexStrategy::Lsh {
            self.index_strategy = IndexStrategy::Hybrid;
        }
    }

    /// Compute LSH hash for a binary hypervector for a specific table
    fn lsh_hash(&self, hv: &BinaryHV, table_idx: usize) -> u64 {
        lsh_hash_with(&self.lsh_bit_positions[table_idx], hv)
    }

    /// Add a record to all LSH tables
    fn lsh_insert(&mut self, id: RecordId, hologram: &BinaryHV) {
        for table_idx in 0..LSH_NUM_TABLES {
            let hash = self.lsh_hash(hologram, table_idx);
            self.lsh_tables[table_idx].entry(hash).or_default().push(id);
        }
    }

    /// Get LSH candidates (records that hash to same bucket in multiple tables)
    fn lsh_candidates(&self, probe: &BinaryHV) -> Vec<RecordId> {
        // Count how many tables each candidate appears in
        let mut candidate_counts: HashMap<RecordId, usize> = HashMap::new();

        for table_idx in 0..LSH_NUM_TABLES {
            let hash = self.lsh_hash(probe, table_idx);
            if let Some(ids) = self.lsh_tables[table_idx].get(&hash) {
                for &id in ids {
                    *candidate_counts.entry(id).or_insert(0) += 1;
                }
            }
        }

        // Only return candidates that appear in at least LSH_MIN_TABLES tables
        candidate_counts
            .into_iter()
            .filter(|(_, count)| *count >= LSH_MIN_TABLES)
            .map(|(id, _)| id)
            .collect()
    }

    /// Get or create field vector
    fn get_field_vector(&mut self, field: &str) -> BinaryHV {
        if let Some(v) = self.field_vectors.get(field) {
            return v.clone();
        }
        let v = BinaryHV::from_hash(field.as_bytes(), DIMENSION);
        self.field_vectors.insert(field.to_string(), v.clone());
        v
    }

    /// Encode a value to hypervector
    fn encode_value(&mut self, value: &Value) -> BinaryHV {
        match value {
            Value::Null => self.type_vectors["null"].clone(),
            Value::Bool(b) => {
                let bool_vec = if *b {
                    BinaryHV::from_hash(b"TRUE", DIMENSION)
                } else {
                    BinaryHV::from_hash(b"FALSE", DIMENSION)
                };
                self.type_vectors["bool"].bind(&bool_vec)
            }
            Value::Int(i) => {
                // Permutation encoding for integers
                let shift = ((*i as i128 + i64::MAX as i128) % 10000) as usize;
                let int_vec = self.scalar_base.permute_words(shift);
                self.type_vectors["int"].bind(&int_vec)
            }
            Value::Float(f) => {
                let bytes = f.to_le_bytes();
                let float_vec = BinaryHV::from_hash(&bytes, DIMENSION);
                self.type_vectors["float"].bind(&float_vec)
            }
            Value::String(s) => {
                let str_vec = BinaryHV::from_hash(s.as_bytes(), DIMENSION);
                self.type_vectors["string"].bind(&str_vec)
            }
            Value::Array(arr) => {
                // Bundle array elements with position encoding
                let mut acc = BundleAccumulator::new(DIMENSION);
                for (i, v) in arr.iter().enumerate() {
                    let elem_vec = self.encode_value(v);
                    let pos_vec = self.scalar_base.permute_words(i);
                    acc.add(&elem_vec.bind(&pos_vec));
                }
                self.type_vectors["array"].bind(&acc.threshold())
            }
            Value::Object(obj) => {
                // Bundle field-value pairs
                let mut acc = BundleAccumulator::new(DIMENSION);
                for (k, v) in obj {
                    let field_vec = self.get_field_vector(k);
                    let val_vec = self.encode_value(v);
                    acc.add(&field_vec.bind(&val_vec));
                }
                self.type_vectors["object"].bind(&acc.threshold())
            }
        }
    }

    /// `encode_value` without the field-vector cache (for parallel bulk
    /// encoding). `None` for objects, whose keys need `get_field_vector`.
    fn encode_value_pure(&self, value: &Value) -> Option<BinaryHV> {
        Some(match value {
            Value::Null => self.type_vectors["null"].clone(),
            Value::Bool(b) => {
                let bool_vec = BinaryHV::from_hash(if *b { b"TRUE" } else { b"FALSE" }, DIMENSION);
                self.type_vectors["bool"].bind(&bool_vec)
            }
            Value::Int(i) => {
                let shift = ((*i as i128 + i64::MAX as i128) % 10000) as usize;
                self.type_vectors["int"].bind(&self.scalar_base.permute_words(shift))
            }
            Value::Float(f) => {
                self.type_vectors["float"].bind(&BinaryHV::from_hash(&f.to_le_bytes(), DIMENSION))
            }
            Value::String(s) => {
                self.type_vectors["string"].bind(&BinaryHV::from_hash(s.as_bytes(), DIMENSION))
            }
            Value::Array(arr) => {
                let mut acc = BundleAccumulator::new(DIMENSION);
                for (i, v) in arr.iter().enumerate() {
                    let elem_vec = self.encode_value_pure(v)?;
                    acc.add(&elem_vec.bind(&self.scalar_base.permute_words(i)));
                }
                self.type_vectors["array"].bind(&acc.threshold())
            }
            Value::Object(_) => return None,
        })
    }

    /// `encode_record` from `&self`; every field vector must already be cached.
    fn encode_record_pure(&self, fields: &HashMap<String, Value>) -> Option<BinaryHV> {
        let bound: Vec<BinaryHV> = fields
            .iter()
            .map(|(field, value)| {
                let fv = self.field_vectors.get(field)?;
                Some(fv.bind(&self.encode_value_pure(value)?))
            })
            .collect::<Option<_>>()?;
        let mut acc = BundleAccumulator::new(DIMENSION);
        acc.add_batch(&bound.iter().collect::<Vec<_>>());
        Some(acc.threshold())
    }

    /// Apply many prepared ingests at once (bulk COPY / multi-row INSERT).
    ///
    /// The primary write path only: records, field/value/numeric indexes,
    /// and columnar storage are updated here, so the rows are queryable
    /// (read-your-writes) as soon as this returns. The hypervector work
    /// (encode, global hologram, LSH, HNSW, hologram array) is queued and
    /// done in batches by `catch_up_holograms`; every mutating method that
    /// touches holograms catches up first, and callers run it (in the
    /// background or before similarity reads) to keep the index current.
    /// The end state after catch-up is identical to `apply_prepared_ingest`
    /// per row, in order.
    pub fn apply_prepared_ingest_batch(
        &mut self,
        rows: Vec<(RecordId, HashMap<String, Value>)>,
    ) -> AmorphicResult<()> {
        self.apply_prepared_ingest_batch_with(rows, |_| ())
            .map(|_| ())
    }

    /// `apply_prepared_ingest_batch`, running `side` on the rows (e.g. WAL
    /// serialization) in parallel with the index updates. Returns its result.
    pub fn apply_prepared_ingest_batch_with<R: Send>(
        &mut self,
        rows: Vec<(RecordId, HashMap<String, Value>)>,
        side: impl FnOnce(&[(RecordId, HashMap<String, Value>)]) -> R + Send,
    ) -> AmorphicResult<R> {
        use rayon::prelude::*;
        self.catch_up_secondary_indexes();
        let t_start = std::time::Instant::now();
        self.records.reserve(rows.len());
        self.value_index
            .reserve(rows.iter().map(|(_, f)| f.len()).sum());
        // numeric B-trees are per field: fill them in parallel across fields
        // (same per-key id order as the row-at-a-time path).
        // Per-field work (field index, numeric B-trees, columnar) touches
        // disjoint per-field structures: gather per field in id order, then
        // fill them in parallel. Same contents as the row-at-a-time path.
        // gather per field in parallel (one task per field name, each a
        // pass over the batch in id order): same lists as a serial pass
        let t_res = t_start.elapsed();
        // field names (few): a linear list, extended only by rows that bring
        // a new key
        // Fast path (bulk loads: every row has the first row's key set):
        // one parallel all-rows check against a hashed name set. Otherwise
        // the serial scan below, in first-seen order as before.
        let mut names: Vec<&str> = Vec::new();
        let mut name_pos: rustc_hash::FxHashMap<&str, usize> = Default::default();
        if let Some((_, first)) = rows.first() {
            for k in first.keys() {
                name_pos.insert(k.as_str(), names.len());
                names.push(k.as_str());
            }
        }
        let uniform = rows.par_iter().all(|(_, f)| {
            f.len() == names.len() && f.keys().all(|k| name_pos.contains_key(k.as_str()))
        });
        if !uniform {
            for (_, fields) in &rows {
                for k in fields.keys() {
                    if !name_pos.contains_key(k.as_str()) {
                        name_pos.insert(k.as_str(), names.len());
                        names.push(k.as_str());
                    }
                }
            }
        }
        let name_pos = &name_pos;
        // one pass per row chunk in parallel: each row's map is walked once
        // and scattered to its field's lists (no per-field hash lookups);
        // chunks are then concatenated in id order per field.
        type Gather<'a> = (
            &'a str,
            Vec<RecordId>,
            Vec<(OrderedFloat, RecordId)>,
            Vec<(RecordId, f64)>,
        );
        type Part = (
            Vec<RecordId>,
            Vec<(OrderedFloat, RecordId)>,
            Vec<(RecordId, f64)>,
        );
        let nf = names.len();
        let parts: Vec<Vec<Part>> = rows
            .par_chunks(8192)
            .map(|chunk| {
                let mut out: Vec<Part> = (0..nf)
                    .map(|_| (Vec::with_capacity(chunk.len()), Vec::new(), Vec::new()))
                    .collect();
                for (id, fields) in chunk {
                    let mut hint = 0usize;
                    for (k, value) in fields {
                        let k = k.as_str();
                        let c = if names[hint] == k { hint } else { name_pos[k] };
                        hint = if c + 1 < nf { c + 1 } else { 0 };
                        let o = &mut out[c];
                        o.0.push(*id);
                        if let Some(num) = value.as_f64() {
                            o.1.push((OrderedFloat(num), *id));
                        }
                        match value {
                            Value::Int(i) => o.2.push((*id, *i as f64)),
                            Value::Float(x) => o.2.push((*id, *x)),
                            _ => {}
                        }
                    }
                }
                out
            })
            .collect();
        let gathered: Vec<Gather> = (0..nf)
            .into_par_iter()
            .map(|c| {
                let (mut ids, mut nums, mut cs) = (
                    Vec::with_capacity(parts.iter().map(|p| p[c].0.len()).sum()),
                    Vec::new(),
                    Vec::new(),
                );
                for p in &parts {
                    ids.extend_from_slice(&p[c].0);
                    nums.extend_from_slice(&p[c].1);
                    cs.extend_from_slice(&p[c].2);
                }
                (names[c], ids, nums, cs)
            })
            .collect();
        drop(parts);
        let t_gather = t_start.elapsed();
        let mut by_field: rustc_hash::FxHashMap<&str, Vec<RecordId>> = Default::default();
        let mut numeric: rustc_hash::FxHashMap<&str, Vec<(OrderedFloat, RecordId)>> =
            Default::default();
        let mut cols: rustc_hash::FxHashMap<&str, Vec<(RecordId, f64)>> = Default::default();
        for (f, ids, nums, cs) in gathered {
            by_field.insert(f, ids);
            if !nums.is_empty() {
                numeric.insert(f, nums);
            }
            if !cs.is_empty() {
                cols.insert(f, cs);
            }
        }
        for f in by_field.keys() {
            if !self.field_index.contains_key(*f) {
                self.field_index.insert((*f).to_string(), Vec::new());
            }
        }
        for f in numeric.keys() {
            if !self.numeric_index.contains_key(*f) {
                self.numeric_index
                    .insert((*f).to_string(), Default::default());
            }
        }
        let t_pre = t_start.elapsed();
        let mut side_result = None;
        let nrows = rows.len();
        let mut shells: Vec<BinaryHV> = Vec::new();
        let mut branch_t = Default::default();
        // value hashes in parallel
        let hashes: Vec<Vec<u64>> = rows
            .par_iter()
            .map(|(_, fields)| fields.iter().map(|(f, v)| Self::hash_value(f, v)).collect())
            .collect();
        {
            // per-field structures in parallel, overlapped with the shared
            // value index / name map (disjoint fields of self)
            let (fi, ni, co) = (
                &mut self.field_index,
                &mut self.numeric_index,
                &mut self.columnar,
            );
            let (vi, names) = (&mut self.value_index, &mut self.name_to_id);
            let rows_ref = &rows;
            let hashes_ref = &hashes;
            let by_field_ref = &by_field;
            let (idx_out, side_out) = rayon::join(
                || {
                    rayon::join(
                        || {
                            let t = std::time::Instant::now();
                            rayon::join(
                                || {
                                    fi.par_iter_mut().for_each(|(f, v)| {
                                        if let Some(list) = by_field.get(f.as_str()) {
                                            v.extend_from_slice(list);
                                        }
                                    })
                                },
                                || {
                                    rayon::join(
                                        || {
                                            ni.par_iter_mut().for_each(|(f, tree)| {
                                                if let Some(list) = numeric.get(f.as_str()) {
                                                    for (k, id) in list {
                                                        tree.entry(*k).or_default().push(*id);
                                                    }
                                                }
                                            })
                                        },
                                        || co.record_batch(&cols),
                                    )
                                },
                            );
                            t.elapsed()
                        },
                        || {
                            let t = std::time::Instant::now();
                            // (hash, row) pairs bucketed by shard in
                            // parallel; each shard then appended by its own
                            // task (ids stay in row order per key)
                            // bucket by shard per row chunk in parallel;
                            // each shard then takes its buckets in chunk
                            // order (ids stay in row order per key)
                            const VI_CHUNK: usize = 4096;
                            let parts: Vec<Vec<Vec<(u64, u32)>>> = hashes_ref
                                .par_chunks(VI_CHUNK)
                                .enumerate()
                                .map(|(ci, ch)| {
                                    let mut b: Vec<Vec<(u64, u32)>> = vec![Vec::new(); VI_SHARDS];
                                    for (j, hs) in ch.iter().enumerate() {
                                        let r = (ci * VI_CHUNK + j) as u32;
                                        for &h in hs {
                                            b[ShardedValueIndex::shard_of(h)].push((h, r));
                                        }
                                    }
                                    b
                                })
                                .collect();
                            vi.shards.par_iter_mut().enumerate().for_each(|(si, m)| {
                                m.reserve(parts.iter().map(|p| p[si].len()).sum());
                                for p in &parts {
                                    for &(h, r) in &p[si] {
                                        m.entry(h).or_default().push(rows_ref[r as usize].0);
                                    }
                                }
                            });
                            // name map: only when the batch has such a field
                            if by_field_ref.contains_key("name")
                                || by_field_ref.contains_key("_name")
                            {
                                for (id, fields) in rows_ref.iter() {
                                    for (field, value) in fields.iter() {
                                        if field == "name" || field == "_name" {
                                            if let Value::String(name) = value {
                                                names.insert(name.clone(), *id);
                                            }
                                        }
                                    }
                                }
                            }
                            t.elapsed()
                        },
                    )
                },
                || {
                    rayon::join(
                        || {
                            let t = std::time::Instant::now();
                            let r = side(rows_ref);
                            (r, t.elapsed())
                        },
                        // hypervector shells (placeholder until catch-up)
                        // allocated on otherwise idle cores, overlapped with
                        // the index updates and WAL
                        || {
                            (0..nrows)
                                .into_par_iter()
                                .map(|_| BinaryHV::zeros(DIMENSION))
                                .collect::<Vec<_>>()
                        },
                    )
                },
            );
            let ((perfield, vi_t), ((side_out, side_t), hvs)) = (idx_out, side_out);
            shells = hvs;
            branch_t = (perfield, vi_t, side_t);
            side_result = Some(side_out);
        }
        let t_shell = std::time::Instant::now();
        drop(by_field);
        drop(cols);
        drop(numeric);
        drop(hashes);
        // record shells (placeholder hypervector until catch-up) in parallel
        let recs: Vec<AmorphicRecord> = rows
            .into_par_iter()
            .zip(shells.into_par_iter())
            .map(|((id, fields), hologram)| AmorphicRecord {
                id,
                hologram,
                fields,
                edges: vec![],
                timestamp: None,
            })
            .collect();
        let t_ins = std::time::Instant::now();
        self.deferred_set.reserve(recs.len());
        for rec in recs {
            self.deferred.push_back(rec.id);
            self.deferred_set.insert(rec.id);
            self.records.insert(rec.id, rec);
        }
        if std::env::var_os("JOULEDB_INGEST_TRACE").is_some() {
            let (pf, vi, wal): (
                std::time::Duration,
                std::time::Duration,
                std::time::Duration,
            ) = branch_t;
            eprintln!(
                "apply indexes+wal={:?} (pre={t_pre:?} [reserve={t_res:?} gather={t_gather:?}] per-field={pf:?} value_index={vi:?} wal={wal:?}) shells={:?} records_insert={:?}",
                t_shell - t_start,
                t_ins - t_shell,
                t_ins.elapsed()
            );
        }
        self.data_generation = self.data_generation.wrapping_add(1);
        Ok(side_result.expect("side ran"))
    }

    /// Number of `HOT`-style secondary/columnar index operations awaiting lazy catch-up.
    #[inline]
    pub fn pending_secondary_indexes(&self) -> usize {
        self.deferred_sec_ops.len()
    }

    /// Flush all queued `HOT`-style secondary/columnar index mutations (`field_index`,
    /// `value_index`, `numeric_index`, `name_to_id`, and `columnar`). Returns ops applied.
    pub fn catch_up_secondary_indexes(&mut self) -> usize {
        if self.deferred_sec_ops.is_empty() {
            return 0;
        }
        let ops = std::mem::take(&mut self.deferred_sec_ops);
        self.deferred_sec_inserted.clear();
        self.deferred_sec_updated.clear();
        let count = ops.len();

        for op in ops {
            match op {
                DeferredSecOp::Insert(id) => {
                    let Some(record) = self.records.get(&id) else {
                        continue;
                    };
                    for (field, value) in &record.fields {
                        if let Some(ids) = self.field_index.get_mut(field) {
                            ids.push(id);
                        } else {
                            self.field_index.insert(field.clone(), vec![id]);
                        }

                        let value_hash = Self::hash_value(field, value);
                        self.value_index.entry(value_hash).or_default().push(id);

                        if (field == "name" || field == "_name")
                            && let Value::String(name) = value
                        {
                            self.name_to_id.insert(name.clone(), id);
                        }

                        if let Some(num) = value.as_f64() {
                            if let Some(bt) = self.numeric_index.get_mut(field) {
                                bt.entry(OrderedFloat(num)).or_default().push(id);
                            } else {
                                let mut bt = BTreeMap::new();
                                let mut vids = ValueIds::default();
                                vids.push(id);
                                bt.insert(OrderedFloat(num), vids);
                                self.numeric_index.insert(field.clone(), bt);
                            }
                        }

                        self.columnar.record_value(field, id, value);
                    }
                }
                DeferredSecOp::Update {
                    id,
                    old_values,
                    changed_updates,
                } => {
                    if !self.records.contains_key(&id) {
                        continue;
                    }
                    let mut effective_col_updates: HashMap<String, Value> =
                        HashMap::with_capacity(changed_updates.len());
                    for (field, new_value) in changed_updates {
                        match old_values.get(&field) {
                            Some(Some(old_value)) => {
                                if old_value == &new_value {
                                    continue;
                                }
                                let old_hash = Self::hash_value(&field, old_value);
                                if let Some(ids) = self.value_index.get_mut(&old_hash) {
                                    ids.remove_one(id);
                                }
                                if let Some(old_num) = old_value.as_f64()
                                    && let Some(btree) = self.numeric_index.get_mut(&field)
                                    && let Some(ids) = btree.get_mut(&OrderedFloat(old_num))
                                {
                                    ids.remove_one(id);
                                }
                                if (field == "name" || field == "_name")
                                    && let Value::String(old_name) = old_value
                                {
                                    self.name_to_id.remove(old_name);
                                }
                            }
                            Some(None) => {
                                if let Some(ids) = self.field_index.get_mut(&field) {
                                    ids.push(id);
                                } else {
                                    self.field_index.insert(field.clone(), vec![id]);
                                }
                            }
                            None => {}
                        }

                        let new_hash = Self::hash_value(&field, &new_value);
                        self.value_index.entry(new_hash).or_default().push(id);

                        if let Some(new_num) = new_value.as_f64() {
                            if let Some(bt) = self.numeric_index.get_mut(&field) {
                                bt.entry(OrderedFloat(new_num)).or_default().push(id);
                            } else {
                                let mut bt = BTreeMap::new();
                                let mut vids = ValueIds::default();
                                vids.push(id);
                                bt.insert(OrderedFloat(new_num), vids);
                                self.numeric_index.insert(field.clone(), bt);
                            }
                        }

                        if (field == "name" || field == "_name")
                            && let Value::String(new_name) = &new_value
                        {
                            self.name_to_id.insert(new_name.clone(), id);
                        }
                        effective_col_updates.insert(field, new_value);
                    }
                    if !effective_col_updates.is_empty() {
                        self.columnar.update_values(id, &effective_col_updates);
                    }
                }
            }
        }
        count
    }

    /// Records whose hypervector work is still queued.
    pub fn pending_holograms(&self) -> usize {
        self.deferred.len()
    }

    /// Build the queued hypervectors for up to `max` deferred records
    /// (encode in parallel, then global hologram, LSH in parallel per
    /// table, HNSW, hologram array). Returns how many were processed.
    pub fn catch_up_holograms(&mut self, max: usize) -> usize {
        use rayon::prelude::*;
        self.catch_up_secondary_indexes();
        if self.deferred.is_empty() {
            return 0;
        }
        let n = max.min(self.deferred.len());
        let mut ids: Vec<RecordId> = Vec::with_capacity(n);
        for id in self.deferred.drain(..n) {
            self.deferred_set.remove(&id);
            if self.records.contains_key(&id) {
                ids.push(id);
            }
        }
        for id in &ids {
            let keys: Vec<String> = self.records[id]
                .fields
                .keys()
                .filter(|f| !self.field_vectors.contains_key(*f))
                .cloned()
                .collect();
            for f in keys {
                self.get_field_vector(&f);
            }
        }
        let holos: Vec<Option<BinaryHV>> = {
            let this = &*self;
            ids.par_iter()
                .map(|id| {
                    let fields = &this.records[id].fields;
                    if fields.len() > MAX_FIELDS_WARNING {
                        None
                    } else {
                        this.encode_record_pure(fields)
                    }
                })
                .collect()
        };
        self.apply_catch_up(ids, holos)
    }

    /// Phase 1 of a split catch-up, under a *shared* borrow (readers keep
    /// running): the next `max` deferred ids and their encodings. Returns
    /// None when a field vector must be created first (needs `&mut`; use
    /// `catch_up_holograms`). `run` executes the parallel encode, e.g.
    /// inside a small low-priority pool.
    pub fn plan_catch_up(
        &self,
        max: usize,
        run: impl FnOnce(&(dyn Fn() -> Vec<Option<BinaryHV>> + Sync)) -> Vec<Option<BinaryHV>>,
    ) -> Option<(Vec<RecordId>, Vec<Option<BinaryHV>>)> {
        self.plan_catch_up_until(max, &|| false, run)
    }

    /// `plan_catch_up` that encodes in slices of `CATCH_UP_SLICE` records and
    /// stops after the current slice once `stop()` is true (e.g. a writer is
    /// waiting for the lock the caller holds shared). The plan is then the
    /// encoded prefix, which `apply_catch_up_plan` accepts as usual.
    pub fn plan_catch_up_until(
        &self,
        max: usize,
        stop: &(dyn Fn() -> bool + Sync),
        run: impl FnOnce(&(dyn Fn() -> Vec<Option<BinaryHV>> + Sync)) -> Vec<Option<BinaryHV>>,
    ) -> Option<(Vec<RecordId>, Vec<Option<BinaryHV>>)> {
        use rayon::prelude::*;
        const CATCH_UP_SLICE: usize = 256;
        let mut ids: Vec<RecordId> = self.deferred.iter().take(max).copied().collect();
        if ids.is_empty() {
            return Some((ids, Vec::new()));
        }
        for id in &ids {
            if let Some(r) = self.records.get(id) {
                if r.fields.keys().any(|f| !self.field_vectors.contains_key(f)) {
                    return None;
                }
            }
        }
        let enc = || -> Vec<Option<BinaryHV>> {
            let mut out = Vec::with_capacity(ids.len());
            for slice in ids.chunks(CATCH_UP_SLICE) {
                if !out.is_empty() && stop() {
                    break;
                }
                out.par_extend(slice.par_iter().map(|id| match self.records.get(id) {
                    Some(r) if r.fields.len() <= MAX_FIELDS_WARNING => {
                        self.encode_record_pure(&r.fields)
                    }
                    _ => None,
                }));
            }
            out
        };
        let holos = run(&enc);
        ids.truncate(holos.len());
        Some((ids, holos))
    }

    /// Phase 2: apply a plan if the deferred queue still starts with its ids
    /// (otherwise nothing is applied and false is returned).
    pub fn apply_catch_up_plan(
        &mut self,
        ids: Vec<RecordId>,
        holos: Vec<Option<BinaryHV>>,
    ) -> bool {
        self.catch_up_secondary_indexes();
        if ids.is_empty() || !self.deferred.iter().take(ids.len()).eq(ids.iter()) {
            return false;
        }
        for id in self.deferred.drain(..ids.len()) {
            self.deferred_set.remove(&id);
        }
        let (ids, holos): (Vec<_>, Vec<_>) = ids
            .into_iter()
            .zip(holos)
            .filter(|(id, _)| self.records.contains_key(id))
            .unzip();
        self.apply_catch_up(ids, holos);
        true
    }

    fn apply_catch_up(&mut self, ids: Vec<RecordId>, holos: Vec<Option<BinaryHV>>) -> usize {
        use rayon::prelude::*;
        let gen_before = self.hologram.generation();
        let mut built: Vec<(RecordId, BinaryHV)> = Vec::with_capacity(ids.len());
        for (id, holo) in ids.into_iter().zip(holos) {
            let hologram = match holo {
                Some(h) => h,
                None => {
                    let fields = self.records[&id].fields.clone();
                    self.encode_record_hierarchical(&fields)
                }
            };
            self.hologram.add(id, &hologram);
            if let Some(ref mut hnsw) = self.hnsw_index {
                let _ = hnsw.insert(id.to_string(), hologram.to_f32_packed());
            }
            while self.hologram_array.len() < id as usize {
                self.hologram_array.push(BinaryHV::zeros(DIMENSION));
            }
            self.hologram_array[(id - 1) as usize] = hologram.clone();
            if let Some(r) = self.records.get_mut(&id) {
                r.hologram = hologram.clone();
            }
            built.push((id, hologram));
        }
        {
            let positions = &self.lsh_bit_positions;
            self.lsh_tables
                .par_iter_mut()
                .enumerate()
                .for_each(|(t, table)| {
                    for (id, hv) in &built {
                        table
                            .entry(lsh_hash_with(&positions[t], hv))
                            .or_default()
                            .push(*id);
                    }
                });
        }
        // catch-up changes no data: keep `generation()` where it was
        self.catchup_generation = self
            .catchup_generation
            .wrapping_add(self.hologram.generation().wrapping_sub(gen_before));
        built.len()
    }

    /// Field, value, name, numeric, and columnar index updates for one record.
    /// `hashes`: precomputed `hash_value` per field, in `fields` iteration order.
    fn index_primary_inner(
        &mut self,
        id: RecordId,
        fields: &HashMap<String, Value>,
        numeric: bool,
        hashes: Option<&[u64]>,
    ) {
        for (i, (field, value)) in fields.iter().enumerate() {
            match self.field_index.get_mut(field) {
                Some(v) => v.push(id),
                None => {
                    self.field_index.insert(field.clone(), vec![id]);
                }
            }
            let value_hash = match hashes {
                Some(h) => h[i],
                None => Self::hash_value(field, value),
            };
            self.value_index.entry(value_hash).or_default().push(id);
            if field == "name" || field == "_name" {
                if let Value::String(name) = value {
                    self.name_to_id.insert(name.clone(), id);
                }
            }
            if let Some(num) = value.as_f64().filter(|_| numeric) {
                if !self.numeric_index.contains_key(field) {
                    self.numeric_index.insert(field.clone(), Default::default());
                }
                if let Some(tree) = self.numeric_index.get_mut(field) {
                    tree.entry(OrderedFloat(num)).or_default().push(id);
                }
            }
            self.columnar.record_value(field, id, value);
        }
    }

    /// Allocate an id for a field map (bulk path; validates field count).
    /// Reserve `n` consecutive record ids (columnar bulk ingest or lock-free OLTP batching).
    pub fn reserve_ids(&self, n: usize) -> RecordId {
        self.next_id
            .fetch_add(n as RecordId, std::sync::atomic::Ordering::SeqCst)
    }

    /// Shared atomic handle to `next_id` for lock-free OLTP ID reservation.
    pub fn next_id_counter(&self) -> std::sync::Arc<std::sync::atomic::AtomicU64> {
        self.next_id.clone()
    }

    pub fn prepare_fields_ingest(
        &mut self,
        fields: HashMap<String, Value>,
    ) -> AmorphicResult<(RecordId, HashMap<String, Value>)> {
        if fields.len() > MAX_FIELDS_ERROR {
            return Err(AmorphicError::FieldCountExceeded(
                fields.len(),
                MAX_FIELDS_ERROR,
            ));
        }
        let id = self
            .next_id
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok((id, fields))
    }

    /// Encode a complete record
    fn encode_record(&mut self, fields: &HashMap<String, Value>) -> BinaryHV {
        let mut acc = BundleAccumulator::new(DIMENSION);
        let bound: Vec<BinaryHV> = fields
            .iter()
            .map(|(field, value)| {
                let field_vec = self.get_field_vector(field);
                let value_vec = self.encode_value(value);
                field_vec.bind(&value_vec)
            })
            .collect();
        // same counts as one add() per field, via bit-sliced counting
        acc.add_batch(&bound.iter().collect::<Vec<_>>());
        acc.threshold()
    }

    /// Encode a record using hierarchical bundling for high field counts.
    ///
    /// When a record has more fields than the bundle capacity (~316), we split
    /// the fields into chunks of HIERARCHICAL_CHUNK_SIZE (100) and encode each
    /// chunk separately. The chunk holograms are then bundled with position
    /// encoding to distinguish between chunks.
    ///
    /// This allows encoding records with thousands of fields while maintaining
    /// good similarity matching within each chunk.
    fn encode_record_hierarchical(&mut self, fields: &HashMap<String, Value>) -> BinaryHV {
        let field_count = fields.len();

        // Use standard encoding for small records
        if field_count <= MAX_FIELDS_WARNING {
            return self.encode_record(fields);
        }

        // Collect fields into a vector for chunking
        let field_vec: Vec<_> = fields.iter().collect();

        // Encode each chunk separately
        let mut chunk_holograms = Vec::new();
        let mut chunk_start = 0;

        while chunk_start < field_count {
            let chunk_end = (chunk_start + HIERARCHICAL_CHUNK_SIZE).min(field_count);
            let chunk_fields: HashMap<String, Value> = field_vec[chunk_start..chunk_end]
                .iter()
                .map(|(k, v)| ((*k).clone(), (*v).clone()))
                .collect();

            let chunk_hv = self.encode_record(&chunk_fields);
            chunk_holograms.push(chunk_hv);
            chunk_start = chunk_end;
        }

        // Bundle chunk holograms with position encoding
        // This allows distinguishing which chunk a field came from
        let mut acc = BundleAccumulator::new(DIMENSION);
        for (i, chunk_hv) in chunk_holograms.iter().enumerate() {
            // Create a position vector by permuting the scalar base
            // Different permutation amounts create orthogonal position markers
            let pos_hv = self.scalar_base.permute_words(i * HIERARCHICAL_CHUNK_SIZE);
            acc.add(&chunk_hv.bind(&pos_hv));
        }

        acc.threshold()
    }

    /// Hash a value for indexing
    /// Key of the value index: the (field, value) pair. Keying on the value
    /// alone put every row of a table in one bucket (every row carries
    /// `_table = <name>`), so a schema lookup for table `t` walked all of
    /// `t`'s rows on every INSERT, which made ingest quadratic.
    fn hash_value(field: &str, value: &Value) -> u64 {
        use std::hash::{Hash, Hasher};

        // in-memory index key only (never persisted; candidates are
        // re-checked against the value), so a fast non-keyed hash is fine
        let mut hasher = rustc_hash::FxHasher::default();
        field.hash(&mut hasher);
        match value {
            Value::Null => 0u8.hash(&mut hasher),
            Value::Bool(b) => b.hash(&mut hasher),
            Value::Int(i) => i.hash(&mut hasher),
            Value::Float(f) => f.to_bits().hash(&mut hasher),
            Value::String(s) => s.hash(&mut hasher),
            Value::Array(_) => 2u8.hash(&mut hasher), // Arrays indexed by content separately
            Value::Object(_) => 3u8.hash(&mut hasher),
        }
        hasher.finish()
    }

    /// Ingest JSON document
    pub fn ingest_json(&mut self, json: &str) -> AmorphicResult<RecordId> {
        let parsed: JsonValue = serde_json::from_str(json)?;
        let value = Value::from_json(&parsed);

        match value {
            Value::Object(fields) => self.ingest_fields(fields),
            _ => Err(AmorphicError::IngestionError(
                "Top-level JSON must be an object".to_string(),
            )),
        }
    }

    /// Ingest a row (column names + values)
    pub fn ingest_row(&mut self, columns: &[&str], values: &[&str]) -> AmorphicResult<RecordId> {
        if columns.len() != values.len() {
            return Err(AmorphicError::IngestionError(
                "Column count must match value count".to_string(),
            ));
        }

        let fields: HashMap<String, Value> = columns
            .iter()
            .zip(values.iter())
            .map(|(c, v)| {
                // Try to parse as number, fall back to string
                let value = if let Ok(i) = v.parse::<i64>() {
                    Value::Int(i)
                } else if let Ok(f) = v.parse::<f64>() {
                    Value::Float(f)
                } else if *v == "true" {
                    Value::Bool(true)
                } else if *v == "false" {
                    Value::Bool(false)
                } else if *v == "null" {
                    Value::Null
                } else {
                    Value::String(v.to_string())
                };
                (c.to_string(), value)
            })
            .collect();

        self.ingest_fields(fields)
    }

    /// Ingest a graph edge
    pub fn ingest_edge(
        &mut self,
        source: &str,
        relation: &str,
        target: &str,
    ) -> AmorphicResult<RecordId> {
        self.catch_up_holograms(usize::MAX);
        // Ensure source and target exist as records
        let source_id = self.ensure_entity(source)?;
        let target_id = self.ensure_entity(target)?;

        // Create edge record
        let mut fields = HashMap::new();
        fields.insert("_type".to_string(), Value::String("edge".to_string()));
        fields.insert("_source".to_string(), Value::String(source.to_string()));
        fields.insert("_relation".to_string(), Value::String(relation.to_string()));
        fields.insert("_target".to_string(), Value::String(target.to_string()));

        let id = self
            .next_id
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);

        let hologram = self.encode_record(&fields);

        // Add edge to graph indices
        self.graph_index
            .entry(source_id)
            .or_default()
            .push((relation.to_string(), target_id));

        self.reverse_graph_index
            .entry(target_id)
            .or_default()
            .push((relation.to_string(), source_id));

        // Update source record's edges
        if let Some(source_record) = self.records.get_mut(&source_id) {
            source_record.edges.push((relation.to_string(), target_id));
        }

        let record = AmorphicRecord {
            id,
            hologram: hologram.clone(),
            fields,
            edges: vec![],
            timestamp: None,
        };

        // Add to global hologram
        self.hologram.add(id, &hologram);
        self.records.insert(id, record);

        Ok(id)
    }

    /// Ingest with timestamp (time-series)
    pub fn ingest_timestamped(
        &mut self,
        fields: HashMap<String, Value>,
        timestamp: u64,
    ) -> AmorphicResult<RecordId> {
        self.catch_up_holograms(usize::MAX);
        let mut fields = fields;
        fields.insert("_timestamp".to_string(), Value::Int(timestamp as i64));

        let id = self.ingest_fields(fields)?;

        if let Some(record) = self.records.get_mut(&id) {
            record.timestamp = Some(timestamp);
        }

        Ok(id)
    }

    /// Core ingestion of field map
    fn ingest_fields(&mut self, fields: HashMap<String, Value>) -> AmorphicResult<RecordId> {
        self.catch_up_holograms(usize::MAX);
        // The hologram is segmented (SegmentedHologram), so no bundle ever
        // holds more than GLOBAL_HOLOGRAM_SATURATION_LIMIT records.

        let id = self
            .next_id
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);

        // Use hierarchical encoding for high-field-count records
        let field_count = fields.len();
        let hologram = if field_count > MAX_FIELDS_WARNING {
            // Hierarchical bundling handles unlimited fields
            self.encode_record_hierarchical(&fields)
        } else {
            self.encode_record(&fields)
        };

        // Update indices
        for (field, value) in &fields {
            self.field_index.entry(field.clone()).or_default().push(id);

            let value_hash = Self::hash_value(field, value);
            self.value_index.entry(value_hash).or_default().push(id);

            // Track name for graph queries
            if field == "name" || field == "_name" {
                if let Value::String(name) = value {
                    self.name_to_id.insert(name.clone(), id);
                }
            }

            // Update B-tree index for numeric values (enables O(log N) range queries)
            if let Some(num) = value.as_f64() {
                self.numeric_index
                    .entry(field.clone())
                    .or_default()
                    .entry(OrderedFloat(num))
                    .or_default()
                    .push(id);
            }

            // Record in columnar storage for fast OLAP queries
            self.columnar.record_value(field, id, value);
        }

        let record = AmorphicRecord {
            id,
            hologram: hologram.clone(),
            fields,
            edges: vec![],
            timestamp: None,
        };

        // Add to global hologram
        self.hologram.add(id, &hologram);

        // Add to LSH index for fast similarity search
        self.lsh_insert(id, &hologram);

        // Add to HNSW index if enabled
        if let Some(ref mut hnsw) = self.hnsw_index {
            let packed = hologram.to_f32_packed();
            let _ = hnsw.insert(id.to_string(), packed);
        }

        // Add to contiguous hologram array for cache-efficient similarity search
        // Ensure array is big enough (IDs are 1-based, array is 0-based)
        while self.hologram_array.len() < id as usize {
            self.hologram_array.push(BinaryHV::zeros(DIMENSION));
        }
        self.hologram_array[(id - 1) as usize] = hologram.clone();

        self.records.insert(id, record);

        Ok(id)
    }

    // ==================== PREPARE/APPLY METHODS (for WAL durability) ====================

    /// Prepare a JSON record for ingestion (parse, allocate ID, validate)
    ///
    /// Returns (id, fields) that can be logged to WAL before applying.
    /// Use with `apply_prepared_ingest()` to complete the operation.
    #[cfg(feature = "durable")]
    pub fn prepare_json_ingest(
        &mut self,
        json: &str,
    ) -> AmorphicResult<(RecordId, HashMap<String, Value>)> {
        let parsed: serde_json::Value = serde_json::from_str(json)?;
        let value = Value::from_json(&parsed);

        match value {
            Value::Object(fields) => {
                // Validate field count
                let field_count = fields.len();
                if field_count > MAX_FIELDS_ERROR {
                    return Err(AmorphicError::FieldCountExceeded(
                        field_count,
                        MAX_FIELDS_ERROR,
                    ));
                }

                // Allocate ID
                let id = self
                    .next_id
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);

                Ok((id, fields))
            }
            _ => Err(AmorphicError::IngestionError(
                "Top-level JSON must be an object".to_string(),
            )),
        }
    }

    /// Prepare a row record for ingestion (parse, allocate ID, validate)
    #[cfg(feature = "durable")]
    pub fn prepare_row_ingest(
        &mut self,
        columns: &[&str],
        values: &[&str],
    ) -> AmorphicResult<(RecordId, HashMap<String, Value>)> {
        if columns.len() != values.len() {
            return Err(AmorphicError::IngestionError(
                "Column count must match value count".to_string(),
            ));
        }

        let fields: HashMap<String, Value> = columns
            .iter()
            .zip(values.iter())
            .map(|(col, val)| (col.to_string(), Value::String(val.to_string())))
            .collect();

        // Validate field count
        let field_count = fields.len();
        if field_count > MAX_FIELDS_ERROR {
            return Err(AmorphicError::FieldCountExceeded(
                field_count,
                MAX_FIELDS_ERROR,
            ));
        }

        // Allocate ID
        let id = self
            .next_id
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);

        Ok((id, fields))
    }

    /// Apply a prepared ingest operation (after WAL logging)
    #[cfg(feature = "durable")]
    pub fn apply_prepared_ingest(
        &mut self,
        id: RecordId,
        fields: HashMap<String, Value>,
    ) -> AmorphicResult<()> {
        self.catch_up_holograms(usize::MAX);
        // Warnings for large records
        let field_count = fields.len();
        if field_count > MAX_FIELDS_WARNING {
            eprintln!(
                "⚠️  WARNING: Record has {} fields (warning threshold: {}). Similarity matching may be degraded.",
                field_count, MAX_FIELDS_WARNING
            );
        }

        let hologram = self.encode_record(&fields);

        // Update indices
        for (field, value) in &fields {
            self.field_index.entry(field.clone()).or_default().push(id);

            let value_hash = Self::hash_value(field, value);
            self.value_index.entry(value_hash).or_default().push(id);

            // Track name for graph queries
            if field == "name" || field == "_name" {
                if let Value::String(name) = value {
                    self.name_to_id.insert(name.clone(), id);
                }
            }

            // Update B-tree index for numeric values
            if let Some(num) = value.as_f64() {
                self.numeric_index
                    .entry(field.clone())
                    .or_default()
                    .entry(OrderedFloat(num))
                    .or_default()
                    .push(id);
            }

            // Record in columnar storage for fast OLAP queries
            self.columnar.record_value(field, id, value);
        }

        let record = AmorphicRecord {
            id,
            hologram: hologram.clone(),
            fields,
            edges: vec![],
            timestamp: None,
        };

        // Add to global hologram
        self.hologram.add(id, &hologram);

        // Add to LSH index
        self.lsh_insert(id, &hologram);

        // Add to HNSW index if enabled
        if let Some(ref mut hnsw) = self.hnsw_index {
            let packed = hologram.to_f32_packed();
            let _ = hnsw.insert(id.to_string(), packed);
        }

        // Add to contiguous hologram array
        while self.hologram_array.len() < id as usize {
            self.hologram_array.push(BinaryHV::zeros(DIMENSION));
        }
        self.hologram_array[(id - 1) as usize] = hologram.clone();

        self.records.insert(id, record);

        Ok(())
    }

    /// Apply a prepared ingest operation immediately to primary storage and all SQL
    /// secondary/columnar indexes while deferring hypervector/LSH/HNSW construction
    /// to background catch-up (so OLTP `INSERT` commits never stall on HDC encoding).
    #[cfg(feature = "durable")]
    pub fn apply_prepared_ingest_deferred_holo(
        &mut self,
        id: RecordId,
        fields: HashMap<String, Value>,
    ) -> AmorphicResult<()> {
        self.catch_up_secondary_indexes();
        for (field, value) in &fields {
            if let Some(ids) = self.field_index.get_mut(field) {
                ids.push(id);
            } else {
                self.field_index.insert(field.clone(), vec![id]);
            }

            let value_hash = Self::hash_value(field, value);
            self.value_index.entry(value_hash).or_default().push(id);

            if (field == "name" || field == "_name")
                && let Value::String(name) = value
            {
                self.name_to_id.insert(name.clone(), id);
            }

            if let Some(num) = value.as_f64() {
                if let Some(bt) = self.numeric_index.get_mut(field) {
                    bt.entry(OrderedFloat(num)).or_default().push(id);
                } else {
                    let mut bt = BTreeMap::new();
                    let mut vids = ValueIds::default();
                    vids.push(id);
                    bt.insert(OrderedFloat(num), vids);
                    self.numeric_index.insert(field.clone(), bt);
                }
            }

            self.columnar.record_value(field, id, value);
        }

        let record = AmorphicRecord {
            id,
            hologram: BinaryHV::zeros(0),
            fields,
            edges: vec![],
            timestamp: None,
        };
        self.deferred.push_back(id);
        self.deferred_set.insert(id);
        self.records.insert(id, record);
        self.data_generation = self.data_generation.wrapping_add(1);
        Ok(())
    }

    /// PostgreSQL `HOT`-style OLTP `INSERT`: mutates primary `records` + `deferred` in `O(1)`
    /// while queuing secondary/columnar index insertions onto `deferred_sec_ops`.
    #[cfg(feature = "durable")]
    pub fn apply_oltp_hot_insert(
        &mut self,
        id: RecordId,
        fields: HashMap<String, Value>,
    ) -> AmorphicResult<()> {
        let record = AmorphicRecord {
            id,
            hologram: BinaryHV::zeros(0),
            fields,
            edges: vec![],
            timestamp: None,
        };
        self.deferred.push_back(id);
        self.deferred_set.insert(id);
        self.records.insert(id, record);
        self.deferred_sec_inserted.insert(id);
        self.deferred_sec_ops.push(DeferredSecOp::Insert(id));
        self.data_generation = self.data_generation.wrapping_add(1);
        Ok(())
    }

    /// Apply a recovered record from WAL replay
    ///
    /// Similar to apply_prepared_ingest but allows setting edges and timestamp.
    #[cfg(feature = "durable")]
    pub fn apply_recovered_record(
        &mut self,
        id: RecordId,
        fields: HashMap<String, Value>,
        edges: Vec<(String, RecordId)>,
        timestamp: Option<u64>,
    ) -> AmorphicResult<()> {
        self.catch_up_holograms(usize::MAX);
        // Ensure next_id is beyond this recovered record
        self.next_id
            .fetch_max(id + 1, std::sync::atomic::Ordering::SeqCst);

        let hologram = self.encode_record(&fields);

        // Update indices
        for (field, value) in &fields {
            self.field_index.entry(field.clone()).or_default().push(id);

            let value_hash = Self::hash_value(field, value);
            self.value_index.entry(value_hash).or_default().push(id);

            if field == "name" || field == "_name" {
                if let Value::String(name) = value {
                    self.name_to_id.insert(name.clone(), id);
                }
            }

            if let Some(num) = value.as_f64() {
                self.numeric_index
                    .entry(field.clone())
                    .or_default()
                    .entry(OrderedFloat(num))
                    .or_default()
                    .push(id);
            }
        }

        // Update graph indices if edges present
        if !edges.is_empty() {
            self.graph_index.insert(id, edges.clone());
            for (relation, target) in &edges {
                self.reverse_graph_index
                    .entry(*target)
                    .or_default()
                    .push((relation.clone(), id));
            }
        }

        let record = AmorphicRecord {
            id,
            hologram: hologram.clone(),
            fields,
            edges,
            timestamp,
        };

        // Add to global hologram
        self.hologram.add(id, &hologram);

        // Add to LSH index
        self.lsh_insert(id, &hologram);

        // Add to HNSW index if enabled
        if let Some(ref mut hnsw) = self.hnsw_index {
            let packed = hologram.to_f32_packed();
            let _ = hnsw.insert(id.to_string(), packed);
        }

        // Add to contiguous hologram array
        while self.hologram_array.len() < id as usize {
            self.hologram_array.push(BinaryHV::zeros(DIMENSION));
        }
        self.hologram_array[(id - 1) as usize] = hologram.clone();

        self.records.insert(id, record);

        Ok(())
    }

    /// Ensure an entity exists, create if not
    fn ensure_entity(&mut self, name: &str) -> AmorphicResult<RecordId> {
        if let Some(id) = self.name_to_id.get(name) {
            return Ok(*id);
        }

        let mut fields = HashMap::new();
        fields.insert("name".to_string(), Value::String(name.to_string()));
        self.ingest_fields(fields)
    }

    // ==================== QUERY METHODS ====================

    /// Query by field existence (returns records that have this field)
    pub fn query_has_field(&self, field: &str) -> QueryResult {
        let ids = self.field_index.get(field).cloned().unwrap_or_default();
        let records: Vec<AmorphicRecord> = ids
            .iter()
            .filter_map(|id| self.records.get(id).cloned())
            .collect();
        QueryResult { records }
    }

    /// Records with `field == value`, borrowed in id order, without cloning.
    /// Table scans use this: `query_equals` clones every record (fields map
    /// plus a 10k-bit hologram), which dominated SELECT time.
    pub fn records_equal(&self, field: &str, value: &Value) -> Vec<&AmorphicRecord> {
        let value_hash = Self::hash_value(field, value);
        self.value_index
            .get(&value_hash)
            .map(|ids| {
                ids.iter()
                    .filter_map(|id| {
                        let r = self.records.get(id)?;
                        (r.fields.get(field) == Some(value)).then_some(r)
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Zero-allocation streaming visitor over records matching `field == value`
    /// (stops early if `f` returns `false`).
    #[inline]
    pub fn for_each_record_equal<F>(&self, field: &str, value: &Value, mut f: F)
    where
        F: FnMut(&AmorphicRecord) -> bool,
    {
        let value_hash = Self::hash_value(field, value);
        if let Some(ids) = self.value_index.get(&value_hash) {
            for id in ids.iter() {
                if let Some(r) = self.records.get(id)
                    && r.fields.get(field) == Some(value)
                    && !f(r)
                {
                    break;
                }
            }
        }
    }

    /// Query by exact field-value match
    pub fn query_equals(&self, field: &str, value: &Value) -> QueryResult {
        let value_hash = Self::hash_value(field, value);
        let records: Vec<AmorphicRecord> = self
            .value_index
            .get(&value_hash)
            .map(|ids| {
                ids.iter()
                    .filter_map(|id| {
                        let record = self.records.get(id)?;
                        (record.fields.get(field) == Some(value)).then(|| record.clone())
                    })
                    .collect()
            })
            .unwrap_or_default();

        QueryResult { records }
    }

    /// Query by numeric range
    /// Query by numeric range using B-tree index (O(log N) + O(k) where k = result size)
    pub fn query_range(&self, field: &str, min: f64, max: f64) -> QueryResult {
        // Use B-tree index if available (fast path)
        if let Some(btree) = self.numeric_index.get(field) {
            let min_key = OrderedFloat(min);
            let max_key = OrderedFloat(max);

            // O(log N) range query on B-tree
            let mut record_ids: Vec<RecordId> = btree
                .range(min_key..=max_key)
                .flat_map(|(_, ids)| ids.iter().copied())
                .collect();

            // Deduplicate (in case same record has multiple values)
            record_ids.sort_unstable();
            record_ids.dedup();

            let records: Vec<AmorphicRecord> = record_ids
                .iter()
                .filter_map(|id| self.records.get(id).cloned())
                .collect();

            return QueryResult { records };
        }

        // Fallback to linear scan if no B-tree index (shouldn't happen for numeric fields)
        let candidate_ids = self.field_index.get(field).cloned().unwrap_or_default();

        let records: Vec<AmorphicRecord> = candidate_ids
            .iter()
            .filter_map(|id| {
                let record = self.records.get(id)?;
                let value = record.fields.get(field)?;
                let num = value.as_f64()?;
                if num >= min && num <= max {
                    Some(record.clone())
                } else {
                    None
                }
            })
            .collect();

        QueryResult { records }
    }

    /// Query by holographic similarity (uses SIMD when available)
    pub fn query_similar(&self, probe: &BinaryHV, threshold: f32) -> QueryResult {
        let records: Vec<AmorphicRecord> = self
            .records
            .values()
            .filter(|r| r.hologram.similarity_simd(probe) >= threshold)
            .cloned()
            .collect();

        QueryResult { records }
    }

    /// Query similar to a named entity.
    ///
    /// Dispatches to HNSW (O(log n), high recall) or LSH (O(1), lower recall)
    /// based on the configured `IndexStrategy`.
    pub fn query_similar_to(&self, name: &str, k: usize) -> QueryResult {
        let source_id = match self.name_to_id.get(name) {
            Some(id) => *id,
            None => return QueryResult { records: vec![] },
        };

        // Get source hologram from contiguous array (better cache locality)
        let source_idx = (source_id - 1) as usize;
        if source_idx >= self.hologram_array.len() {
            return QueryResult { records: vec![] };
        }
        let source_hologram = &self.hologram_array[source_idx];

        // HNSW path: O(log n) with high recall
        if let Some(ref hnsw) = self.hnsw_index {
            if matches!(
                self.index_strategy,
                IndexStrategy::Hnsw | IndexStrategy::Hybrid
            ) {
                let packed = source_hologram.to_f32_packed();
                // Request k+1 since we need to exclude self
                let results = hnsw.query_with_ef(&packed, k + 1, HNSW_EF_SEARCH);

                let records: Vec<AmorphicRecord> = results
                    .into_iter()
                    .filter_map(|r| {
                        let rid: RecordId = r.id.parse().ok()?;
                        if rid == source_id {
                            return None;
                        }
                        self.records.get(&rid).cloned()
                    })
                    .take(k)
                    .collect();

                return QueryResult { records };
            }
        }

        // LSH path: O(1) candidate generation + brute-force rescore
        let candidates = self.lsh_candidates(source_hologram);

        let scored: Vec<(f32, RecordId)> = if candidates.len() >= k * 2 {
            // Fast path: only score LSH candidates
            candidates
                .into_iter()
                .filter(|&id| id != source_id && (id as usize) <= self.hologram_array.len())
                .map(|id| {
                    let idx = (id - 1) as usize;
                    let sim = self.hologram_array[idx].similarity_simd(source_hologram);
                    (sim, id)
                })
                .collect()
        } else {
            // Fallback: score all records using contiguous array
            self.hologram_array
                .iter()
                .enumerate()
                .filter(|(idx, _)| *idx != source_idx)
                .map(|(idx, hv)| {
                    let sim = hv.similarity_simd(source_hologram);
                    (sim, (idx + 1) as RecordId)
                })
                .collect()
        };

        let mut scored = scored;
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let records: Vec<AmorphicRecord> = scored
            .into_iter()
            .take(k)
            .filter_map(|(_, id)| self.records.get(&id).cloned())
            .collect();

        QueryResult { records }
    }

    /// Query similar to a probe BinaryHV using HNSW (if available) or brute-force.
    pub fn query_similar_hnsw(&self, probe: &BinaryHV, k: usize) -> QueryResult {
        if let Some(ref hnsw) = self.hnsw_index {
            let packed = probe.to_f32_packed();
            let results = hnsw.query_with_ef(&packed, k, HNSW_EF_SEARCH);

            let records: Vec<AmorphicRecord> = results
                .into_iter()
                .filter_map(|r| {
                    let rid: RecordId = r.id.parse().ok()?;
                    self.records.get(&rid).cloned()
                })
                .collect();

            return QueryResult { records };
        }

        // Fallback to threshold-based brute force
        self.query_similar(probe, 0.5)
    }

    /// Content-based media retrieval: find records similar to a media hologram.
    ///
    /// Takes a BinaryHV produced by the media domain encoder (from frequency
    /// coefficients) and finds the k most similar records in the store.
    /// Uses HNSW when available, falls back to LSH + brute-force.
    ///
    /// This is the retrieval endpoint for MediaQL queries like:
    /// `FROM amorphic.images WHERE similar_to(media('query.jpg'), threshold: 0.8)`
    pub fn query_media_similar(
        &self,
        media_hologram: &BinaryHV,
        k: usize,
        threshold: f32,
    ) -> QueryResult {
        // Use HNSW path if available (higher recall)
        if let Some(ref hnsw) = self.hnsw_index {
            let packed = media_hologram.to_f32_packed();
            let results = hnsw.query_with_ef(&packed, k, HNSW_EF_SEARCH);

            let records: Vec<AmorphicRecord> = results
                .into_iter()
                .filter_map(|r| {
                    let rid: RecordId = r.id.parse().ok()?;
                    let record = self.records.get(&rid)?;
                    // Apply threshold filter
                    let sim = record.hologram.similarity(media_hologram);
                    if sim >= threshold {
                        Some(record.clone())
                    } else {
                        None
                    }
                })
                .collect();

            return QueryResult { records };
        }

        // Fallback: threshold-based scan
        self.query_similar(media_hologram, threshold)
    }

    /// Ingest a media hologram directly (from the media ingest pipeline).
    ///
    /// Stores the hologram with associated metadata fields. The hologram
    /// was produced by `FrequencyDomainEncoder` from DCT/FFT coefficients.
    pub fn ingest_media_hologram(
        &mut self,
        hologram: BinaryHV,
        metadata: HashMap<String, Value>,
    ) -> AmorphicResult<RecordId> {
        self.catch_up_holograms(usize::MAX);
        let id = self
            .next_id
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);

        // Update standard indices from metadata
        for (field, value) in &metadata {
            self.field_index.entry(field.clone()).or_default().push(id);

            let value_hash = Self::hash_value(field, value);
            self.value_index.entry(value_hash).or_default().push(id);

            if field == "name" || field == "_name" {
                if let Value::String(name) = value {
                    self.name_to_id.insert(name.clone(), id);
                }
            }

            if let Some(num) = value.as_f64() {
                self.numeric_index
                    .entry(field.clone())
                    .or_default()
                    .entry(OrderedFloat(num))
                    .or_default()
                    .push(id);
            }

            self.columnar.record_value(field, id, value);
        }

        let record = AmorphicRecord {
            id,
            hologram: hologram.clone(),
            fields: metadata,
            edges: vec![],
            timestamp: None,
        };

        self.hologram.add(id, &hologram);
        self.lsh_insert(id, &hologram);

        if let Some(ref mut hnsw) = self.hnsw_index {
            let packed = hologram.to_f32_packed();
            let _ = hnsw.insert(id.to_string(), packed);
        }

        while self.hologram_array.len() < id as usize {
            self.hologram_array.push(BinaryHV::zeros(DIMENSION));
        }
        self.hologram_array[(id - 1) as usize] = hologram;

        self.records.insert(id, record);
        Ok(id)
    }

    /// Ingest a CLIP/DINOv2/SigLIP embedding directly.
    ///
    /// Converts a float embedding vector to a BinaryHV hologram via random hyperplane
    /// projection (Johnson-Lindenstrauss), which preserves cosine similarity structure.
    /// Hamming distance on the binary vector approximates angular distance on the original.
    ///
    /// Also stores the original f32 vector in metadata for precise re-ranking.
    ///
    /// This is the primary ingest path for content providers using learned embeddings
    /// from foundation models.
    pub fn ingest_embedding(
        &mut self,
        embedding: &[f32],
        mut metadata: HashMap<String, Value>,
    ) -> AmorphicResult<RecordId> {
        self.catch_up_holograms(usize::MAX);
        // Random hyperplane projection: preserves cosine similarity as Hamming distance.
        // Seed is fixed so the same projection matrix is used for all embeddings
        // (required for similarity to be meaningful across records).
        const PROJECTION_SEED: u64 = 0xDB_E0BE_D9B0_0001;
        let hologram = BinaryHV::from_embedding(embedding, DIMENSION, PROJECTION_SEED);

        // Store original embedding dimensions in metadata for re-ranking
        metadata.insert(
            "_embedding_dim".to_string(),
            Value::Int(embedding.len() as i64),
        );

        self.ingest_media_hologram(hologram, metadata)
    }

    /// GPU-accelerated similarity search
    ///
    /// Uses WebGPU to compute all similarities in parallel, achieving
    /// ~10x speedup for large datasets (10K+ vectors).
    pub fn query_similar_to_gpu(&self, name: &str, k: usize, gpu: &gpu::GpuContext) -> QueryResult {
        let source_id = match self.name_to_id.get(name) {
            Some(id) => *id,
            None => return QueryResult { records: vec![] },
        };

        let source_idx = (source_id - 1) as usize;
        if source_idx >= self.hologram_array.len() {
            return QueryResult { records: vec![] };
        }
        let source_hologram = &self.hologram_array[source_idx];

        // Compute all similarities on GPU in parallel
        let similarities = match gpu.compute_similarities(source_hologram, &self.hologram_array) {
            Ok(sims) => sims,
            Err(_) => {
                // Fall back to CPU on GPU error
                return self.query_similar_to(name, k);
            }
        };

        // Convert to scored pairs (skip self)
        let mut scored: Vec<(u32, RecordId)> = similarities
            .into_iter()
            .enumerate()
            .filter(|(idx, _)| *idx != source_idx)
            .map(|(idx, sim)| (sim, (idx + 1) as RecordId))
            .collect();

        // Sort by similarity (descending)
        scored.sort_by(|a, b| b.0.cmp(&a.0));

        // Return top k records
        let records: Vec<AmorphicRecord> = scored
            .into_iter()
            .take(k)
            .filter_map(|(_, id)| self.records.get(&id).cloned())
            .collect();

        QueryResult { records }
    }

    /// Upload vectors to GPU for fast repeated queries
    ///
    /// Call this once, then use `query_similar_to_gpu_fast` for fast queries.
    /// This avoids re-uploading 10K vectors on each query.
    pub fn create_gpu_store(&self, gpu: &gpu::GpuContext) -> AmorphicResult<gpu::GpuVectorStore> {
        gpu::GpuVectorStore::upload(gpu, &self.hologram_array)
    }

    /// Fast GPU similarity search using pre-uploaded vectors
    ///
    /// ~5-10x faster than `query_similar_to_gpu` because vectors don't need re-uploading.
    /// First call `create_gpu_store()` once, then use this for repeated queries.
    pub fn query_similar_to_gpu_fast(
        &self,
        name: &str,
        k: usize,
        gpu: &gpu::GpuContext,
        store: &gpu::GpuVectorStore,
    ) -> QueryResult {
        let source_id = match self.name_to_id.get(name) {
            Some(id) => *id,
            None => return QueryResult { records: vec![] },
        };

        let source_idx = (source_id - 1) as usize;
        if source_idx >= self.hologram_array.len() {
            return QueryResult { records: vec![] };
        }
        let source_hologram = &self.hologram_array[source_idx];

        // Compute all similarities on GPU using pre-uploaded vectors
        let similarities = match gpu.compute_similarities_fast(source_hologram, store) {
            Ok(sims) => sims,
            Err(_) => {
                // Fall back to CPU on GPU error
                return self.query_similar_to(name, k);
            }
        };

        // Convert to scored pairs (skip self)
        let mut scored: Vec<(u32, RecordId)> = similarities
            .into_iter()
            .enumerate()
            .filter(|(idx, _)| *idx != source_idx)
            .map(|(idx, sim)| (sim, (idx + 1) as RecordId))
            .collect();

        // Sort by similarity (descending)
        scored.sort_by(|a, b| b.0.cmp(&a.0));

        // Return top k records
        let records: Vec<AmorphicRecord> = scored
            .into_iter()
            .take(k)
            .filter_map(|(_, id)| self.records.get(&id).cloned())
            .collect();

        QueryResult { records }
    }

    /// Graph traversal query
    pub fn query_graph(&self, start: &str, relation: &str, depth: usize) -> QueryResult {
        let start_id = match self.name_to_id.get(start) {
            Some(id) => *id,
            None => return QueryResult { records: vec![] },
        };

        let mut visited = std::collections::HashSet::new();
        let mut frontier = vec![start_id];
        let mut results = Vec::new();

        for _ in 0..depth {
            let mut next_frontier = Vec::new();

            for id in frontier {
                if visited.contains(&id) {
                    continue;
                }
                visited.insert(id);

                if let Some(record) = self.records.get(&id) {
                    results.push(record.clone());
                }

                if let Some(edges) = self.graph_index.get(&id) {
                    for (rel, target) in edges {
                        if rel == relation || relation == "*" {
                            if !visited.contains(target) {
                                next_frontier.push(*target);
                            }
                        }
                    }
                }
            }

            frontier = next_frontier;
            if frontier.is_empty() {
                break;
            }
        }

        QueryResult { records: results }
    }

    /// Time range query
    pub fn query_time_range(&self, start: u64, end: u64) -> QueryResult {
        let records: Vec<AmorphicRecord> = self
            .records
            .values()
            .filter(|r| {
                if let Some(ts) = r.timestamp {
                    ts >= start && ts <= end
                } else {
                    false
                }
            })
            .cloned()
            .collect();

        QueryResult { records }
    }

    // ==================== HOLOGRAPHIC JOINS (SOTA Gap 4) ====================

    /// Holographic join: BIND-based join without materialization.
    ///
    /// Given two records encoded as holograms, a holographic join XORs them
    /// to produce a result hologram that directly encodes the joined attributes.
    ///
    /// Example: If `person = name ⊗ role` and `company = name ⊗ industry`,
    /// then `person ⊗ company = role ⊗ industry` — the join on "name" is
    /// a single XOR operation, with no intermediate table.
    ///
    /// # Arguments
    /// * `left_name` - Name of the left record
    /// * `right_name` - Name of the right record
    /// * `join_field` - The field to join on (used for verification, not computation)
    ///
    /// # Returns
    /// The joined hologram and the similarity score (higher = better join quality).
    pub fn holographic_join(
        &self,
        left_name: &str,
        right_name: &str,
        join_field: &str,
    ) -> AmorphicResult<HolographicJoinResult> {
        let left_id = self.name_to_id.get(left_name).ok_or_else(|| {
            AmorphicError::QueryError(format!("Record '{}' not found", left_name))
        })?;
        let right_id = self.name_to_id.get(right_name).ok_or_else(|| {
            AmorphicError::QueryError(format!("Record '{}' not found", right_name))
        })?;

        let left = self
            .records
            .get(left_id)
            .ok_or_else(|| AmorphicError::QueryError("Left record missing".into()))?;
        let right = self
            .records
            .get(right_id)
            .ok_or_else(|| AmorphicError::QueryError("Right record missing".into()))?;

        // The holographic join: XOR the two holograms.
        // Since each hologram = BUNDLE(field_i ⊗ value_i), the XOR "cancels out"
        // shared bindings (the join field) and produces the cross-product of
        // the remaining attributes.
        let joined_hologram = left.hologram.bind(&right.hologram);

        // Verify the join by checking that the join field exists in both records
        let left_has_field = left.fields.contains_key(join_field);
        let right_has_field = right.fields.contains_key(join_field);

        // Compute join quality: how well the join field values match
        let join_quality = if left_has_field && right_has_field {
            let left_val = &left.fields[join_field];
            let right_val = &right.fields[join_field];
            let left_hv = BinaryHV::from_bytes(format!("{:?}", left_val).as_bytes(), DIMENSION);
            let right_hv = BinaryHV::from_bytes(format!("{:?}", right_val).as_bytes(), DIMENSION);
            left_hv.similarity(&right_hv)
        } else {
            0.0
        };

        // Merge materialized fields (for result readability)
        let mut merged_fields = left.fields.clone();
        for (k, v) in &right.fields {
            if k != join_field {
                merged_fields
                    .entry(format!("right.{}", k))
                    .or_insert_with(|| v.clone());
            }
        }

        Ok(HolographicJoinResult {
            joined_hologram,
            merged_fields,
            join_quality,
            left_id: *left_id,
            right_id: *right_id,
        })
    }

    /// Batch holographic join: join all records from one set against another
    /// where the join field values match (above similarity threshold).
    pub fn holographic_join_batch(
        &self,
        left_ids: &[RecordId],
        right_ids: &[RecordId],
        join_field: &str,
        similarity_threshold: f32,
    ) -> Vec<HolographicJoinResult> {
        let mut results = Vec::new();

        // Encode the join field values for all records
        let left_vecs: Vec<(RecordId, Option<BinaryHV>)> = left_ids
            .iter()
            .map(|&id| {
                let hv = self.records.get(&id).and_then(|r| {
                    r.fields
                        .get(join_field)
                        .map(|v| BinaryHV::from_bytes(format!("{:?}", v).as_bytes(), DIMENSION))
                });
                (id, hv)
            })
            .collect();

        let right_vecs: Vec<(RecordId, Option<BinaryHV>)> = right_ids
            .iter()
            .map(|&id| {
                let hv = self.records.get(&id).and_then(|r| {
                    r.fields
                        .get(join_field)
                        .map(|v| BinaryHV::from_bytes(format!("{:?}", v).as_bytes(), DIMENSION))
                });
                (id, hv)
            })
            .collect();

        // Cross-match using similarity
        for (left_id, left_hv) in &left_vecs {
            let Some(lhv) = left_hv else { continue };
            for (right_id, right_hv) in &right_vecs {
                let Some(rhv) = right_hv else { continue };
                let sim = lhv.similarity(rhv);
                if sim >= similarity_threshold {
                    let left = &self.records[left_id];
                    let right = &self.records[right_id];
                    let joined_hologram = left.hologram.bind(&right.hologram);

                    let mut merged_fields = left.fields.clone();
                    for (k, v) in &right.fields {
                        if k != join_field {
                            merged_fields
                                .entry(format!("right.{}", k))
                                .or_insert_with(|| v.clone());
                        }
                    }

                    results.push(HolographicJoinResult {
                        joined_hologram,
                        merged_fields,
                        join_quality: sim,
                        left_id: *left_id,
                        right_id: *right_id,
                    });
                }
            }
        }

        results
    }

    /// Simple SQL-like query (SELECT fields WHERE field op value)
    pub fn query_sql(&self, query: &str) -> AmorphicResult<QueryResult> {
        // Very simple parser: "SELECT field1,field2 WHERE field op value"
        let query = query.trim().to_uppercase();

        // Handle SELECT * without WHERE
        if !query.contains("WHERE") {
            let records: Vec<AmorphicRecord> = self.records.values().cloned().collect();
            return Ok(QueryResult { records });
        }

        // Parse WHERE clause
        let parts: Vec<&str> = query.split("WHERE").collect();
        if parts.len() != 2 {
            return Err(AmorphicError::InvalidQuery(
                "Expected WHERE clause".to_string(),
            ));
        }

        let condition = parts[1].trim();

        // Parse condition (field op value)
        if let Some(pos) = condition.find('=') {
            let field = condition[..pos].trim().to_lowercase();
            let value_str = condition[pos + 1..]
                .trim()
                .trim_matches('\'')
                .trim_matches('"');

            // Try to parse as number or use as string
            let value = if let Ok(i) = value_str.parse::<i64>() {
                Value::Int(i)
            } else if let Ok(f) = value_str.parse::<f64>() {
                Value::Float(f)
            } else {
                Value::String(value_str.to_lowercase())
            };

            return Ok(self.query_equals(&field, &value));
        }

        if let Some(pos) = condition.find('>') {
            let field = condition[..pos].trim().to_lowercase();
            let value_str = condition[pos + 1..].trim();
            let min: f64 = value_str
                .parse()
                .map_err(|_| AmorphicError::InvalidQuery("Expected numeric value".to_string()))?;
            return Ok(self.query_range(&field, min, f64::MAX));
        }

        if let Some(pos) = condition.find('<') {
            let field = condition[..pos].trim().to_lowercase();
            let value_str = condition[pos + 1..].trim();
            let max: f64 = value_str
                .parse()
                .map_err(|_| AmorphicError::InvalidQuery("Expected numeric value".to_string()))?;
            return Ok(self.query_range(&field, f64::MIN, max));
        }

        Err(AmorphicError::InvalidQuery(
            "Unsupported query operator".to_string(),
        ))
    }

    /// Get global hologram (the amorphic state)
    pub fn hologram(&self) -> BinaryHV {
        self.hologram.threshold()
    }

    /// Get record count
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Get a record by ID
    pub fn get(&self, id: RecordId) -> Option<&AmorphicRecord> {
        self.records.get(&id)
    }

    /// Get by name
    pub fn get_by_name(&self, name: &str) -> Option<&AmorphicRecord> {
        let id = self.name_to_id.get(name)?;
        self.records.get(id)
    }

    /// Get reference to the global hologram accumulator
    ///
    /// Used by the partition module to measure hologram health metrics.
    /// The active (newest) hologram segment; see [`SegmentedHologram`].
    pub fn global_hologram(&self) -> BundleAccumulator {
        self.hologram.active()
    }

    /// Number of active clean-SNR holographic segments/shards.
    pub fn hologram_shard_count(&self) -> usize {
        self.hologram.segment_count()
    }

    /// Query maximum cosine/Hamming resonance across all clean-SNR holographic segments.
    pub fn query_sharded_hologram_resonance(&self, probe: &BinaryHV) -> f64 {
        if self.records.is_empty() {
            return 0.0;
        }
        self.hologram
            .segment_holograms()
            .iter()
            .map(|hv| hv.similarity(probe) as f64)
            .fold(0.0f64, f64::max)
    }

    /// Changes whenever a record is ingested, updated, or deleted. Caches
    /// derived from records (e.g. the server's columnar table cache) key on
    /// (generation, len).
    pub fn generation(&self) -> u64 {
        self.hologram
            .generation()
            .wrapping_add(self.data_generation)
            .wrapping_sub(self.catchup_generation)
    }

    /// Records in the active hologram segment.
    pub fn active_hologram_len(&self) -> usize {
        self.hologram.active_segment_len()
    }

    // ==================== ENGINEERING GUARDRAILS ====================

    /// Check health status of the store
    ///
    /// Returns warnings about capacity limits and degradation risks.
    pub fn health_check(&self) -> HealthStatus {
        let mut warnings = Vec::new();
        let mut degraded = Vec::new();

        // Check record count vs global hologram capacity
        let record_count = self.hologram.active_segment_len();
        if record_count >= GLOBAL_HOLOGRAM_SATURATION_LIMIT {
            degraded.push(format!(
                "Hologram segment saturated: {} records (limit: {})",
                record_count, GLOBAL_HOLOGRAM_SATURATION_LIMIT
            ));
        } else if record_count >= GLOBAL_HOLOGRAM_SATURATION_WARNING {
            warnings.push(format!(
                "Approaching hologram saturation: {} records (warning: {}, limit: {})",
                record_count, GLOBAL_HOLOGRAM_SATURATION_WARNING, GLOBAL_HOLOGRAM_SATURATION_LIMIT
            ));
        }

        // Check for any large records (by sampling)
        let large_records: Vec<RecordId> = self
            .records
            .iter()
            .filter(|(_, r)| r.fields.len() > MAX_FIELDS_WARNING)
            .map(|(id, _)| *id)
            .take(10)
            .collect();

        if !large_records.is_empty() {
            warnings.push(format!(
                "Found {} record(s) with >{}  fields (e.g., IDs: {:?}). Similarity matching degraded for these records.",
                large_records.len(), MAX_FIELDS_WARNING, large_records
            ));
        }

        if !degraded.is_empty() {
            HealthStatus::Degraded(degraded)
        } else if !warnings.is_empty() {
            HealthStatus::Warning(warnings)
        } else {
            HealthStatus::Healthy
        }
    }

    /// Get detailed statistics about the store
    /// Number of records in the store.
    pub fn record_count(&self) -> usize {
        self.records.len()
    }

    pub fn stats(&self) -> StoreStats {
        let total_fields: usize = self.records.values().map(|r| r.fields.len()).sum();
        let max_fields = self
            .records
            .values()
            .map(|r| r.fields.len())
            .max()
            .unwrap_or(0);
        let avg_fields = if self.records.is_empty() {
            0.0
        } else {
            total_fields as f64 / self.records.len() as f64
        };

        StoreStats {
            record_count: self.records.len(),
            total_fields,
            max_fields_per_record: max_fields,
            avg_fields_per_record: avg_fields,
            lsh_table_count: self.lsh_tables.len(),
            unique_field_names: self.field_index.len(),
            graph_edges: self.graph_index.values().map(|v| v.len()).sum(),
            hologram_saturation_pct: (self.hologram.active_segment_len() as f64
                / GLOBAL_HOLOGRAM_SATURATION_LIMIT as f64
                * 100.0)
                .min(100.0),
        }
    }

    /// Delete a record by ID
    ///
    /// Note: This removes from indices but cannot "subtract" from the global hologram.
    /// The global hologram retains traces of deleted records until rebuild.
    pub fn delete(&mut self, id: RecordId) -> AmorphicResult<()> {
        self.catch_up_secondary_indexes();
        let is_deferred = self.deferred_set.remove(&id);
        let record = self
            .records
            .remove(&id)
            .ok_or(AmorphicError::RecordNotFound(id))?;

        // Remove from field index
        for field in record.fields.keys() {
            if let Some(ids) = self.field_index.get_mut(field) {
                ids.retain(|&x| x != id);
            }
        }

        // Remove from value index
        for (field, value) in record.fields.iter() {
            let hash = Self::hash_value(field, value);
            if let Some(ids) = self.value_index.get_mut(&hash) {
                ids.remove_one(id);
            }
        }

        // Remove from numeric index
        for (field, value) in &record.fields {
            if let Some(num) = value.as_f64() {
                if let Some(btree) = self.numeric_index.get_mut(field) {
                    if let Some(ids) = btree.get_mut(&OrderedFloat(num)) {
                        ids.remove_one(id);
                    }
                }
            }
        }

        if !is_deferred {
            // Remove from LSH tables
            for table in &mut self.lsh_tables {
                for ids in table.values_mut() {
                    ids.retain(|&x| x != id);
                }
            }
        }

        // Remove from graph indices
        if !self.graph_index.is_empty() || !self.reverse_graph_index.is_empty() {
            self.graph_index.remove(&id);
            for edges in self.graph_index.values_mut() {
                edges.retain(|(_, target)| *target != id);
            }
            self.reverse_graph_index.remove(&id);
            for edges in self.reverse_graph_index.values_mut() {
                edges.retain(|(_, source)| *source != id);
            }
        }

        // Remove from name index
        if let Some(Value::String(name)) = record.fields.get("name") {
            self.name_to_id.remove(name);
        }
        if let Some(Value::String(name)) = record.fields.get("_name") {
            self.name_to_id.remove(name);
        }

        if is_deferred {
            self.data_generation = self.data_generation.wrapping_add(1);
        } else {
            // Clear from hologram array (set to zeros)
            if (id as usize) <= self.hologram_array.len() {
                self.hologram_array[(id - 1) as usize] = BinaryHV::zeros(DIMENSION);
            }

            // The record's segment subtracts it exactly (bundle counters are signed sums).
            self.hologram.remove(id, &record.hologram);
        }

        Ok(())
    }

    /// Delete many records with one pass over each index (DROP TABLE).
    /// Same effect as calling [`Self::delete`] per id, but records whose
    /// hypervector is still deferred are just dropped from the queue rather
    /// than encoded first, and LSH/graph/field indexes are swept once.
    /// Returns how many of `ids` existed.
    pub fn delete_batch(&mut self, ids: &[RecordId]) -> usize {
        use rustc_hash::FxHashSet;
        self.catch_up_secondary_indexes();
        let gone: FxHashSet<RecordId> = ids
            .iter()
            .copied()
            .filter(|id| self.records.contains_key(id))
            .collect();
        if gone.is_empty() {
            return 0;
        }
        let pending: FxHashSet<RecordId> = if self.deferred_set.is_empty() {
            FxHashSet::default()
        } else {
            let mut p = FxHashSet::default();
            for &id in &gone {
                if self.deferred_set.remove(&id) {
                    p.insert(id);
                }
            }
            if !p.is_empty() {
                self.deferred.retain(|id| !p.contains(id));
            }
            p
        };
        let mut fields_touched: FxHashSet<String> = FxHashSet::default();
        let mut hashes = FxHashSet::default();
        let mut numeric: HashMap<String, Vec<f64>> = HashMap::new();
        let mut any_encoded = false;
        let mut holos: Vec<(RecordId, BinaryHV)> = Vec::new();
        for id in &gone {
            let record = self.records.remove(id).expect("checked above");
            for (field, value) in record.fields.iter() {
                if !fields_touched.contains(field) {
                    fields_touched.insert(field.clone());
                }
                hashes.insert(Self::hash_value(field, value));
                if let Some(num) = value.as_f64() {
                    numeric.entry(field.clone()).or_default().push(num);
                }
            }
            if let Some(Value::String(name)) = record.fields.get("name") {
                self.name_to_id.remove(name);
            }
            if let Some(Value::String(name)) = record.fields.get("_name") {
                self.name_to_id.remove(name);
            }
            if !pending.contains(id) {
                any_encoded = true;
                let i = (*id as usize).wrapping_sub(1);
                if i < self.hologram_array.len() {
                    self.hologram_array[i] = BinaryHV::zeros(DIMENSION);
                }
                holos.push((*id, record.hologram));
            }
        }
        self.hologram.remove_batch(holos);
        for field in &fields_touched {
            if let Some(v) = self.field_index.get_mut(field) {
                v.retain(|x| !gone.contains(x));
            }
        }
        for h in &hashes {
            if let Some(v) = self.value_index.get_mut(h) {
                v.retain(|x| !gone.contains(x));
            }
        }
        for (field, nums) in &numeric {
            if let Some(btree) = self.numeric_index.get_mut(field) {
                for n in nums {
                    if let Some(v) = btree.get_mut(&OrderedFloat(*n)) {
                        v.retain(|x| !gone.contains(x));
                    }
                }
            }
        }
        if any_encoded {
            for table in &mut self.lsh_tables {
                for v in table.values_mut() {
                    v.retain(|x| !gone.contains(x));
                }
            }
        }
        if !self.graph_index.is_empty() || !self.reverse_graph_index.is_empty() {
            self.graph_index.retain(|k, _| !gone.contains(k));
            for edges in self.graph_index.values_mut() {
                edges.retain(|(_, t)| !gone.contains(t));
            }
            self.reverse_graph_index.retain(|k, _| !gone.contains(k));
            for edges in self.reverse_graph_index.values_mut() {
                edges.retain(|(_, s)| !gone.contains(s));
            }
        }
        if self.records.is_empty() {
            self.records.shrink_to_fit();
            self.hologram_array.clear();
            self.hologram_array.shrink_to_fit();
            self.deferred.shrink_to_fit();
            self.deferred_set.shrink_to_fit();
        }
        // primary data changed even if no hologram did
        self.data_generation = self.data_generation.wrapping_add(1);
        gone.len()
    }

    /// Rebuild the global hologram from scratch
    ///
    /// Use this after many deletes to clean up the global hologram.
    /// This is expensive: O(N * D) where N = records, D = dimensions.
    pub fn rebuild_hologram(&mut self) {
        self.catch_up_holograms(usize::MAX);
        self.hologram = SegmentedHologram::new();
        let mut ids: Vec<RecordId> = self.records.keys().copied().collect();
        ids.sort_unstable();
        for id in ids {
            self.hologram.add(id, &self.records[&id].hologram);
        }
        eprintln!(
            "✓ Global hologram rebuilt from {} records",
            self.records.len()
        );
    }

    /// Check if the global hologram is usable for direct similarity queries
    pub fn is_hologram_usable(&self) -> bool {
        // every segment stays below capacity
        true
    }

    /// Per-segment holograms (each a superposition of at most
    /// GLOBAL_HOLOGRAM_SATURATION_LIMIT records), for direct similarity probes.
    pub fn hologram_segments(&self) -> Vec<BinaryHV> {
        self.hologram.segment_holograms()
    }

    // ==================== INCREMENTAL UPDATES ====================

    /// Update specific fields of an existing record without full re-encoding.
    ///
    /// This is more efficient than delete + re-insert because:
    /// 1. Only the affected indices are updated
    /// 2. The record hologram is incrementally updated
    /// 3. The columnar store is updated in-place
    ///
    /// # Arguments
    /// * `id` - The record ID to update
    /// * `updates` - Map of field names to new values
    ///
    /// # Example
    /// ```ignore
    /// let mut updates = HashMap::new();
    /// updates.insert("age".to_string(), Value::Int(31));
    /// store.update_fields(id, updates)?;
    /// ```
    pub fn update_fields(
        &mut self,
        id: RecordId,
        updates: HashMap<String, Value>,
    ) -> AmorphicResult<()> {
        self.update_fields_inner(id, updates, false)
    }

    /// Update fields while deferring 10,240-bit hypervector & LSH re-encoding to
    /// `catch_up_holograms` so concurrent OLTP `UPDATE` commits never stall on HDC math.
    pub fn update_fields_deferred_holo(
        &mut self,
        id: RecordId,
        updates: HashMap<String, Value>,
    ) -> AmorphicResult<()> {
        self.update_fields_inner(id, updates, true)
    }

    /// PostgreSQL `HOT`-style OLTP `UPDATE`: updates primary `records` in-place in `O(changed_cols)`
    /// and coalesces secondary/columnar index mutations per `RecordId` inside `deferred_sec_ops`.
    #[cfg(feature = "durable")]
    pub fn apply_oltp_hot_update(
        &mut self,
        id: RecordId,
        updates: HashMap<String, Value>,
    ) -> AmorphicResult<()> {
        let is_deferred = self.deferred_set.contains(&id);
        let coalesce_into_insert = self.deferred_sec_inserted.contains(&id);
        let existing_update_slot = if coalesce_into_insert {
            None
        } else {
            self.deferred_sec_updated.get(&id).copied()
        };

        let mut new_old_values: HashMap<String, Option<Value>> =
            if coalesce_into_insert || existing_update_slot.is_some() {
                HashMap::new()
            } else {
                HashMap::with_capacity(updates.len())
            };
        let mut new_changed_updates: HashMap<String, Value> =
            if coalesce_into_insert || existing_update_slot.is_some() {
                HashMap::new()
            } else {
                HashMap::with_capacity(updates.len())
            };
        let mut slot_deltas: Vec<(String, Option<Value>, Value)> = if existing_update_slot.is_some()
        {
            Vec::with_capacity(updates.len())
        } else {
            Vec::new()
        };

        let mut any_changed = false;
        let old_hologram = {
            let record = self
                .records
                .get_mut(&id)
                .ok_or(AmorphicError::RecordNotFound(id))?;

            for (field, new_value) in updates {
                let prev_opt = record.fields.get(&field);
                if prev_opt == Some(&new_value) {
                    continue;
                }
                any_changed = true;
                if coalesce_into_insert {
                    record.fields.insert(field, new_value);
                } else if existing_update_slot.is_some() {
                    let prev_cloned = prev_opt.cloned();
                    record.fields.insert(field.clone(), new_value.clone());
                    slot_deltas.push((field, prev_cloned, new_value));
                } else {
                    let prev_cloned = prev_opt.cloned();
                    record.fields.insert(field.clone(), new_value.clone());
                    new_old_values.insert(field.clone(), prev_cloned);
                    new_changed_updates.insert(field, new_value);
                }
            }

            if !any_changed {
                return Ok(());
            }

            if is_deferred {
                BinaryHV::zeros(0)
            } else {
                std::mem::replace(&mut record.hologram, BinaryHV::zeros(0))
            }
        };

        if !is_deferred {
            if (id as usize) <= self.hologram_array.len() {
                self.hologram_array[(id - 1) as usize] = BinaryHV::zeros(0);
            }
            if !old_hologram.as_words().is_empty() {
                self.hologram.remove_one(id, &old_hologram);
                for table_idx in 0..self.lsh_bit_positions.len() {
                    let h_old = self.lsh_hash_for_table(&old_hologram, table_idx);
                    if let Some(ids) = self.lsh_tables[table_idx].get_mut(&h_old) {
                        ids.retain(|&x| x != id);
                    }
                }
            }
            if self.deferred_set.insert(id) {
                self.deferred.push_back(id);
            }
        }

        if !coalesce_into_insert {
            if let Some(slot_idx) = existing_update_slot
                && let Some(DeferredSecOp::Update {
                    old_values,
                    changed_updates,
                    ..
                }) = self.deferred_sec_ops.get_mut(slot_idx)
            {
                for (field, prev_cloned, new_val) in slot_deltas {
                    old_values.entry(field.clone()).or_insert(prev_cloned);
                    changed_updates.insert(field, new_val);
                }
            } else {
                let slot_idx = self.deferred_sec_ops.len();
                self.deferred_sec_ops.push(DeferredSecOp::Update {
                    id,
                    old_values: new_old_values,
                    changed_updates: new_changed_updates,
                });
                self.deferred_sec_updated.insert(id, slot_idx);
            }
        }
        self.data_generation = self.data_generation.wrapping_add(1);
        Ok(())
    }

    fn update_fields_inner(
        &mut self,
        id: RecordId,
        updates: HashMap<String, Value>,
        defer_holo: bool,
    ) -> AmorphicResult<()> {
        self.catch_up_secondary_indexes();
        let is_deferred = self.deferred_set.contains(&id);
        let mut changed_updates: HashMap<String, Value> = HashMap::with_capacity(updates.len());
        let (old_values, updated_fields, old_hologram) = {
            let record = self
                .records
                .get_mut(&id)
                .ok_or(AmorphicError::RecordNotFound(id))?;

            let mut old_values: HashMap<String, Value> = HashMap::new();
            for (field, new_value) in updates {
                if let Some(old_value) = record.fields.get(&field) {
                    if old_value == &new_value {
                        continue;
                    }
                    old_values.insert(field.clone(), old_value.clone());
                }
                record.fields.insert(field.clone(), new_value.clone());
                changed_updates.insert(field, new_value);
            }

            if changed_updates.is_empty() {
                return Ok(());
            }

            let updated_fields = if is_deferred || defer_holo {
                HashMap::new()
            } else {
                record.fields.clone()
            };
            let old_hologram = if is_deferred {
                BinaryHV::zeros(0)
            } else if defer_holo {
                std::mem::replace(&mut record.hologram, BinaryHV::zeros(0))
            } else {
                record.hologram.clone()
            };

            (old_values, updated_fields, old_hologram)
        };

        if is_deferred {
            self.data_generation = self.data_generation.wrapping_add(1);
        } else if defer_holo {
            if (id as usize) <= self.hologram_array.len() {
                self.hologram_array[(id - 1) as usize] = BinaryHV::zeros(0);
            }
            if !old_hologram.as_words().is_empty() {
                self.hologram.remove_one(id, &old_hologram);
                for table_idx in 0..self.lsh_bit_positions.len() {
                    let h_old = self.lsh_hash_for_table(&old_hologram, table_idx);
                    if let Some(ids) = self.lsh_tables[table_idx].get_mut(&h_old) {
                        ids.retain(|&x| x != id);
                    }
                }
            }
            if self.deferred_set.insert(id) {
                self.deferred.push_back(id);
            }
            self.data_generation = self.data_generation.wrapping_add(1);
        } else {
            let new_hologram = self.encode_record(&updated_fields);

            if let Some(record) = self.records.get_mut(&id) {
                record.hologram = new_hologram.clone();
            }

            if (id as usize) <= self.hologram_array.len() {
                self.hologram_array[(id - 1) as usize] = new_hologram.clone();
            }

            self.hologram.replace(id, &old_hologram, &new_hologram);

            let lsh_hashes_old: Vec<u64> = (0..self.lsh_bit_positions.len())
                .map(|i| self.lsh_hash_for_table(&old_hologram, i))
                .collect();
            let lsh_hashes_new: Vec<u64> = (0..self.lsh_bit_positions.len())
                .map(|i| self.lsh_hash_for_table(&new_hologram, i))
                .collect();

            for (table_idx, table) in self.lsh_tables.iter_mut().enumerate() {
                if let Some(ids) = table.get_mut(&lsh_hashes_old[table_idx]) {
                    ids.retain(|&x| x != id);
                }
                table.entry(lsh_hashes_new[table_idx]).or_default().push(id);
            }
        }

        // Update indices for changed fields only
        for (field, new_value) in &changed_updates {
            if let Some(old_value) = old_values.get(field) {
                let old_hash = Self::hash_value(field, old_value);
                if let Some(ids) = self.value_index.get_mut(&old_hash) {
                    ids.remove_one(id);
                }

                if let Some(old_num) = old_value.as_f64() {
                    if let Some(btree) = self.numeric_index.get_mut(field) {
                        if let Some(ids) = btree.get_mut(&OrderedFloat(old_num)) {
                            ids.remove_one(id);
                        }
                    }
                }
            }

            let new_hash = Self::hash_value(field, new_value);
            self.value_index.entry(new_hash).or_default().push(id);

            if let Some(new_num) = new_value.as_f64() {
                if let Some(bt) = self.numeric_index.get_mut(field) {
                    bt.entry(OrderedFloat(new_num)).or_default().push(id);
                } else {
                    let mut bt = BTreeMap::new();
                    let mut vids = ValueIds::default();
                    vids.push(id);
                    bt.insert(OrderedFloat(new_num), vids);
                    self.numeric_index.insert(field.clone(), bt);
                }
            }

            if field == "name" || field == "_name" {
                if let Some(Value::String(old_name)) = old_values.get(field) {
                    self.name_to_id.remove(old_name);
                }
                if let Value::String(new_name) = new_value {
                    self.name_to_id.insert(new_name.clone(), id);
                }
            }
        }

        self.columnar.update_values(id, &changed_updates);

        Ok(())
    }

    /// Remove a record from LSH tables
    /// Compute LSH hash for a specific table
    fn lsh_hash_for_table(&self, hv: &BinaryHV, table_idx: usize) -> u64 {
        let positions = &self.lsh_bit_positions[table_idx];
        let words = hv.as_words();
        let mut hash: u64 = 0;
        for (i, &pos) in positions.iter().enumerate() {
            if pos < DIMENSION {
                let word_idx = pos / 64;
                let bit_idx = pos % 64;
                if word_idx < words.len() && (words[word_idx] >> bit_idx) & 1 == 1 {
                    hash |= 1u64 << i;
                }
            }
        }
        hash
    }

    // ==================== COLUMNAR ANALYTICS (OLAP) ====================

    /// Get reference to columnar store for direct aggregate operations
    pub fn columnar(&self) -> &ColumnarStore {
        &self.columnar
    }

    /// SUM of a numeric column (O(1) - pre-computed)
    pub fn sum(&self, field: &str) -> Option<f64> {
        self.columnar.sum(field)
    }

    /// COUNT of a numeric column (O(1))
    pub fn count(&self, field: &str) -> Option<usize> {
        self.columnar.count(field)
    }

    /// AVG of a numeric column (O(1) - pre-computed)
    pub fn avg(&self, field: &str) -> Option<f64> {
        self.columnar.avg(field)
    }

    /// MIN of a numeric column (O(1) - pre-computed)
    pub fn min(&self, field: &str) -> Option<f64> {
        self.columnar.min(field)
    }

    /// MAX of a numeric column (O(1) - pre-computed)
    pub fn max(&self, field: &str) -> Option<f64> {
        self.columnar.max(field)
    }

    /// SUM with range filter (vectorizable scan)
    /// e.g., SUM(price) WHERE date >= 19940101 AND date < 19950101
    pub fn sum_where_range(
        &self,
        sum_field: &str,
        filter_field: &str,
        min: f64,
        max: f64,
    ) -> Option<f64> {
        self.columnar
            .sum_where_range(sum_field, filter_field, min, max)
    }

    /// COUNT with range filter
    pub fn count_where_range(&self, filter_field: &str, min: f64, max: f64) -> Option<usize> {
        self.columnar.count_where_range(filter_field, min, max)
    }

    /// Hash join between two columns
    /// Returns matched (build_record_id, probe_record_id) pairs
    pub fn hash_join(&self, build_field: &str, probe_field: &str) -> Option<JoinResult> {
        self.columnar.hash_join(build_field, probe_field)
    }

    /// Hash join with SUM aggregation on the probe side
    /// e.g., SUM(l_extendedprice) WHERE l_orderkey = o_orderkey
    pub fn hash_join_sum(
        &self,
        build_field: &str,
        probe_field: &str,
        sum_field: &str,
    ) -> Option<f64> {
        self.columnar
            .hash_join_sum(build_field, probe_field, sum_field)
    }

    /// Get columnar statistics
    pub fn columnar_stats(&self) -> ColumnarStats {
        self.columnar.stats()
    }

    /// Create a query optimizer for cost-based decisions
    pub fn optimizer(&self) -> QueryOptimizer<'_> {
        QueryOptimizer::new(&self.columnar)
    }

    /// Execute an optimized hash join (automatically selects build side)
    pub fn optimized_hash_join(&self, field_a: &str, field_b: &str) -> Option<JoinResult> {
        let optimizer = self.optimizer();
        let (build, probe) = optimizer.optimize_join(field_a, field_b);
        self.columnar.hash_join(&build, &probe)
    }

    /// Execute an optimized hash join with SUM aggregation
    pub fn optimized_hash_join_sum(
        &self,
        field_a: &str,
        field_b: &str,
        sum_field: &str,
    ) -> Option<f64> {
        let optimizer = self.optimizer();
        let (build, probe) = optimizer.optimize_join(field_a, field_b);
        self.columnar.hash_join_sum(&build, &probe, sum_field)
    }
}

/// Statistics about the store
#[derive(Debug, Clone)]
pub struct StoreStats {
    pub record_count: usize,
    pub total_fields: usize,
    pub max_fields_per_record: usize,
    pub avg_fields_per_record: f64,
    pub lsh_table_count: usize,
    pub unique_field_names: usize,
    pub graph_edges: usize,
    pub hologram_saturation_pct: f64,
}

// =============================================================================
// THREAD-SAFE WRAPPER
// =============================================================================

use std::sync::RwLock;

/// Thread-safe wrapper for AmorphicStore
///
/// Provides coarse-grained locking for safe concurrent access.
/// - Multiple readers can query simultaneously
/// - Writers get exclusive access
///
/// # Example
/// ```ignore
/// let store = ConcurrentAmorphicStore::new();
///
/// // Multiple threads can read
/// let result = store.query_equals("name", &Value::String("Alice".into()));
///
/// // Writes are exclusive
/// store.ingest_json(r#"{"name": "Bob"}"#)?;
/// ```
pub struct ConcurrentAmorphicStore {
    inner: RwLock<AmorphicStore>,
}

impl ConcurrentAmorphicStore {
    /// Create a new thread-safe store
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(AmorphicStore::new()),
        }
    }

    /// Wrap an existing store
    pub fn from_store(store: AmorphicStore) -> Self {
        Self {
            inner: RwLock::new(store),
        }
    }

    // ==================== WRITE OPERATIONS (exclusive lock) ====================

    /// Ingest JSON document (requires write lock)
    pub fn ingest_json(&self, json: &str) -> AmorphicResult<RecordId> {
        self.inner
            .write()
            .map_err(|_| AmorphicError::ConcurrencyError("Write lock poisoned".into()))?
            .ingest_json(json)
    }

    /// Ingest row (requires write lock)
    pub fn ingest_row(&self, columns: &[&str], values: &[&str]) -> AmorphicResult<RecordId> {
        self.inner
            .write()
            .map_err(|_| AmorphicError::ConcurrencyError("Write lock poisoned".into()))?
            .ingest_row(columns, values)
    }

    /// Ingest edge (requires write lock)
    pub fn ingest_edge(
        &self,
        source: &str,
        relation: &str,
        target: &str,
    ) -> AmorphicResult<RecordId> {
        self.inner
            .write()
            .map_err(|_| AmorphicError::ConcurrencyError("Write lock poisoned".into()))?
            .ingest_edge(source, relation, target)
    }

    /// Delete record (requires write lock)
    pub fn delete(&self, id: RecordId) -> AmorphicResult<()> {
        self.inner
            .write()
            .map_err(|_| AmorphicError::ConcurrencyError("Write lock poisoned".into()))?
            .delete(id)
    }

    /// Rebuild hologram (requires write lock)
    pub fn rebuild_hologram(&self) -> AmorphicResult<()> {
        self.inner
            .write()
            .map_err(|_| AmorphicError::ConcurrencyError("Write lock poisoned".into()))?
            .rebuild_hologram();
        Ok(())
    }

    /// Update specific fields of a record (requires write lock)
    pub fn update_fields(
        &self,
        id: RecordId,
        updates: HashMap<String, Value>,
    ) -> AmorphicResult<()> {
        self.inner
            .write()
            .map_err(|_| AmorphicError::ConcurrencyError("Write lock poisoned".into()))?
            .update_fields(id, updates)
    }

    // ==================== READ OPERATIONS (shared lock) ====================

    /// Query by exact field-value match (read lock)
    pub fn query_equals(&self, field: &str, value: &Value) -> AmorphicResult<QueryResult> {
        let guard = self
            .inner
            .read()
            .map_err(|_| AmorphicError::ConcurrencyError("Read lock poisoned".into()))?;
        Ok(guard.query_equals(field, value))
    }

    /// Query by range (read lock)
    pub fn query_range(&self, field: &str, min: f64, max: f64) -> AmorphicResult<QueryResult> {
        let guard = self
            .inner
            .read()
            .map_err(|_| AmorphicError::ConcurrencyError("Read lock poisoned".into()))?;
        Ok(guard.query_range(field, min, max))
    }

    /// Query similar records (read lock)
    pub fn query_similar_to(&self, name: &str, k: usize) -> AmorphicResult<QueryResult> {
        let guard = self
            .inner
            .read()
            .map_err(|_| AmorphicError::ConcurrencyError("Read lock poisoned".into()))?;
        Ok(guard.query_similar_to(name, k))
    }

    /// Graph traversal (read lock)
    pub fn query_graph(
        &self,
        start: &str,
        relation: &str,
        depth: usize,
    ) -> AmorphicResult<QueryResult> {
        let guard = self
            .inner
            .read()
            .map_err(|_| AmorphicError::ConcurrencyError("Read lock poisoned".into()))?;
        Ok(guard.query_graph(start, relation, depth))
    }

    /// SQL-like query (read lock)
    pub fn query_sql(&self, query: &str) -> AmorphicResult<QueryResult> {
        self.inner
            .read()
            .map_err(|_| AmorphicError::ConcurrencyError("Read lock poisoned".into()))?
            .query_sql(query)
    }

    /// Get record by ID (read lock)
    pub fn get(&self, id: RecordId) -> AmorphicResult<Option<AmorphicRecord>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| AmorphicError::ConcurrencyError("Read lock poisoned".into()))?;
        Ok(guard.get(id).cloned())
    }

    /// Health check (read lock)
    pub fn health_check(&self) -> AmorphicResult<HealthStatus> {
        let guard = self
            .inner
            .read()
            .map_err(|_| AmorphicError::ConcurrencyError("Read lock poisoned".into()))?;
        Ok(guard.health_check())
    }

    /// Get statistics (read lock)
    pub fn stats(&self) -> AmorphicResult<StoreStats> {
        let guard = self
            .inner
            .read()
            .map_err(|_| AmorphicError::ConcurrencyError("Read lock poisoned".into()))?;
        Ok(guard.stats())
    }

    /// Get record count (read lock)
    pub fn len(&self) -> AmorphicResult<usize> {
        let guard = self
            .inner
            .read()
            .map_err(|_| AmorphicError::ConcurrencyError("Read lock poisoned".into()))?;
        Ok(guard.len())
    }

    /// Check if empty (read lock)
    pub fn is_empty(&self) -> AmorphicResult<bool> {
        let guard = self
            .inner
            .read()
            .map_err(|_| AmorphicError::ConcurrencyError("Read lock poisoned".into()))?;
        Ok(guard.is_empty())
    }
}

impl Default for ConcurrentAmorphicStore {
    fn default() -> Self {
        Self::new()
    }
}

// Make ConcurrentAmorphicStore Send + Sync
unsafe impl Send for ConcurrentAmorphicStore {}
unsafe impl Sync for ConcurrentAmorphicStore {}

impl Default for AmorphicStore {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    /// Split catch-up (plan under &self, apply under &mut) builds the same
    /// holograms as the one-shot catch-up.
    #[test]
    fn split_catch_up_matches_one_shot() {
        let mk = || {
            let mut st = AmorphicStore::new();
            let mut rows = Vec::new();
            for i in 0..3000i64 {
                let f = HashMap::from([
                    ("a".to_string(), Value::Int(i % 17)),
                    ("b".to_string(), Value::String(format!("s{}", i % 5))),
                ]);
                rows.push(st.prepare_fields_ingest(f).unwrap());
            }
            st.apply_prepared_ingest_batch(rows).unwrap();
            st
        };
        let mut a = mk();
        a.catch_up_holograms(usize::MAX);
        let mut b = mk();
        let mut guard = 0;
        while b.pending_holograms() > 0 && guard < 100 {
            guard += 1;
            match b.plan_catch_up(700, |f| f()) {
                Some((ids, h)) => assert!(b.apply_catch_up_plan(ids, h)),
                None => {
                    b.catch_up_holograms(1);
                }
            }
        }
        assert_eq!(b.pending_holograms(), 0);
        for id in 1..=3000u64 {
            assert_eq!(
                a.get(id).unwrap().hologram.as_words(),
                b.get(id).unwrap().hologram.as_words(),
                "id {id}"
            );
        }
        // a stale plan (queue moved on) is refused
        let mut c = mk();
        let plan = c.plan_catch_up(10, |f| f());
        c.catch_up_holograms(5);
        if let Some((ids, h)) = plan {
            assert!(!c.apply_catch_up_plan(ids, h));
        }
    }

    use super::*;

    #[test]
    fn test_json_ingestion() {
        let mut store = AmorphicStore::new();

        let id = store
            .ingest_json(r#"{"name": "Alice", "age": 30}"#)
            .unwrap();
        assert_eq!(id, 1);

        let record = store.get(id).unwrap();
        assert_eq!(
            record.get("name"),
            Some(&Value::String("Alice".to_string()))
        );
        assert_eq!(record.get("age"), Some(&Value::Int(30)));
    }

    #[test]
    fn test_row_ingestion() {
        let mut store = AmorphicStore::new();

        let id = store
            .ingest_row(&["name", "score"], &["Bob", "95"])
            .unwrap();

        let record = store.get(id).unwrap();
        assert_eq!(record.get("name"), Some(&Value::String("Bob".to_string())));
        assert_eq!(record.get("score"), Some(&Value::Int(95)));
    }

    #[test]
    fn test_edge_ingestion() {
        let mut store = AmorphicStore::new();

        // Create entities first
        store.ingest_json(r#"{"name": "Alice"}"#).unwrap();
        store.ingest_json(r#"{"name": "Bob"}"#).unwrap();

        // Create edge
        store.ingest_edge("Alice", "KNOWS", "Bob").unwrap();

        // Verify edge exists
        let alice = store.get_by_name("Alice").unwrap();
        assert!(alice.edges().iter().any(|(rel, _)| rel == "KNOWS"));
    }

    #[test]
    fn test_multi_view_query() {
        let mut store = AmorphicStore::new();

        // Ingest same data
        store
            .ingest_json(r#"{"name": "Alice", "age": 30, "city": "NYC"}"#)
            .unwrap();
        store
            .ingest_json(r#"{"name": "Bob", "age": 25, "city": "LA"}"#)
            .unwrap();
        store
            .ingest_json(r#"{"name": "Carol", "age": 35, "city": "NYC"}"#)
            .unwrap();
        store.ingest_edge("Alice", "KNOWS", "Bob").unwrap();
        store.ingest_edge("Bob", "KNOWS", "Carol").unwrap();

        // Query as relational
        let result = store.query_range("age", 26.0, 40.0);
        assert_eq!(result.len(), 2); // Alice (30) and Carol (35)

        let rows = result.as_rows(&["name", "age"]);
        assert_eq!(rows.len(), 2);

        // Query as graph (same data!)
        let result = store.query_graph("Alice", "KNOWS", 2);
        assert!(result.len() >= 2); // Alice -> Bob -> Carol

        // Query as documents
        let docs = result.as_documents();
        assert!(!docs.is_empty());

        // Query by similarity (same data!)
        let alice = store.get_by_name("Alice").unwrap();
        let similar = store.query_similar(&alice.hologram, 0.5);
        assert!(!similar.is_empty());
    }

    #[test]
    fn test_sql_query() {
        let mut store = AmorphicStore::new();

        store
            .ingest_json(r#"{"name": "Alice", "age": 30}"#)
            .unwrap();
        store.ingest_json(r#"{"name": "Bob", "age": 25}"#).unwrap();

        // Query with WHERE
        let result = store.query_sql("SELECT * WHERE age > 27").unwrap();
        assert_eq!(result.len(), 1);

        let record = &result.records()[0];
        assert_eq!(
            record.get("name"),
            Some(&Value::String("Alice".to_string()))
        );
    }

    #[test]
    fn test_time_series() {
        let mut store = AmorphicStore::new();

        let mut fields1 = HashMap::new();
        fields1.insert("sensor".to_string(), Value::String("temp".to_string()));
        fields1.insert("value".to_string(), Value::Float(22.5));
        store.ingest_timestamped(fields1, 1000).unwrap();

        let mut fields2 = HashMap::new();
        fields2.insert("sensor".to_string(), Value::String("temp".to_string()));
        fields2.insert("value".to_string(), Value::Float(23.1));
        store.ingest_timestamped(fields2, 2000).unwrap();

        let mut fields3 = HashMap::new();
        fields3.insert("sensor".to_string(), Value::String("temp".to_string()));
        fields3.insert("value".to_string(), Value::Float(21.8));
        store.ingest_timestamped(fields3, 3000).unwrap();

        // Query time range
        let result = store.query_time_range(1500, 2500);
        assert_eq!(result.len(), 1);
    }

    #[test]
    fn test_similarity_search() {
        let mut store = AmorphicStore::new();

        // Similar entities
        store
            .ingest_json(r#"{"name": "Apple", "type": "fruit", "color": "red"}"#)
            .unwrap();
        store
            .ingest_json(r#"{"name": "Cherry", "type": "fruit", "color": "red"}"#)
            .unwrap();
        store
            .ingest_json(r#"{"name": "Banana", "type": "fruit", "color": "yellow"}"#)
            .unwrap();
        store
            .ingest_json(r#"{"name": "Carrot", "type": "vegetable", "color": "orange"}"#)
            .unwrap();

        // Find similar to Apple
        let result = store.query_similar_to("Apple", 2);
        assert_eq!(result.len(), 2);

        // Cherry should be most similar (same type + color)
        let names: Vec<&str> = result
            .records()
            .iter()
            .filter_map(|r| r.get("name")?.as_str())
            .collect();

        assert!(
            names.contains(&"Cherry"),
            "Cherry should be similar to Apple"
        );
    }

    #[test]
    fn test_global_hologram() {
        let mut store = AmorphicStore::new();

        store.ingest_json(r#"{"name": "A", "value": 1}"#).unwrap();
        store.ingest_json(r#"{"name": "B", "value": 2}"#).unwrap();

        // Global hologram is superposition of all records
        let hologram = store.hologram();

        // Should have non-trivial similarity to individual records
        let a = store.get_by_name("A").unwrap();
        let b = store.get_by_name("B").unwrap();

        let sim_a = hologram.similarity(&a.hologram);
        let sim_b = hologram.similarity(&b.hologram);

        // Both should contribute to the hologram
        assert!(sim_a > 0.5, "A should be in hologram");
        assert!(sim_b > 0.5, "B should be in hologram");
    }

    // ==================== GUARDRAIL TESTS ====================

    #[test]
    fn test_health_check_healthy() {
        let mut store = AmorphicStore::new();
        store
            .ingest_json(r#"{"name": "Alice", "age": 30}"#)
            .unwrap();
        store.ingest_json(r#"{"name": "Bob", "age": 25}"#).unwrap();

        assert_eq!(store.health_check(), HealthStatus::Healthy);
    }

    #[test]
    fn test_stats() {
        let mut store = AmorphicStore::new();
        store
            .ingest_json(r#"{"name": "Alice", "age": 30}"#)
            .unwrap();
        store
            .ingest_json(r#"{"name": "Bob", "age": 25, "city": "NYC"}"#)
            .unwrap();

        let stats = store.stats();
        assert_eq!(stats.record_count, 2);
        assert_eq!(stats.max_fields_per_record, 3);
        assert!(stats.avg_fields_per_record > 2.0);
    }

    #[test]
    fn test_delete_record() {
        let mut store = AmorphicStore::new();
        let id1 = store
            .ingest_json(r#"{"name": "Alice", "age": 30}"#)
            .unwrap();
        let id2 = store.ingest_json(r#"{"name": "Bob", "age": 25}"#).unwrap();

        assert_eq!(store.len(), 2);

        // Delete Alice
        store.delete(id1).unwrap();
        assert_eq!(store.len(), 1);

        // Alice should be gone
        assert!(store.get(id1).is_none());
        assert!(store.get_by_name("Alice").is_none());

        // Bob should still exist
        assert!(store.get(id2).is_some());
        assert!(store.get_by_name("Bob").is_some());
    }

    #[test]
    fn test_delete_nonexistent() {
        let mut store = AmorphicStore::new();
        store.ingest_json(r#"{"name": "Alice"}"#).unwrap();

        let result = store.delete(999);
        assert!(matches!(result, Err(AmorphicError::RecordNotFound(999))));
    }

    #[test]
    fn test_rebuild_hologram() {
        let mut store = AmorphicStore::new();
        store.ingest_json(r#"{"name": "Alice"}"#).unwrap();
        let id2 = store.ingest_json(r#"{"name": "Bob"}"#).unwrap();
        store.ingest_json(r#"{"name": "Carol"}"#).unwrap();

        // Delete Bob
        store.delete(id2).unwrap();

        // Rebuild should work
        store.rebuild_hologram();
        assert_eq!(store.len(), 2);
    }

    #[test]
    fn test_is_hologram_usable() {
        let store = AmorphicStore::new();
        assert!(store.is_hologram_usable());
    }

    #[test]
    fn test_hierarchical_bundling() {
        let mut store = AmorphicStore::new();

        // Create a record with many fields (above MAX_FIELDS_WARNING)
        // Hierarchical bundling should handle this without error
        let mut fields = HashMap::new();
        for i in 0..400 {
            fields.insert(format!("field{}", i), Value::Int(i as i64));
        }

        // This should succeed with hierarchical bundling
        let result = store.ingest_fields(fields);
        assert!(result.is_ok());
        let id = result.unwrap();

        // Verify the record was stored correctly
        let record = store.get(id).unwrap();
        assert_eq!(record.get("field0"), Some(&Value::Int(0)));
        assert_eq!(record.get("field99"), Some(&Value::Int(99)));
        assert_eq!(record.get("field399"), Some(&Value::Int(399)));
    }

    #[test]
    fn test_hierarchical_bundling_very_large() {
        let mut store = AmorphicStore::new();

        // Test with 1000 fields - demonstrates unlimited field support
        let mut fields = HashMap::new();
        for i in 0..1000 {
            fields.insert(format!("f{}", i), Value::Int(i as i64));
        }

        let result = store.ingest_fields(fields);
        assert!(result.is_ok());
        let id = result.unwrap();

        // Verify random fields were stored
        let record = store.get(id).unwrap();
        assert_eq!(record.get("f0"), Some(&Value::Int(0)));
        assert_eq!(record.get("f500"), Some(&Value::Int(500)));
        assert_eq!(record.get("f999"), Some(&Value::Int(999)));
    }

    #[test]
    fn test_hierarchical_bundling_similarity() {
        let mut store = AmorphicStore::new();

        // Create two similar high-field records
        let mut fields1 = HashMap::new();
        let mut fields2 = HashMap::new();
        for i in 0..300 {
            fields1.insert(format!("field{}", i), Value::Int(i as i64));
            // Second record has same structure but different values
            fields2.insert(format!("field{}", i), Value::Int((i + 1) as i64));
        }

        let id1 = store.ingest_fields(fields1).unwrap();
        let id2 = store.ingest_fields(fields2).unwrap();

        // Both records should have holograms
        let rec1 = store.get(id1).unwrap();
        let rec2 = store.get(id2).unwrap();

        // They should be somewhat similar (same field structure)
        let similarity = rec1.hologram.similarity(&rec2.hologram);
        assert!(
            similarity > 0.3,
            "Similar high-field records should have some similarity: {}",
            similarity
        );
    }

    #[test]
    fn test_concurrent_store_basic() {
        let store = ConcurrentAmorphicStore::new();

        // Write
        let id = store
            .ingest_json(r#"{"name": "Alice", "age": 30}"#)
            .unwrap();

        // Read
        let record = store.get(id).unwrap().unwrap();
        assert_eq!(
            record.get("name"),
            Some(&Value::String("Alice".to_string()))
        );

        // Query
        let result = store
            .query_equals("name", &Value::String("Alice".to_string()))
            .unwrap();
        assert_eq!(result.len(), 1);

        // Stats
        let stats = store.stats().unwrap();
        assert_eq!(stats.record_count, 1);
    }

    // ==================== INCREMENTAL ENCODING TESTS ====================

    #[test]
    fn test_update_fields_basic() {
        let mut store = AmorphicStore::new();
        let id = store
            .ingest_json(r#"{"name": "Alice", "age": 30}"#)
            .unwrap();

        // Update age
        let mut updates = HashMap::new();
        updates.insert("age".to_string(), Value::Int(31));
        store.update_fields(id, updates).unwrap();

        // Verify update
        let record = store.get(id).unwrap();
        assert_eq!(
            record.get("name"),
            Some(&Value::String("Alice".to_string()))
        );
        assert_eq!(record.get("age"), Some(&Value::Int(31)));
    }

    #[test]
    fn test_update_fields_index_update() {
        let mut store = AmorphicStore::new();
        store
            .ingest_json(r#"{"name": "Alice", "age": 30}"#)
            .unwrap();
        let id2 = store.ingest_json(r#"{"name": "Bob", "age": 25}"#).unwrap();

        // Update Bob's age
        let mut updates = HashMap::new();
        updates.insert("age".to_string(), Value::Int(35));
        store.update_fields(id2, updates).unwrap();

        // Query should reflect update
        let result = store.query_range("age", 33.0, 40.0);
        assert_eq!(result.len(), 1);
        let record = &result.records()[0];
        assert_eq!(record.get("name"), Some(&Value::String("Bob".to_string())));
    }

    #[test]
    fn test_update_fields_name_index() {
        let mut store = AmorphicStore::new();
        let id = store
            .ingest_json(r#"{"name": "Alice", "age": 30}"#)
            .unwrap();

        // Old name should be findable
        assert!(store.get_by_name("Alice").is_some());

        // Update name
        let mut updates = HashMap::new();
        updates.insert("name".to_string(), Value::String("Alicia".to_string()));
        store.update_fields(id, updates).unwrap();

        // Old name should not be findable
        assert!(store.get_by_name("Alice").is_none());

        // New name should be findable
        let record = store.get_by_name("Alicia");
        assert!(record.is_some());
        assert_eq!(record.unwrap().get("age"), Some(&Value::Int(30)));
    }

    #[test]
    fn test_update_fields_hologram_update() {
        let mut store = AmorphicStore::new();
        let id1 = store
            .ingest_json(r#"{"name": "Alice", "city": "NYC"}"#)
            .unwrap();
        let _id2 = store
            .ingest_json(r#"{"name": "Bob", "city": "LA"}"#)
            .unwrap();

        // Get original hologram
        let orig_hologram = store.get(id1).unwrap().hologram.clone();

        // Update city
        let mut updates = HashMap::new();
        updates.insert("city".to_string(), Value::String("SF".to_string()));
        store.update_fields(id1, updates).unwrap();

        // Hologram should have changed
        let new_hologram = &store.get(id1).unwrap().hologram;
        let similarity = orig_hologram.similarity(new_hologram);
        // Should be similar but not identical (one field changed)
        assert!(
            similarity > 0.5 && similarity < 1.0,
            "Hologram should change after update: similarity = {}",
            similarity
        );
    }

    #[test]
    fn test_update_fields_nonexistent() {
        let mut store = AmorphicStore::new();
        store.ingest_json(r#"{"name": "Alice"}"#).unwrap();

        let mut updates = HashMap::new();
        updates.insert("age".to_string(), Value::Int(30));

        let result = store.update_fields(999, updates);
        assert!(matches!(result, Err(AmorphicError::RecordNotFound(999))));
    }

    #[test]
    fn test_update_fields_add_new_field() {
        let mut store = AmorphicStore::new();
        let id = store.ingest_json(r#"{"name": "Alice"}"#).unwrap();

        // Add a new field (age didn't exist before)
        let mut updates = HashMap::new();
        updates.insert("age".to_string(), Value::Int(30));
        store.update_fields(id, updates).unwrap();

        // Verify new field was added
        let record = store.get(id).unwrap();
        assert_eq!(record.get("age"), Some(&Value::Int(30)));

        // Field should be queryable
        let result = store.query_range("age", 25.0, 35.0);
        assert_eq!(result.len(), 1);
    }

    #[test]
    fn test_update_fields_columnar() {
        let mut store = AmorphicStore::new();
        let id = store
            .ingest_json(r#"{"name": "Alice", "score": 100}"#)
            .unwrap();

        // Check initial columnar value
        assert_eq!(store.columnar().sum("score"), Some(100.0));

        // Update score
        let mut updates = HashMap::new();
        updates.insert("score".to_string(), Value::Int(150));
        store.update_fields(id, updates).unwrap();

        // Columnar should reflect update
        assert_eq!(store.columnar().sum("score"), Some(150.0));
    }

    #[test]
    fn test_concurrent_update_fields() {
        let store = ConcurrentAmorphicStore::new();
        let id = store
            .ingest_json(r#"{"name": "Alice", "age": 30}"#)
            .unwrap();

        // Update via concurrent store
        let mut updates = HashMap::new();
        updates.insert("age".to_string(), Value::Int(31));
        store.update_fields(id, updates).unwrap();

        // Verify
        let record = store.get(id).unwrap().unwrap();
        assert_eq!(record.get("age"), Some(&Value::Int(31)));
    }
}

#[cfg(test)]
mod segmented_hologram_tests {
    use super::*;

    #[test]
    fn segments_cap_capacity_and_deletes_subtract() {
        let mut store = AmorphicStore::new();
        for i in 0..1000 {
            store
                .ingest_json(&format!(r#"{{"name": "r{i}", "v": {i}}}"#))
                .unwrap();
        }
        let segs = store.hologram_segments();
        assert_eq!(
            segs.len(),
            1000usize.div_ceil(GLOBAL_HOLOGRAM_SATURATION_LIMIT)
        );
        assert!(store.active_hologram_len() <= GLOBAL_HOLOGRAM_SATURATION_LIMIT);
        // a record is recognisable in its own segment (not lost in a saturated bundle)
        let r5 = store.get_by_name("r5").unwrap().hologram.clone();
        assert!(
            segs[0].similarity(&r5) > 0.52,
            "segment similarity {}",
            segs[0].similarity(&r5)
        );
    }
}

/// LSH bucket hash of `hv` for one table's sampled bit positions.
fn lsh_hash_with(positions: &[usize], hv: &BinaryHV) -> u64 {
    let words = hv.as_words();
    let mut hash: u64 = 0;
    for (i, &pos) in positions.iter().enumerate() {
        let word_idx = pos / 64;
        let bit_idx = pos % 64;
        if word_idx < words.len() && (words[word_idx] >> bit_idx) & 1 == 1 {
            hash |= 1 << (i % 64);
        }
    }
    hash
}

#[cfg(test)]
mod bulk_ingest_tests {
    use super::*;

    fn row(i: i64) -> HashMap<String, Value> {
        let mut m = HashMap::new();
        m.insert("_table".to_string(), Value::String("t".into()));
        m.insert("id".to_string(), Value::Int(i));
        m.insert("x".to_string(), Value::Float(i as f64 * 0.5));
        m.insert("s".to_string(), Value::String(format!("v{}", i % 7)));
        m.insert(
            "a".to_string(),
            Value::Array(vec![Value::Int(i), Value::Null]),
        );
        m
    }

    #[test]
    #[cfg(feature = "durable")]
    fn batch_equals_sequential() {
        let mut a = AmorphicStore::new();
        let mut b = AmorphicStore::new();
        let mut prepared = Vec::new();
        for i in 0..700 {
            let (id, f) = a.prepare_fields_ingest(row(i)).unwrap();
            a.apply_prepared_ingest(id, f).unwrap();
            prepared.push(b.prepare_fields_ingest(row(i)).unwrap());
        }
        b.apply_prepared_ingest_batch(prepared).unwrap();
        assert_eq!(a.len(), b.len());
        // primary data is queryable before the hypervector catch-up
        let q0 = |s: &AmorphicStore| {
            s.query_equals("s", &Value::String("v3".into()))
                .records
                .len()
        };
        assert_eq!(q0(&a), q0(&b));
        assert_eq!(b.pending_holograms(), 700);
        assert_eq!(b.catch_up_holograms(300), 300);
        let g = b.generation();
        assert_eq!(b.catch_up_holograms(usize::MAX), 400);
        assert_eq!(
            b.generation(),
            g,
            "catch-up must not invalidate data caches"
        );
        for id in 1..=700u64 {
            assert!(
                a.records[&id].hologram.similarity(&b.records[&id].hologram) == 1.0,
                "id {id}"
            );
        }
        assert!(a.hologram().similarity(&b.hologram()) == 1.0);
        assert_eq!(a.lsh_tables, b.lsh_tables);
        let q = |s: &AmorphicStore| {
            s.query_equals("s", &Value::String("v3".into()))
                .records
                .len()
        };
        assert_eq!(q(&a), q(&b));
        assert_eq!(
            a.query_range("x", 10.0, 20.0).records.len(),
            b.query_range("x", 10.0, 20.0).records.len()
        );
    }

    /// delete_batch leaves the store as per-record delete does, including for
    /// rows whose hypervector is still deferred, and empties segments wholesale.
    #[test]
    #[cfg(feature = "durable")]
    fn delete_batch_equals_sequential() {
        let mut a = AmorphicStore::new();
        let mut b = AmorphicStore::new();
        let mut pa = Vec::new();
        let mut pb = Vec::new();
        for i in 0..900 {
            pa.push(a.prepare_fields_ingest(row(i)).unwrap());
            pb.push(b.prepare_fields_ingest(row(i)).unwrap());
        }
        a.apply_prepared_ingest_batch(pa).unwrap();
        b.apply_prepared_ingest_batch(pb).unwrap();
        b.catch_up_holograms(500); // 400 rows still deferred in b
        let gone: Vec<RecordId> = (1..=900u64).filter(|id| id % 3 != 0).collect();
        let g = b.generation();
        for id in &gone {
            a.delete(*id).unwrap();
        }
        a.catch_up_holograms(usize::MAX);
        assert_eq!(b.delete_batch(&gone), gone.len());
        assert_ne!(b.generation(), g, "delete must invalidate data caches");
        b.catch_up_holograms(usize::MAX);
        assert_eq!(a.len(), b.len());
        // same non-empty LSH buckets (sequential delete leaves empty ones)
        let norm = |s: &AmorphicStore| {
            s.lsh_tables
                .iter()
                .map(|t| {
                    let mut v: Vec<_> = t
                        .iter()
                        .filter(|(_, ids)| !ids.is_empty())
                        .map(|(k, ids)| {
                            let mut ids = ids.clone();
                            ids.sort_unstable();
                            (*k, ids)
                        })
                        .collect();
                    v.sort_unstable();
                    v
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(norm(&a), norm(&b));
        // Survivors match; b encoded its still-deferred rows after the delete,
        // so they can sit in different segments: same content, near-identical
        // global superposition rather than bit-identical.
        let sim = a.hologram().similarity(&b.hologram());
        assert!(sim > 0.9, "global hologram similarity {sim}");
        for id in (1..=900u64).filter(|id| id % 3 == 0) {
            assert!(a.records[&id].hologram.similarity(&b.records[&id].hologram) == 1.0);
        }
        let q = |s: &AmorphicStore| {
            s.query_equals("s", &Value::String("v3".into()))
                .records
                .len()
        };
        assert_eq!(q(&a), q(&b));
        assert_eq!(
            a.query_range("x", 0.0, 500.0).records.len(),
            b.query_range("x", 0.0, 500.0).records.len()
        );
        // drop the rest: every segment empties
        let rest: Vec<RecordId> = (1..=900u64).filter(|id| id % 3 == 0).collect();
        assert_eq!(b.delete_batch(&rest), rest.len());
        assert_eq!(b.len(), 0);
        assert_eq!(b.delete_batch(&rest), 0);
    }
}
