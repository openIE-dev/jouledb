//! Fused `ACORN-RaBitQ` Predicate-Filtered Multi-Bit Quantized Vector Search &
//! Dynamic Signed Forward-Push Incremental Personalized PageRank (`acorn_rabitq`).
//!
//! Academic SOTA Foundations:
//! 1. **Patel et al., SIGMOD 2024 (`ACORN-γ`)** — Predicate-agnostic HNSW/proximity graph search
//!    that expands degree-`M·γ` neighborhoods and traverses 2-hop bridges across predicate-failing
//!    vertices *without* evaluating vector distances on filtered-out nodes.
//! 2. **Gao & Long, SIGMOD 2024 & SIGMOD 2025 (`Extended RaBitQ`)** — Fast Walsh-Hadamard
//!    orthogonal rotation + `1`/`2`/`4`/`8`-bit uniform lattice quantization (`32x..4x` RAM
//!    compression) with unbiased inner-product estimation and concentration error bounds.
//! 3. **Zhang et al., SIGMOD 2016 / Bahmani et al., VLDB (`Dynamic Forward-Push PPR`)** —
//!    Maintains the exact invariant `p(I - αP) + (1 - α)r = (1 - α)s` across live edge
//!    insertions and deletions via `Δr = (α / (1 - α)) · p · (P' - P)` + local signed Forward-Push.

use crate::hybrid_graphrag::HippoRagEngine;
use joule_db_core::index::rabitq::{PreparedRaBitQQuery, RaBitQConfig, RaBitQIndex};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, VecDeque};

fn deserialize_flexible_attrs<'de, D>(deserializer: D) -> Result<BTreeMap<String, String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw: Option<BTreeMap<String, serde_json::Value>> = Option::deserialize(deserializer)?;
    let mut out = BTreeMap::new();
    if let Some(map) = raw {
        for (k, v) in map {
            match v {
                serde_json::Value::Null => {}
                serde_json::Value::String(s) => {
                    out.insert(k, s);
                }
                serde_json::Value::Bool(b) => {
                    out.insert(k, b.to_string());
                }
                serde_json::Value::Number(n) => {
                    out.insert(k, n.to_string());
                }
                other => {
                    out.insert(k, other.to_string());
                }
            }
        }
    }
    Ok(out)
}

/// Node inserted into an [`AcornRabitqIndex`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcornRabitqNode {
    /// External node/row ID.
    pub id: u64,
    /// Dense `f32` embedding vector.
    pub vector: Vec<f32>,
    /// Arbitrary key-value attributes for SQL `WHERE` predicate pushdown.
    #[serde(default, alias = "attrs", deserialize_with = "deserialize_flexible_attrs")]
    pub attributes: BTreeMap<String, String>,
    /// Optional explicit outgoing proximity graph neighbors (auto-wired to `M_gamma` if empty).
    #[serde(default)]
    pub neighbors: Vec<u64>,
}

/// Structured attribute predicate evaluated at zero vector cost before `RaBitQ` decoding.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum AttributePredicate {
    /// `attributes[key] == value`
    Eq { key: String, value: String },
    /// `attributes[key] IN values`
    In { key: String, values: Vec<String> },
    /// `attributes[key].starts_with(prefix)`
    Prefix { key: String, prefix: String },
    /// Numeric `lo <= attributes[key].parse::<f64>() <= hi`
    RangeF64 { key: String, lo: f64, hi: f64 },
}

impl AttributePredicate {
    /// Evaluate predicate on `attrs` with `0` heap allocations.
    pub fn matches(&self, attrs: &BTreeMap<String, String>) -> bool {
        match self {
            Self::Eq { key, value } => attrs.get(key).is_some_and(|v| v == value),
            Self::In { key, values } => attrs
                .get(key)
                .is_some_and(|v| values.iter().any(|cand| cand == v)),
            Self::Prefix { key, prefix } => {
                attrs.get(key).is_some_and(|v| v.starts_with(prefix))
            }
            Self::RangeF64 { key, lo, hi } => attrs
                .get(key)
                .and_then(|v| v.parse::<f64>().ok())
                .is_some_and(|x| x >= *lo && x <= *hi),
        }
    }

    /// Parse compact SQL/DSL filter specs such as `"tenant=acme;tier=prod,staging;score=0.5..1.0"`.
    pub fn parse_filter_spec(spec: &str) -> Vec<Self> {
        let mut out = Vec::new();
        for clause in spec.split([';', '&']) {
            let trimmed = clause.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Some((raw_k, raw_v)) = trimmed.split_once('=') else {
                continue;
            };
            let key = raw_k.trim().to_string();
            let rhs = raw_v.trim();
            if key.is_empty() || rhs.is_empty() {
                continue;
            }
            if let Some(prefix) = rhs.strip_suffix('*') {
                out.push(Self::Prefix {
                    key,
                    prefix: prefix.to_string(),
                });
            } else if let Some((lo_s, hi_s)) = rhs.split_once("..")
                && let (Ok(lo), Ok(hi)) = (lo_s.trim().parse::<f64>(), hi_s.trim().parse::<f64>())
            {
                out.push(Self::RangeF64 { key, lo, hi });
            } else if rhs.contains(',') {
                let values: Vec<String> = rhs
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if !values.is_empty() {
                    out.push(Self::In { key, values });
                }
            } else {
                out.push(Self::Eq {
                    key,
                    value: rhs.to_string(),
                });
            }
        }
        out
    }
}

/// Configuration for [`AcornRabitqIndex`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcornRabitqConfig {
    /// Embedding dimensionality `D`.
    pub dim: usize,
    /// `Extended RaBitQ` quantization bit-width (`1`, `2`, `4`, or `8`).
    pub ex_bits: u8,
    /// `ACORN-γ` expanded graph out-degree (`M * gamma`, default `24`).
    pub max_degree: usize,
    /// Whether to retain raw `f32` vectors for exact top-k rescoring of beam winners.
    pub exact_rerank: bool,
    /// Oversampling factor for Stage-2 exact rescoring (`default = 4`).
    pub rerank_factor: usize,
}

impl AcornRabitqConfig {
    /// Default configuration (`ex_bits = 2`, `max_degree = 24`, `exact_rerank = true`).
    pub fn new(dim: usize) -> Self {
        Self {
            dim: dim.max(4),
            ex_bits: 2,
            max_degree: 24,
            exact_rerank: true,
            rerank_factor: 4,
        }
    }
}

/// Single ranked hit returned by [`AcornRabitqIndex::search`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcornRabitqHit {
    pub id: u64,
    pub squared_l2: f32,
    pub cosine_similarity: f32,
    pub error_bound: f32,
    pub two_hop_rescued: bool,
}

/// Search result + pruning/compression telemetry returned by [`AcornRabitqIndex::search`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcornRabitqSearchReport {
    pub hits: Vec<AcornRabitqHit>,
    pub total_nodes: usize,
    pub predicate_matching_nodes: usize,
    pub quantized_dist_evals: usize,
    pub filtered_nodes_skipped_zero_dist: usize,
    pub acorn_two_hop_bridges: usize,
    pub ex_bits: u8,
    pub quantized_memory_bytes: usize,
    pub compression_ratio: f32,
}

#[derive(Clone, Copy)]
struct MinCand {
    key: f32,
    id: u64,
    two_hop: bool,
}

impl PartialEq for MinCand {
    fn eq(&self, other: &Self) -> bool {
        self.key.to_bits() == other.key.to_bits() && self.id == other.id
    }
}
impl Eq for MinCand {}
impl PartialOrd for MinCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MinCand {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order so `BinaryHeap` pops the SMALLEST distance first!
        other
            .key
            .total_cmp(&self.key)
            .then_with(|| other.id.cmp(&self.id))
    }
}

#[derive(Clone, Copy)]
struct MaxResult {
    sq_l2: f32,
    cos: f32,
    err: f32,
    id: u64,
    two_hop: bool,
}

impl PartialEq for MaxResult {
    fn eq(&self, other: &Self) -> bool {
        self.sq_l2.to_bits() == other.sq_l2.to_bits() && self.id == other.id
    }
}
impl Eq for MaxResult {}
impl PartialOrd for MaxResult {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MaxResult {
    fn cmp(&self, other: &Self) -> Ordering {
        // Standard max-heap order so `peek()` is the WORST kept candidate in `best_beam`!
        self.sq_l2
            .total_cmp(&other.sq_l2)
            .then_with(|| self.id.cmp(&other.id))
    }
}

/// Fused `ACORN-γ` 2-hop predicate-aware graph + `Extended RaBitQ` (`1/2/4/8`-bit) vector index.
#[derive(Debug, Clone)]
pub struct AcornRabitqIndex {
    cfg: AcornRabitqConfig,
    rabitq: RaBitQIndex,
    attrs: BTreeMap<u64, BTreeMap<String, String>>,
    adj: BTreeMap<u64, BTreeSet<u64>>,
    entry_id: Option<u64>,
}

impl AcornRabitqIndex {
    /// Create a new empty Fused `ACORN-RaBitQ` index.
    pub fn new(mut cfg: AcornRabitqConfig) -> Self {
        cfg.dim = cfg.dim.max(4);
        cfg.max_degree = cfg.max_degree.clamp(4, 128);
        let mut rcfg = RaBitQConfig::new(cfg.dim).with_ex_bits(cfg.ex_bits);
        if cfg.exact_rerank {
            rcfg = rcfg.with_exact_rerank(cfg.rerank_factor.max(1));
        }
        Self {
            rabitq: RaBitQIndex::new(rcfg),
            cfg,
            attrs: BTreeMap::new(),
            adj: BTreeMap::new(),
            entry_id: None,
        }
    }

    /// Build a centroid-calibrated Fused `ACORN-RaBitQ` index from a batch of nodes,
    /// automatically wiring `ACORN-γ` symmetric proximity edges when `neighbors` are omitted.
    pub fn build_batch(mut cfg: AcornRabitqConfig, mut nodes: Vec<AcornRabitqNode>) -> Self {
        cfg.dim = cfg.dim.max(4);
        cfg.max_degree = cfg.max_degree.clamp(4, 128);
        let mut rcfg = RaBitQConfig::new(cfg.dim).with_ex_bits(cfg.ex_bits);
        if cfg.exact_rerank {
            rcfg = rcfg.with_exact_rerank(cfg.rerank_factor.max(1));
        }
        for n in &mut nodes {
            if n.vector.len() < cfg.dim {
                n.vector.resize(cfg.dim, 0.0);
            } else if n.vector.len() > cfg.dim {
                n.vector.truncate(cfg.dim);
            }
        }
        let items: Vec<(u64, Vec<f32>)> =
            nodes.iter().map(|n| (n.id, n.vector.clone())).collect();
        let rabitq = RaBitQIndex::build_batch(rcfg, &items);

        let mut idx = Self {
            cfg: cfg.clone(),
            rabitq,
            attrs: BTreeMap::new(),
            adj: BTreeMap::new(),
            entry_id: nodes.first().map(|n| n.id),
        };

        let mut need_auto_edges = Vec::new();
        for n in nodes {
            idx.attrs.insert(n.id, n.attributes);
            idx.adj.entry(n.id).or_default();
            if n.neighbors.is_empty() {
                need_auto_edges.push((n.id, n.vector));
            } else {
                for nb in n.neighbors {
                    if nb != n.id {
                        idx.adj.entry(n.id).or_default().insert(nb);
                        idx.adj.entry(nb).or_default().insert(n.id);
                    }
                }
            }
        }

        // Wire `ACORN-γ` expanded proximity graph edges in quantized space (`0` `O(N^2)` FP32 scan if large)
        let m_deg = idx.cfg.max_degree;
        for (nid, vec_f32) in &need_auto_edges {
            let hits = idx.rabitq.search(vec_f32, m_deg + 1);
            for h in hits {
                if h.id != *nid {
                    idx.add_bounded_edge(*nid, h.id);
                    idx.add_bounded_edge(h.id, *nid);
                }
            }
        }
        idx
    }

    fn add_bounded_edge(&mut self, u: u64, v: u64) {
        let cap = self.cfg.max_degree.saturating_mul(2).max(16);
        let set = self.adj.entry(u).or_default();
        if set.len() < cap {
            set.insert(v);
        }
    }

    /// Upsert a single node dynamically into the Fused `ACORN-RaBitQ` graph & quantized store.
    pub fn upsert(&mut self, mut node: AcornRabitqNode) {
        if node.vector.len() < self.cfg.dim {
            node.vector.resize(self.cfg.dim, 0.0);
        } else if node.vector.len() > self.cfg.dim {
            node.vector.truncate(self.cfg.dim);
        }
        let auto_connect = node.neighbors.is_empty() && !self.rabitq.is_empty();
        let auto_hits = if auto_connect {
            self.rabitq.search(&node.vector, self.cfg.max_degree)
        } else {
            Vec::new()
        };

        self.rabitq.insert(node.id, &node.vector);
        self.attrs.insert(node.id, node.attributes);
        if self.entry_id.is_none() {
            self.entry_id = Some(node.id);
        }
        self.adj.entry(node.id).or_default();
        for nb in node.neighbors {
            if nb != node.id {
                self.add_bounded_edge(node.id, nb);
                self.add_bounded_edge(nb, node.id);
            }
        }
        for h in auto_hits {
            if h.id != node.id {
                self.add_bounded_edge(node.id, h.id);
                self.add_bounded_edge(h.id, node.id);
            }
        }
    }

    /// Total indexed nodes.
    pub fn len(&self) -> usize {
        self.rabitq.len()
    }

    /// True if empty.
    pub fn is_empty(&self) -> bool {
        self.rabitq.is_empty()
    }

    /// Configured dimensionality.
    pub fn dim(&self) -> usize {
        self.cfg.dim
    }

    /// Execute predicate-filtered 2-hop `ACORN-γ` greedy beam search directly over
    /// `1`/`2`/`4`/`8`-bit `Extended RaBitQ` quantized representations.
    pub fn search(
        &self,
        raw_query: &[f32],
        predicates: &[AttributePredicate],
        top_k: usize,
        ef_search: usize,
    ) -> AcornRabitqSearchReport {
        let total_nodes = self.rabitq.len();
        let ex_bits = self.rabitq.ex_bits();
        let q_mem = self.rabitq.quantized_memory_bytes();
        let comp_ratio = self.rabitq.compression_ratio();

        if total_nodes == 0 || top_k == 0 {
            return AcornRabitqSearchReport {
                hits: Vec::new(),
                total_nodes,
                predicate_matching_nodes: 0,
                quantized_dist_evals: 0,
                filtered_nodes_skipped_zero_dist: 0,
                acorn_two_hop_bridges: 0,
                ex_bits,
                quantized_memory_bytes: q_mem,
                compression_ratio: comp_ratio,
            };
        }

        let mut q_vec = raw_query.to_vec();
        if q_vec.len() < self.cfg.dim {
            q_vec.resize(self.cfg.dim, 0.0);
        } else if q_vec.len() > self.cfg.dim {
            q_vec.truncate(self.cfg.dim);
        }
        let Some(prep): Option<PreparedRaBitQQuery> = self.rabitq.prepare_query(&q_vec) else {
            return AcornRabitqSearchReport {
                hits: Vec::new(),
                total_nodes,
                predicate_matching_nodes: 0,
                quantized_dist_evals: 0,
                filtered_nodes_skipped_zero_dist: 0,
                acorn_two_hop_bridges: 0,
                ex_bits,
                quantized_memory_bytes: q_mem,
                compression_ratio: comp_ratio,
            };
        };

        let passes = |id: u64| -> bool {
            if predicates.is_empty() {
                return true;
            }
            self.attrs
                .get(&id)
                .is_some_and(|m| predicates.iter().all(|p| p.matches(m)))
        };

        let matching_ids: Vec<u64> = self
            .attrs
            .keys()
            .copied()
            .filter(|&id| passes(id))
            .collect();
        let predicate_matching_nodes = matching_ids.len();
        if predicate_matching_nodes == 0 {
            return AcornRabitqSearchReport {
                hits: Vec::new(),
                total_nodes,
                predicate_matching_nodes: 0,
                quantized_dist_evals: 0,
                filtered_nodes_skipped_zero_dist: total_nodes,
                acorn_two_hop_bridges: 0,
                ex_bits,
                quantized_memory_bytes: q_mem,
                compression_ratio: comp_ratio,
            };
        }

        let ef = ef_search
            .max(top_k.saturating_mul(self.cfg.rerank_factor.max(2)))
            .max(32);
        let mut open_beam: BinaryHeap<MinCand> = BinaryHeap::new();
        let mut best_beam: BinaryHeap<MaxResult> = BinaryHeap::new();
        let mut visited_scored: BTreeSet<u64> = BTreeSet::new();
        let mut bridge_seen: BTreeSet<u64> = BTreeSet::new();
        let mut quantized_dist_evals = 0usize;
        let mut filtered_nodes_skipped_zero_dist = 0usize;
        let mut acorn_two_hop_bridges = 0usize;

        #[allow(clippy::too_many_arguments)]
        fn admit_valid_node(
            rabitq: &RaBitQIndex,
            prep: &joule_db_core::index::rabitq::PreparedRaBitQQuery,
            ef: usize,
            open_beam: &mut BinaryHeap<MinCand>,
            best_beam: &mut BinaryHeap<MaxResult>,
            visited_scored: &mut BTreeSet<u64>,
            quantized_dist_evals: &mut usize,
            cand_id: u64,
            via_two_hop: bool,
        ) {
            if !visited_scored.insert(cand_id) {
                return;
            }
            let Some(est) = rabitq.estimate_id(cand_id, prep) else {
                return;
            };
            *quantized_dist_evals += 1;
            let optimistic_lb = (est.squared_l2 - 0.35 * est.error_bound).max(0.0);
            let should_enter =
                best_beam.len() < ef || best_beam.peek().is_some_and(|w| optimistic_lb <= w.sq_l2);
            if should_enter {
                open_beam.push(MinCand {
                    key: optimistic_lb,
                    id: cand_id,
                    two_hop: via_two_hop,
                });
                best_beam.push(MaxResult {
                    sq_l2: est.squared_l2,
                    cos: est.cosine_similarity,
                    err: est.error_bound,
                    id: cand_id,
                    two_hop: via_two_hop,
                });
                if best_beam.len() > ef {
                    let _ = best_beam.pop();
                }
            }
        }

        // Seed multi-entry points across predicate-passing submanifold (`<= 4` deterministic seeds)
        let seed_count = matching_ids.len().min(4);
        let step = (matching_ids.len() / seed_count.max(1)).max(1);
        for si in 0..seed_count {
            let seed_id = matching_ids[(si * step).min(matching_ids.len() - 1)];
            admit_valid_node(
                &self.rabitq,
                &prep,
                ef,
                &mut open_beam,
                &mut best_beam,
                &mut visited_scored,
                &mut quantized_dist_evals,
                seed_id,
                false,
            );
        }

        while let Some(curr) = open_beam.pop() {
            if best_beam.len() >= ef
                && let Some(worst) = best_beam.peek()
                && curr.key > worst.sq_l2
            {
                break;
            }
            let Some(nbrs) = self.adj.get(&curr.id) else {
                continue;
            };
            for &n1 in nbrs {
                if visited_scored.contains(&n1) {
                    continue;
                }
                if passes(n1) {
                    admit_valid_node(
                        &self.rabitq,
                        &prep,
                        ef,
                        &mut open_beam,
                        &mut best_beam,
                        &mut visited_scored,
                        &mut quantized_dist_evals,
                        n1,
                        curr.two_hop,
                    );
                } else {
                    // Zero-vector-decode ACORN-γ 2-hop bridge expansion!
                    if bridge_seen.insert(n1) {
                        filtered_nodes_skipped_zero_dist += 1;
                        if let Some(nbrs2) = self.adj.get(&n1) {
                            for &n2 in nbrs2 {
                                if !visited_scored.contains(&n2) && passes(n2) {
                                    acorn_two_hop_bridges += 1;
                                    admit_valid_node(
                                        &self.rabitq,
                                        &prep,
                                        ef,
                                        &mut open_beam,
                                        &mut best_beam,
                                        &mut visited_scored,
                                        &mut quantized_dist_evals,
                                        n2,
                                        true,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut finalists: Vec<MaxResult> = best_beam.into_vec();
        let shortlist = top_k.saturating_mul(self.cfg.rerank_factor.max(1)).max(top_k);
        finalists.sort_by(|a, b| a.sq_l2.total_cmp(&b.sq_l2));
        finalists.truncate(shortlist);

        let mut hits: Vec<AcornRabitqHit> = finalists
            .into_iter()
            .map(|cand| {
                if self.cfg.exact_rerank
                    && let Some(rescored) = self.rabitq.rescore_exact(cand.id, &q_vec, &prep)
                {
                    AcornRabitqHit {
                        id: cand.id,
                        squared_l2: rescored.squared_l2,
                        cosine_similarity: rescored.cosine_similarity,
                        error_bound: 0.0,
                        two_hop_rescued: cand.two_hop,
                    }
                } else {
                    AcornRabitqHit {
                        id: cand.id,
                        squared_l2: cand.sq_l2,
                        cosine_similarity: cand.cos,
                        error_bound: cand.err,
                        two_hop_rescued: cand.two_hop,
                    }
                }
            })
            .collect();

        hits.sort_by(|a, b| a.squared_l2.total_cmp(&b.squared_l2));
        hits.truncate(top_k);

        AcornRabitqSearchReport {
            hits,
            total_nodes,
            predicate_matching_nodes,
            quantized_dist_evals,
            filtered_nodes_skipped_zero_dist,
            acorn_two_hop_bridges,
            ex_bits,
            quantized_memory_bytes: q_mem,
            compression_ratio: comp_ratio,
        }
    }
}

// ============================================================================
// Dynamic Signed Forward-Push Incremental Personalized PageRank (Zhang SIGMOD'16)
// ============================================================================

/// Ranked node entry returned by [`IncrementalPprSession`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IncrementalPprNode {
    pub id: u64,
    pub ppr_score: f64,
    pub residual: f64,
    pub is_seed: bool,
}

/// Telemetry receipt returned by [`IncrementalPprSession::apply_edge_deltas`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IncrementalPprDeltaReceipt {
    pub node_count: usize,
    pub edge_count: usize,
    pub added_edges: usize,
    pub removed_edges: usize,
    pub local_pushes: usize,
    pub local_edge_touches: usize,
    pub full_power_iter_edge_touches: usize,
    pub work_saved_ratio: f64,
    pub l1_residual_norm: f64,
    pub top_nodes: Vec<IncrementalPprNode>,
}

/// Stateful Forward-Push `(estimate p, residual r)` Personalized PageRank engine
/// supporting `O(|Δ|)` dynamic edge insertions and deletions via exact linear invariant repair:
/// `p(I - αP') + (1 - α)(r + Δr) = (1 - α)s`, where `Δr = (α / (1 - α)) · p · (P' - P)`.
#[derive(Debug, Clone)]
pub struct IncrementalPprSession {
    alpha: f64,
    epsilon: f64,
    nodes: BTreeSet<u64>,
    out_adj: BTreeMap<u64, BTreeSet<u64>>,
    raw_seeds: BTreeMap<u64, f64>,
    teleport: BTreeMap<u64, f64>,
    estimate: BTreeMap<u64, f64>,
    residual: BTreeMap<u64, f64>,
    total_pushes: u64,
}

impl IncrementalPprSession {
    /// Initialize a Forward-Push Personalized PageRank session and converge initial `(p, r)`.
    pub fn new(
        nodes: &[u64],
        edges: &[(u64, u64)],
        seed_weights: &BTreeMap<u64, f64>,
        damping: f64,
        epsilon: f64,
    ) -> Self {
        let mut node_set: BTreeSet<u64> = nodes.iter().copied().collect();
        let mut out_adj: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();
        for &(u, v) in edges {
            node_set.insert(u);
            node_set.insert(v);
            out_adj.entry(u).or_default().insert(v);
        }
        for &k in seed_weights.keys() {
            node_set.insert(k);
        }
        for &n in &node_set {
            out_adj.entry(n).or_default();
        }

        let alpha = damping.clamp(0.05, 0.99);
        let eps = epsilon.clamp(1e-9, 1e-2);
        let teleport = Self::build_teleport(&node_set, seed_weights);
        let estimate: BTreeMap<u64, f64> = node_set.iter().map(|&n| (n, 0.0)).collect();
        let residual = teleport.clone();

        let mut sess = Self {
            alpha,
            epsilon: eps,
            nodes: node_set,
            out_adj,
            raw_seeds: seed_weights.clone(),
            teleport,
            estimate,
            residual,
            total_pushes: 0,
        };
        let _ = sess.run_signed_forward_push();
        sess
    }

    fn build_teleport(
        node_set: &BTreeSet<u64>,
        seed_weights: &BTreeMap<u64, f64>,
    ) -> BTreeMap<u64, f64> {
        let mut tp = BTreeMap::new();
        if node_set.is_empty() {
            return tp;
        }
        let seed_sum: f64 = seed_weights.values().copied().filter(|&w| w > 0.0).sum();
        if seed_sum > 0.0 {
            for &n in node_set {
                let w = seed_weights.get(&n).copied().unwrap_or(0.0).max(0.0);
                tp.insert(n, w / seed_sum);
            }
        } else {
            let unif = 1.0 / (node_set.len() as f64);
            for &n in node_set {
                tp.insert(n, unif);
            }
        }
        tp
    }

    fn distribute_row_delta(&mut self, u: u64, coeff: f64) {
        if coeff.abs() <= 1e-18 {
            return;
        }
        let nbrs_opt = self.out_adj.get(&u).filter(|s| !s.is_empty()).cloned();
        if let Some(nbrs) = nbrs_opt {
            let share = coeff / (nbrs.len() as f64);
            for v in nbrs {
                *self.residual.entry(v).or_insert(0.0) += share;
            }
        } else {
            for (&z, &tp) in &self.teleport {
                if tp > 0.0 {
                    *self.residual.entry(z).or_insert(0.0) += coeff * tp;
                }
            }
        }
    }

    fn run_signed_forward_push(&mut self) -> (usize, usize) {
        let mut queue: VecDeque<u64> = VecDeque::new();
        let mut in_q: BTreeSet<u64> = BTreeSet::new();
        for (&u, &r_u) in &self.residual {
            let deg = self.out_adj.get(&u).map_or(1, |s| s.len().max(1));
            if r_u.abs() > self.epsilon * (deg as f64) && in_q.insert(u) {
                queue.push_back(u);
            }
        }

        let max_steps = self.nodes.len().saturating_mul(2_000).max(10_000);
        let mut pushes = 0usize;
        let mut edge_touches = 0usize;

        while let Some(u) = queue.pop_front() {
            in_q.remove(&u);
            if pushes >= max_steps {
                break;
            }
            let r_u = self.residual.get(&u).copied().unwrap_or(0.0);
            let deg = self.out_adj.get(&u).map_or(1, |s| s.len().max(1));
            if r_u.abs() <= self.epsilon * (deg as f64) {
                continue;
            }

            self.residual.insert(u, 0.0);
            *self.estimate.entry(u).or_insert(0.0) += (1.0 - self.alpha) * r_u;
            pushes += 1;

            let nbrs_opt = self.out_adj.get(&u).filter(|s| !s.is_empty()).cloned();
            if let Some(nbrs) = nbrs_opt {
                edge_touches += nbrs.len();
                let share = self.alpha * r_u / (nbrs.len() as f64);
                for v in nbrs {
                    let nv = {
                        let slot = self.residual.entry(v).or_insert(0.0);
                        *slot += share;
                        *slot
                    };
                    let v_deg = self.out_adj.get(&v).map_or(1, |s| s.len().max(1));
                    if nv.abs() > self.epsilon * (v_deg as f64) && in_q.insert(v) {
                        queue.push_back(v);
                    }
                }
            } else {
                for (&z, &tp) in &self.teleport {
                    if tp > 0.0 {
                        edge_touches += 1;
                        let nz = {
                            let slot = self.residual.entry(z).or_insert(0.0);
                            *slot += self.alpha * r_u * tp;
                            *slot
                        };
                        let z_deg = self.out_adj.get(&z).map_or(1, |s| s.len().max(1));
                        if nz.abs() > self.epsilon * (z_deg as f64) && in_q.insert(z) {
                            queue.push_back(z);
                        }
                    }
                }
            }
        }
        self.total_pushes += pushes as u64;
        (pushes, edge_touches)
    }

    /// Apply dynamic edge insertions and deletions in `O(|Δ|)` local pushes using Zhang et al.'s
    /// exact residual repair `Δr = (α / (1 - α)) · p(u) · (P'_u - P_u)`.
    pub fn apply_edge_deltas(
        &mut self,
        added_edges: &[(u64, u64)],
        removed_edges: &[(u64, u64)],
        top_k: usize,
    ) -> IncrementalPprDeltaReceipt {
        // Ensure any brand-new vertices exist in `nodes`, `out_adj`, `estimate`, `residual`, `teleport`
        let had_explicit_seeds = self.raw_seeds.values().any(|&w| w > 0.0);
        let mut new_vertex_added = false;
        for &(u, v) in added_edges.iter().chain(removed_edges.iter()) {
            for w in [u, v] {
                if self.nodes.insert(w) {
                    new_vertex_added = true;
                    self.out_adj.entry(w).or_default();
                    self.estimate.insert(w, 0.0);
                    self.residual.insert(w, 0.0);
                    if had_explicit_seeds {
                        self.teleport.insert(w, 0.0);
                    }
                }
            }
        }
        if new_vertex_added && !had_explicit_seeds {
            // Rebalance uniform teleportation if no explicit seed_weights were provided
            let old_tp = self.teleport.clone();
            let new_tp = Self::build_teleport(&self.nodes, &self.raw_seeds);
            for (&n, &ntp) in &new_tp {
                let otp = old_tp.get(&n).copied().unwrap_or(0.0);
                *self.residual.entry(n).or_insert(0.0) += ntp - otp;
            }
            self.teleport = new_tp;
        }

        let mut affected_sources: BTreeSet<u64> = BTreeSet::new();
        for &(u, _) in added_edges.iter().chain(removed_edges.iter()) {
            affected_sources.insert(u);
        }

        let scale = self.alpha / (1.0 - self.alpha);
        // 1. Subtract old transition row contribution `-(α/(1-α)) * p(u) * P_old[u, :]`
        for &u in &affected_sources {
            let p_u = self.estimate.get(&u).copied().unwrap_or(0.0);
            self.distribute_row_delta(u, -scale * p_u);
        }

        // 2. Mutate `out_adj`
        let mut applied_adds = 0usize;
        let mut applied_rems = 0usize;
        for &(u, v) in removed_edges {
            if let Some(s) = self.out_adj.get_mut(&u)
                && s.remove(&v)
            {
                applied_rems += 1;
            }
        }
        for &(u, v) in added_edges {
            if self.out_adj.entry(u).or_default().insert(v) {
                applied_adds += 1;
            }
        }

        // 3. Add new transition row contribution `+(α/(1-α)) * p(u) * P_new[u, :]`
        for &u in &affected_sources {
            let p_u = self.estimate.get(&u).copied().unwrap_or(0.0);
            self.distribute_row_delta(u, scale * p_u);
        }

        // 4. Repair stationary convergence locally via signed Forward-Push!
        let (local_pushes, local_edge_touches) = self.run_signed_forward_push();

        let edge_count: usize = self.out_adj.values().map(BTreeSet::len).sum();
        let full_power_iter_edge_touches = edge_count.saturating_mul(30).max(1);
        let work_saved_ratio =
            (full_power_iter_edge_touches as f64) / (local_edge_touches.max(1) as f64);
        let l1_residual_norm: f64 = self.residual.values().map(|r| r.abs()).sum();

        IncrementalPprDeltaReceipt {
            node_count: self.nodes.len(),
            edge_count,
            added_edges: applied_adds,
            removed_edges: applied_rems,
            local_pushes,
            local_edge_touches,
            full_power_iter_edge_touches,
            work_saved_ratio,
            l1_residual_norm,
            top_nodes: self.top_k(top_k),
        }
    }

    /// Return current top-`k` Personalized PageRank nodes (`estimate + (1 - α) * residual`).
    pub fn top_k(&self, k: usize) -> Vec<IncrementalPprNode> {
        let mut items: Vec<IncrementalPprNode> = self
            .nodes
            .iter()
            .map(|&id| {
                let est = self.estimate.get(&id).copied().unwrap_or(0.0);
                let res = self.residual.get(&id).copied().unwrap_or(0.0);
                IncrementalPprNode {
                    id,
                    ppr_score: (est + (1.0 - self.alpha) * res).max(0.0),
                    residual: res,
                    is_seed: self.raw_seeds.get(&id).is_some_and(|&w| w > 0.0),
                }
            })
            .collect();
        items.sort_by(|a, b| {
            b.ppr_score
                .total_cmp(&a.ppr_score)
                .then_with(|| a.id.cmp(&b.id))
        });
        items.truncate(k.max(1));
        items
    }

    /// Compute exact L1 error `||p_inc - p_exact||_1` against full-graph Power Iteration (`iterations`).
    pub fn verify_l1_against_exact(&self, iterations: usize) -> f64 {
        let nodes_vec: Vec<u64> = self.nodes.iter().copied().collect();
        let mut edges_vec: Vec<(u64, u64)> = Vec::new();
        for (&u, set) in &self.out_adj {
            for &v in set {
                edges_vec.push((u, v));
            }
        }
        let exact = HippoRagEngine::personalized_pagerank(
            &nodes_vec,
            &edges_vec,
            &self.raw_seeds,
            self.alpha,
            iterations.max(80),
        );
        nodes_vec
            .iter()
            .map(|&id| {
                let inc = self.estimate.get(&id).copied().unwrap_or(0.0)
                    + (1.0 - self.alpha) * self.residual.get(&id).copied().unwrap_or(0.0);
                let ex = exact.get(&id).copied().unwrap_or(0.0);
                (inc - ex).abs()
            })
            .sum()
    }
}
