//! Generalized Free Join with Column-Oriented Lazy Tries (`COLT`)
//!
//! Implements the **Free Join** framework (Wang, Willsey, Suciu — *SIGMOD 2023*,
//! *"Free Join: Unifying Worst-Case Optimal and Traditional Joins"*) backed by
//! **Column-Oriented Lazy Tries (`COLT`)**:
//!
//! 1. **Zero Upfront Sorting or Full Hash-Table Allocation:** Each relation starts as an
//!    unindexed columnar `ColtRelation` (`columns: Vec<Vec<i64>>`). Neither $O(|R|\log|R|)$
//!    sorting (Leapfrog Triejoin) nor full multi-attribute hash tables are built upfront.
//! 2. **Demand-Driven `COLT` Lazy Expansion:** Only when a prefix bucket is actually probed
//!    during execution—and its row slice exceeds `COLT_INLINE_CAP` (`16` rows)—does `COLT`
//!    lazily partition that slice into an `FxHashMap<i64, ColtBucket>` for the next variable level.
//!    Cold subtrees eliminated by selective upstream predicates are **never indexed at all**.
//! 3. **Arbitrary Hypergraph & Hybrid Cyclic + Acyclic Plans:** Handles triangles ($C_3$),
//!    4-cycles ($C_4$), diamonds ($K_4 - e$), 4-cliques ($K_4$), $k$-cliques, and hybrid
//!    cyclic-core + acyclic-tail joins while preserving **exact SQL bag multiplicities**
//!    ($\prod_r m_r(\mathbf{t}|_{\text{vars}(r)})$).

use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::time::Instant;

/// Fast multiplicative 64-bit integer hasher (`FxHasher` constant) with zero external dependency.
#[derive(Default)]
struct ColtIntHasher(u64);

impl Hasher for ColtIntHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.0 = (i as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<ColtIntHasher>>;

/// Inline row-index threshold below which `COLT` scans cache-resident `u32` indices linearly
/// instead of allocating a hash map (`Wang et al., SIGMOD 2023 §4.2`).
const COLT_INLINE_CAP: usize = 16;

/// Relational atom in a Free Join hypergraph, e.g. `edges(x, y)` or `r1(a, b, c)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FreeJoinAtom {
    pub relation: String,
    pub alias: String,
    pub vars: Vec<String>,
}

/// Columnar integer relation supplied to the Free Join engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FreeJoinRelation {
    pub name: String,
    /// Columnar storage: `cols[col_idx][row_idx]`.
    pub cols: Vec<Vec<i64>>,
}

impl FreeJoinRelation {
    pub fn from_rows(name: impl Into<String>, arity: usize, rows: &[Vec<i64>]) -> Self {
        let mut cols = vec![Vec::with_capacity(rows.len()); arity];
        for r in rows {
            if r.len() >= arity {
                for c in 0..arity {
                    cols[c].push(r[c]);
                }
            }
        }
        Self {
            name: name.into(),
            cols,
        }
    }

    #[inline]
    pub fn num_rows(&self) -> usize {
        self.cols.first().map_or(0, Vec::len)
    }

    #[inline]
    pub fn arity(&self) -> usize {
        self.cols.len()
    }
}

/// Telemetry & execution receipt returned by [`execute_free_join`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FreeJoinReceipt {
    pub variable_order: Vec<String>,
    pub plan_steps: Vec<FreeJoinPlanStepSummary>,
    pub is_cyclic: bool,
    pub atom_count: usize,
    pub lazy_nodes_expanded: u64,
    pub inline_probes_served: u64,
    pub cold_rows_unindexed: u64,
    pub intersections_performed: u64,
    pub total_bag_multiplicity: u64,
    pub output_variables: Vec<String>,
    pub rows: Vec<Vec<i64>>,
    pub truncated: bool,
    pub execution_us: u64,
}

/// Summary of one Free Join factorized step (`cover` relation + `probe` `COLT` tries).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FreeJoinPlanStepSummary {
    pub variable: String,
    pub cover_atom_idx: usize,
    pub cover_alias: String,
    pub probe_atom_indices: Vec<usize>,
}

/// Lazy `COLT` trie node over a specific attribute permutation `col_order` of a `FreeJoinRelation`.
enum ColtNode {
    /// Unexpanded slice of row indices `[start..end)` inside `ColtTrie::row_ids`.
    Unexpanded {
        start: usize,
        end: usize,
        probes: u8,
    },
    /// Materialized hash directory mapping key at `depth` -> child `ColtNode` at `depth + 1`.
    Expanded(FxHashMap<i64, ColtNode>),
    /// Leaf multiplicity for a complete tuple prefix across all `col_order` attributes.
    Leaf { count: u64 },
}

/// Column-Oriented Lazy Trie (`COLT`) bound to one atom in the query hypergraph.
struct ColtTrie<'a> {
    rel: &'a FreeJoinRelation,
    /// Column permutation aligned with the atom's variables in global `variable_order`.
    col_order: Vec<usize>,
    /// Variable indices (into global `variable_order`) at each trie depth `0..col_order.len()`.
    var_levels: Vec<usize>,
    /// Permutation buffer of row IDs partitioned in-place when `Unexpanded` nodes expand!
    row_ids: Vec<u32>,
    root: ColtNode,
    nodes_expanded: u64,
    inline_probes: u64,
    indexed_rows: u64,
}

impl<'a> ColtTrie<'a> {
    fn new(rel: &'a FreeJoinRelation, col_order: Vec<usize>, var_levels: Vec<usize>) -> Self {
        let n = rel.num_rows();
        let row_ids: Vec<u32> = (0..n as u32).collect();
        let root = if col_order.is_empty() {
            ColtNode::Leaf { count: n as u64 }
        } else {
            ColtNode::Unexpanded {
                start: 0,
                end: n,
                probes: 0,
            }
        };
        Self {
            rel,
            col_order,
            var_levels,
            row_ids,
            root,
            nodes_expanded: 0,
            inline_probes: 0,
            indexed_rows: 0,
        }
    }

    /// Expand an `Unexpanded` bucket at `depth` in-place into an `FxHashMap<i64, ColtNode>`.
    fn expand_bucket(
        rel: &FreeJoinRelation,
        col_order: &[usize],
        row_ids: &mut [u32],
        start: usize,
        end: usize,
        depth: usize,
        nodes_expanded: &mut u64,
        indexed_rows: &mut u64,
    ) -> ColtNode {
        *nodes_expanded += 1;
        if depth == 0 {
            *indexed_rows += (end - start) as u64;
        }
        let col = &rel.cols[col_order[depth]];
        let is_last = depth + 1 == col_order.len();
        if is_last {
            let mut counts: FxHashMap<i64, u64> =
                FxHashMap::with_capacity_and_hasher(end - start, Default::default());
            for &rid in &row_ids[start..end] {
                *counts.entry(col[rid as usize]).or_insert(0) += 1;
            }
            let mut map: FxHashMap<i64, ColtNode> =
                FxHashMap::with_capacity_and_hasher(counts.len(), Default::default());
            for (k, cnt) in counts {
                map.insert(k, ColtNode::Leaf { count: cnt });
            }
            return ColtNode::Expanded(map);
        }

        // Partition `row_ids[start..end]` by key at `col_order[depth]` so child `Unexpanded`
        // ranges remain contiguous `[c_start..c_end)` in `row_ids` (`0` per-bucket `Vec` allocs!).
        let mut counts: FxHashMap<i64, usize> = FxHashMap::default();
        for &rid in &row_ids[start..end] {
            *counts.entry(col[rid as usize]).or_insert(0) += 1;
        }
        let mut offsets: FxHashMap<i64, (usize, usize)> =
            FxHashMap::with_capacity_and_hasher(counts.len(), Default::default());
        let mut cur = start;
        for (k, cnt) in counts {
            offsets.insert(k, (cur, cur));
            cur += cnt;
        }
        let scratch: Vec<u32> = row_ids[start..end].to_vec();
        for rid in scratch {
            let k = col[rid as usize];
            if let Some(slot) = offsets.get_mut(&k) {
                row_ids[slot.1] = rid;
                slot.1 += 1;
            }
        }
        let mut map: FxHashMap<i64, ColtNode> =
            FxHashMap::with_capacity_and_hasher(offsets.len(), Default::default());
        for (k, (c_start, c_end)) in offsets {
            map.insert(
                k,
                ColtNode::Unexpanded {
                    start: c_start,
                    end: c_end,
                    probes: 0,
                },
            );
        }
        ColtNode::Expanded(map)
    }

    /// Estimate candidate cardinality at `depth` given bound `prefix_vals[0..depth]`.
    fn estimate_degree(&mut self, prefix_vals: &[i64], depth: usize) -> usize {
        Self::estimate_rec(
            self.rel,
            &self.col_order,
            &mut self.row_ids,
            &mut self.root,
            prefix_vals,
            0,
            depth,
            &mut self.nodes_expanded,
            &mut self.indexed_rows,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn estimate_rec(
        rel: &FreeJoinRelation,
        col_order: &[usize],
        row_ids: &mut [u32],
        node: &mut ColtNode,
        prefix_vals: &[i64],
        cur_d: usize,
        target_d: usize,
        nodes_expanded: &mut u64,
        indexed_rows: &mut u64,
    ) -> usize {
        if cur_d == target_d {
            return match node {
                ColtNode::Unexpanded { start, end, .. } => *end - *start,
                ColtNode::Expanded(map) => map.len(),
                ColtNode::Leaf { count } => (*count).min(1) as usize,
            };
        }
        if let ColtNode::Unexpanded { start, end, probes } = node {
            let len = *end - *start;
            if len <= COLT_INLINE_CAP && *probes < 2 {
                *probes = probes.saturating_add(1);
                return len;
            }
            let st = *start;
            let en = *end;
            *node = Self::expand_bucket(
                rel,
                col_order,
                row_ids,
                st,
                en,
                cur_d,
                nodes_expanded,
                indexed_rows,
            );
        }
        match node {
            ColtNode::Expanded(map) => {
                if let Some(child) = map.get_mut(&prefix_vals[cur_d]) {
                    Self::estimate_rec(
                        rel,
                        col_order,
                        row_ids,
                        child,
                        prefix_vals,
                        cur_d + 1,
                        target_d,
                        nodes_expanded,
                        indexed_rows,
                    )
                } else {
                    0
                }
            }
            _ => 0,
        }
    }

    /// Enumerate distinct `(key, multiplicity_if_leaf)` candidates at `depth` for the cover atom!
    fn enumerate_keys_at(&mut self, prefix_vals: &[i64], depth: usize, out: &mut Vec<(i64, u64)>) {
        out.clear();
        Self::enumerate_rec(
            self.rel,
            &self.col_order,
            &mut self.row_ids,
            &mut self.root,
            prefix_vals,
            0,
            depth,
            &mut self.nodes_expanded,
            &mut self.inline_probes,
            &mut self.indexed_rows,
            out,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn enumerate_rec(
        rel: &FreeJoinRelation,
        col_order: &[usize],
        row_ids: &mut [u32],
        node: &mut ColtNode,
        prefix_vals: &[i64],
        cur_d: usize,
        target_d: usize,
        nodes_expanded: &mut u64,
        inline_probes: &mut u64,
        indexed_rows: &mut u64,
        out: &mut Vec<(i64, u64)>,
    ) {
        if cur_d == target_d {
            let is_last = target_d + 1 == col_order.len();
            if let ColtNode::Unexpanded { start, end, .. } = node {
                let st = *start;
                let en = *end;
                if en - st <= COLT_INLINE_CAP {
                    *inline_probes += 1;
                    let col = &rel.cols[col_order[target_d]];
                    for &rid in &row_ids[st..en] {
                        let k = col[rid as usize];
                        if let Some(entry) = out.iter_mut().find(|(ek, _)| *ek == k) {
                            if is_last {
                                entry.1 += 1;
                            }
                        } else {
                            out.push((k, 1));
                        }
                    }
                    return;
                }
                *node = Self::expand_bucket(
                    rel,
                    col_order,
                    row_ids,
                    st,
                    en,
                    target_d,
                    nodes_expanded,
                    indexed_rows,
                );
            }
            if let ColtNode::Expanded(map) = node {
                out.reserve(map.len());
                for (&k, child) in map.iter() {
                    let mult = match child {
                        ColtNode::Leaf { count } => *count,
                        _ => 1,
                    };
                    out.push((k, mult));
                }
            }
            return;
        }

        // Navigate down `cur_d < target_d`
        if let ColtNode::Unexpanded { start, end, probes } = node {
            let st = *start;
            let en = *end;
            if en - st <= COLT_INLINE_CAP && *probes < 2 {
                *probes = probes.saturating_add(1);
                *inline_probes += 1;
                let is_last = target_d + 1 == col_order.len();
                let target_col = &rel.cols[col_order[target_d]];
                'row_scan: for &rid in &row_ids[st..en] {
                    let r = rid as usize;
                    for (d, &pv) in prefix_vals.iter().enumerate().take(target_d).skip(cur_d) {
                        if rel.cols[col_order[d]][r] != pv {
                            continue 'row_scan;
                        }
                    }
                    let k = target_col[r];
                    if let Some(entry) = out.iter_mut().find(|(ek, _)| *ek == k) {
                        if is_last {
                            entry.1 += 1;
                        }
                    } else {
                        out.push((k, 1));
                    }
                }
                return;
            }
            *node = Self::expand_bucket(
                rel,
                col_order,
                row_ids,
                st,
                en,
                cur_d,
                nodes_expanded,
                indexed_rows,
            );
        }
        if let ColtNode::Expanded(map) = node
            && let Some(child) = map.get_mut(&prefix_vals[cur_d])
        {
            Self::enumerate_rec(
                rel,
                col_order,
                row_ids,
                child,
                prefix_vals,
                cur_d + 1,
                target_d,
                nodes_expanded,
                inline_probes,
                indexed_rows,
                out,
            );
        }
    }

    /// Probe whether `prefix_vals[0..=depth]` exists in this `COLT` trie!
    /// Returns `0` if absent, `> 0` exact tuple multiplicity if `depth + 1 == col_order.len()`,
    /// or `1` if a non-leaf prefix exists.
    fn probe_prefix(&mut self, prefix_vals: &[i64], depth: usize) -> u64 {
        Self::probe_rec(
            self.rel,
            &self.col_order,
            &mut self.row_ids,
            &mut self.root,
            prefix_vals,
            0,
            depth,
            &mut self.nodes_expanded,
            &mut self.inline_probes,
            &mut self.indexed_rows,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn probe_rec(
        rel: &FreeJoinRelation,
        col_order: &[usize],
        row_ids: &mut [u32],
        node: &mut ColtNode,
        prefix_vals: &[i64],
        cur_d: usize,
        target_d: usize,
        nodes_expanded: &mut u64,
        inline_probes: &mut u64,
        indexed_rows: &mut u64,
    ) -> u64 {
        match node {
            ColtNode::Leaf { count } => *count,
            ColtNode::Unexpanded { start, end, probes } => {
                let st = *start;
                let en = *end;
                if en - st <= COLT_INLINE_CAP && *probes < 3 {
                    *probes = probes.saturating_add(1);
                    *inline_probes += 1;
                    let is_last = target_d + 1 == col_order.len();
                    let mut matches = 0u64;
                    'scan: for &rid in &row_ids[st..en] {
                        let r = rid as usize;
                        for (d, &pv) in prefix_vals.iter().enumerate().take(target_d + 1).skip(cur_d)
                        {
                            if rel.cols[col_order[d]][r] != pv {
                                continue 'scan;
                            }
                        }
                        if is_last {
                            matches += 1;
                        } else {
                            return 1;
                        }
                    }
                    return matches;
                }
                *node = Self::expand_bucket(
                    rel,
                    col_order,
                    row_ids,
                    st,
                    en,
                    cur_d,
                    nodes_expanded,
                    indexed_rows,
                );
                Self::probe_rec(
                    rel,
                    col_order,
                    row_ids,
                    node,
                    prefix_vals,
                    cur_d,
                    target_d,
                    nodes_expanded,
                    inline_probes,
                    indexed_rows,
                )
            }
            ColtNode::Expanded(map) => {
                let Some(child) = map.get_mut(&prefix_vals[cur_d]) else {
                    return 0;
                };
                if cur_d == target_d {
                    return match child {
                        ColtNode::Leaf { count } => *count,
                        ColtNode::Unexpanded { start, end, .. } => u64::from(*end > *start),
                        ColtNode::Expanded(m) => u64::from(!m.is_empty()),
                    };
                }
                Self::probe_rec(
                    rel,
                    col_order,
                    row_ids,
                    child,
                    prefix_vals,
                    cur_d + 1,
                    target_d,
                    nodes_expanded,
                    inline_probes,
                    indexed_rows,
                )
            }
        }
    }
}

/// Detect whether a hypergraph is cyclic via GYO (Graham-Yu-Ozsoyoglu) ear reduction!
pub fn is_hypergraph_cyclic(atoms: &[FreeJoinAtom]) -> bool {
    if atoms.len() < 3 {
        return false;
    }
    let mut active_edges: Vec<BTreeSet<String>> = atoms
        .iter()
        .map(|a| a.vars.iter().cloned().collect::<BTreeSet<String>>())
        .filter(|s| !s.is_empty())
        .collect();

    loop {
        let mut changed = false;
        // 1. Remove vertices that appear in at most 1 hyperedge
        let mut freq: HashMap<String, usize> = HashMap::new();
        for e in &active_edges {
            for v in e {
                *freq.entry(v.clone()).or_insert(0) += 1;
            }
        }
        for e in &mut active_edges {
            let before = e.len();
            e.retain(|v| freq.get(v).copied().unwrap_or(0) > 1);
            if e.len() != before {
                changed = true;
            }
        }
        active_edges.retain(|e| !e.is_empty());

        // 2. Remove hyperedges contained in another hyperedge (`e_i ⊆ e_j`)
        let mut keep = vec![true; active_edges.len()];
        for i in 0..active_edges.len() {
            if !keep[i] {
                continue;
            }
            for j in 0..active_edges.len() {
                if i != j && keep[j] && active_edges[i].is_subset(&active_edges[j]) {
                    keep[i] = false;
                    changed = true;
                    break;
                }
            }
        }
        let mut next = Vec::with_capacity(active_edges.len());
        for (e, k) in active_edges.into_iter().zip(keep) {
            if k {
                next.push(e);
            }
        }
        active_edges = next;
        if !changed || active_edges.is_empty() {
            break;
        }
    }
    !active_edges.is_empty()
}

/// Compute a worst-case-optimal variable order:
/// prioritizes variables participating in the most atoms (cyclic core variables first!),
/// breaking ties by smallest minimum relation cardinality and connected prefix adjacency.
pub fn compute_free_join_variable_order(
    atoms: &[FreeJoinAtom],
    rel_map: &HashMap<String, &FreeJoinRelation>,
) -> Vec<String> {
    let mut all_vars: BTreeSet<String> = BTreeSet::new();
    let mut var_atoms: HashMap<String, Vec<usize>> = HashMap::new();
    for (ai, atom) in atoms.iter().enumerate() {
        for v in &atom.vars {
            all_vars.insert(v.clone());
            let list = var_atoms.entry(v.clone()).or_default();
            if !list.contains(&ai) {
                list.push(ai);
            }
        }
    }

    let mut chosen: Vec<String> = Vec::with_capacity(all_vars.len());
    let mut chosen_set: HashSet<String> = HashSet::with_capacity(all_vars.len());

    while chosen.len() < all_vars.len() {
        let best = all_vars
            .iter()
            .filter(|v| !chosen_set.contains(*v))
            .max_by(|va, vb| {
                let list_a = var_atoms.get(*va).map(Vec::as_slice).unwrap_or(&[]);
                let list_b = var_atoms.get(*vb).map(Vec::as_slice).unwrap_or(&[]);
                // Count how many atoms containing `v` already have at least 1 bound variable (connectedness!)
                let conn_a = list_a
                    .iter()
                    .filter(|&&ai| atoms[ai].vars.iter().any(|x| chosen_set.contains(x)))
                    .count();
                let conn_b = list_b
                    .iter()
                    .filter(|&&ai| atoms[ai].vars.iter().any(|x| chosen_set.contains(x)))
                    .count();
                let deg_a = list_a.len();
                let deg_b = list_b.len();
                let min_card_a = list_a
                    .iter()
                    .filter_map(|&ai| rel_map.get(&atoms[ai].relation).map(|r| r.num_rows()))
                    .min()
                    .unwrap_or(usize::MAX);
                let min_card_b = list_b
                    .iter()
                    .filter_map(|&ai| rel_map.get(&atoms[ai].relation).map(|r| r.num_rows()))
                    .min()
                    .unwrap_or(usize::MAX);

                // First variable: highest degree, smallest relation; subsequent: connected + highest degree!
                let key_a = (usize::from(conn_a > 0), deg_a, conn_a, std::cmp::Reverse(min_card_a));
                let key_b = (usize::from(conn_b > 0), deg_b, conn_b, std::cmp::Reverse(min_card_b));
                key_a.cmp(&key_b).then_with(|| vb.cmp(va))
            });
        let Some(next_v) = best.cloned() else {
            break;
        };
        chosen_set.insert(next_v.clone());
        chosen.push(next_v);
    }
    chosen
}

/// Parse compact Datalog-style Free Join specification, e.g.:
/// `"edges(x, y); edges(y, z); edges(z, w); edges(w, x)"` or `"r1(a,b), r2(b,c), r3(c,a)"`.
pub fn parse_free_join_spec(spec: &str) -> Result<Vec<FreeJoinAtom>, String> {
    let mut atoms = Vec::new();
    let mut cur = String::new();
    let mut depth = 0usize;
    for ch in spec.chars() {
        match ch {
            '(' => {
                depth += 1;
                cur.push(ch);
            }
            ')' => {
                depth = depth.saturating_sub(1);
                cur.push(ch);
            }
            ';' | ',' if depth == 0 => {
                if !cur.trim().is_empty() {
                    atoms.push(parse_single_atom(cur.trim(), atoms.len())?);
                }
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() {
        atoms.push(parse_single_atom(cur.trim(), atoms.len())?);
    }
    if atoms.is_empty() {
        return Err("FREE_JOIN specification contains zero atoms".to_string());
    }
    Ok(atoms)
}

fn parse_single_atom(raw: &str, idx: usize) -> Result<FreeJoinAtom, String> {
    let Some(lp) = raw.find('(') else {
        return Err(format!("atom '{raw}' missing '('"));
    };
    let Some(rp) = raw.rfind(')') else {
        return Err(format!("atom '{raw}' missing ')'"));
    };
    if rp <= lp {
        return Err(format!("invalid atom syntax '{raw}'"));
    }
    let head = raw[..lp].trim();
    let (relation, alias) = if let Some((r, a)) = head.split_once(" as ") {
        (r.trim().to_string(), a.trim().to_string())
    } else if let Some((r, a)) = head.split_once(':') {
        (r.trim().to_string(), a.trim().to_string())
    } else {
        (head.to_string(), format!("{head}_{idx}"))
    };
    let vars: Vec<String> = raw[lp + 1..rp]
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    if relation.is_empty() || vars.is_empty() {
        return Err(format!("atom '{raw}' must have non-empty relation and variables"));
    }
    Ok(FreeJoinAtom {
        relation,
        alias,
        vars,
    })
}

/// Execute a generalized **Free Join** with `COLT` Column-Oriented Lazy Tries!
///
/// - If `max_rows == Some(0)`, computes exact SQL bag `COUNT(*)` (`total_bag_multiplicity`)
///   without materializing output rows!
/// - Otherwise materializes up to `max_rows` rows (expanding bag multiplicity `> 1` into repeated
///   SQL bag rows up to `max_rows`, while always tracking exact `total_bag_multiplicity`).
pub fn execute_free_join(
    atoms: &[FreeJoinAtom],
    relations: &[FreeJoinRelation],
    output_vars: Option<&[String]>,
    max_rows: Option<usize>,
) -> Result<FreeJoinReceipt, String> {
    let t0 = Instant::now();
    if atoms.is_empty() {
        return Err("execute_free_join requires at least 1 atom".to_string());
    }

    let mut rel_map: HashMap<String, &FreeJoinRelation> = HashMap::with_capacity(relations.len());
    for r in relations {
        rel_map.insert(r.name.to_ascii_lowercase(), r);
    }

    let norm_atoms: Vec<FreeJoinAtom> = atoms
        .iter()
        .map(|a| FreeJoinAtom {
            relation: a.relation.to_ascii_lowercase(),
            alias: a.alias.clone(),
            vars: a.vars.iter().map(|v| v.to_ascii_lowercase()).collect(),
        })
        .collect();

    for a in &norm_atoms {
        let Some(r) = rel_map.get(&a.relation) else {
            return Err(format!("relation '{}' not found", a.relation));
        };
        if a.vars.len() > r.arity() {
            return Err(format!(
                "atom '{}' binds {} variables, but '{}' has arity {}",
                a.alias,
                a.vars.len(),
                a.relation,
                r.arity()
            ));
        }
    }

    let is_cyclic = is_hypergraph_cyclic(&norm_atoms);
    let var_order = compute_free_join_variable_order(&norm_atoms, &rel_map);
    let var_pos: HashMap<String, usize> = var_order
        .iter()
        .enumerate()
        .map(|(i, v)| (v.clone(), i))
        .collect();

    let out_vars: Vec<String> = match output_vars {
        Some(ov) if !ov.is_empty() => ov.iter().map(|s| s.to_ascii_lowercase()).collect(),
        _ => var_order.clone(),
    };
    let mut out_var_indices = Vec::with_capacity(out_vars.len());
    for ov in &out_vars {
        let Some(&vi) = var_pos.get(ov) else {
            return Err(format!("output variable '{ov}' does not appear in atoms"));
        };
        out_var_indices.push(vi);
    }

    // Build one `ColtTrie` per atom (handling repeated variables in the same atom like `r(x, x)` via self-filter!)
    let mut self_filtered_rels: Vec<Option<FreeJoinRelation>> = Vec::with_capacity(norm_atoms.len());
    for a in &norm_atoms {
        let base_rel = rel_map
            .get(&a.relation)
            .copied()
            .ok_or_else(|| format!("relation '{}' missing", a.relation))?;
        let mut seen: HashMap<&str, usize> = HashMap::new();
        let mut eq_pairs: Vec<(usize, usize)> = Vec::new();
        for (ci, v) in a.vars.iter().enumerate() {
            if let Some(&prev_ci) = seen.get(v.as_str()) {
                eq_pairs.push((prev_ci, ci));
            } else {
                seen.insert(v.as_str(), ci);
            }
        }
        if eq_pairs.is_empty() {
            self_filtered_rels.push(None);
        } else {
            let mut filtered_cols = vec![Vec::new(); base_rel.arity()];
            'rloop: for r in 0..base_rel.num_rows() {
                for &(c1, c2) in &eq_pairs {
                    if base_rel.cols[c1][r] != base_rel.cols[c2][r] {
                        continue 'rloop;
                    }
                }
                for c in 0..base_rel.arity() {
                    filtered_cols[c].push(base_rel.cols[c][r]);
                }
            }
            self_filtered_rels.push(Some(FreeJoinRelation {
                name: base_rel.name.clone(),
                cols: filtered_cols,
            }));
        }
    }

    let mut tries: Vec<ColtTrie<'_>> = Vec::with_capacity(norm_atoms.len());
    // For each variable `vi` in `0..var_order.len()`, list `(atom_idx, depth_in_atom_trie)`!
    let mut level_participants: Vec<Vec<(usize, usize)>> = vec![Vec::new(); var_order.len()];

    for (ai, a) in norm_atoms.iter().enumerate() {
        let rel_ref: &FreeJoinRelation = match &self_filtered_rels[ai] {
            Some(sf) => sf,
            None => rel_map
                .get(&a.relation)
                .copied()
                .ok_or_else(|| format!("relation '{}' missing", a.relation))?,
        };
        // Deduplicate `(var_idx, first_col_idx)` sorted by global `var_order`!
        let mut vp: Vec<(usize, usize)> = Vec::with_capacity(a.vars.len());
        for (ci, v) in a.vars.iter().enumerate() {
            let vi = var_pos[v];
            if !vp.iter().any(|(existing_vi, _)| *existing_vi == vi) {
                vp.push((vi, ci));
            }
        }
        vp.sort_by_key(|(vi, _)| *vi);
        let var_levels: Vec<usize> = vp.iter().map(|(vi, _)| *vi).collect();
        let col_order: Vec<usize> = vp.iter().map(|(_, ci)| *ci).collect();
        for (depth, &vi) in var_levels.iter().enumerate() {
            level_participants[vi].push((ai, depth));
        }
        tries.push(ColtTrie::new(rel_ref, col_order, var_levels));
    }

    // Build static plan summary (`cover` chosen dynamically per binding via adaptive min-cardinality COLT!)
    let mut plan_steps = Vec::with_capacity(var_order.len());
    for (vi, vname) in var_order.iter().enumerate() {
        let parts = &level_participants[vi];
        let best_cover = parts
            .iter()
            .min_by_key(|&&(ai, _)| tries[ai].rel.num_rows())
            .map_or(0, |&(ai, _)| ai);
        let probes: Vec<usize> = parts
            .iter()
            .map(|&(ai, _)| ai)
            .filter(|&ai| ai != best_cover)
            .collect();
        plan_steps.push(FreeJoinPlanStepSummary {
            variable: vname.clone(),
            cover_atom_idx: best_cover,
            cover_alias: norm_atoms
                .get(best_cover)
                .map_or_else(String::new, |a| a.alias.clone()),
            probe_atom_indices: probes,
        });
    }

    let num_vars = var_order.len();
    let row_cap = max_rows.unwrap_or(100_000);
    let mut tuple_binding = vec![0i64; num_vars];
    // Per-atom scratch prefix buffer `[i64; max_arity]`
    let mut atom_prefixes: Vec<Vec<i64>> = tries
        .iter()
        .map(|t| vec![0i64; t.col_order.len()])
        .collect();
    let mut cands_per_level: Vec<Vec<(i64, u64)>> = (0..num_vars).map(|_| Vec::new()).collect();

    let mut intersections_performed = 0u64;
    let mut total_bag_multiplicity = 0u64;
    let mut out_rows: Vec<Vec<i64>> = Vec::new();
    let mut truncated = false;

    // Recursive adaptive Free Join + COLT evaluator!
    #[allow(clippy::too_many_arguments)]
    fn eval_level(
        vi: usize,
        num_vars: usize,
        level_participants: &[Vec<(usize, usize)>],
        tries: &mut [ColtTrie<'_>],
        atom_prefixes: &mut [Vec<i64>],
        cands_per_level: &mut [Vec<(i64, u64)>],
        tuple_binding: &mut [i64],
        acc_mult: u64,
        out_var_indices: &[usize],
        row_cap: usize,
        intersections: &mut u64,
        total_mult: &mut u64,
        out_rows: &mut Vec<Vec<i64>>,
        truncated: &mut bool,
    ) {
        if vi == num_vars {
            *total_mult = total_mult.saturating_add(acc_mult);
            if row_cap > 0 {
                let emit_n = (row_cap.saturating_sub(out_rows.len())).min(acc_mult as usize);
                if emit_n < acc_mult as usize {
                    *truncated = true;
                }
                if emit_n > 0 {
                    let proj: Vec<i64> = out_var_indices
                        .iter()
                        .map(|&idx| tuple_binding[idx])
                        .collect();
                    for _ in 0..emit_n {
                        out_rows.push(proj.clone());
                    }
                }
            }
            return;
        }

        let parts = &level_participants[vi];
        if parts.is_empty() {
            return;
        }

        // Adaptive Free Join cover selection (`SIGMOD 2023 §3.3`): pick the participant whose
        // `COLT` bucket for the current prefix has the smallest estimated degree!
        let mut cover_idx_in_parts = 0usize;
        if parts.len() > 1 {
            let mut best_est = usize::MAX;
            for (pi, &(ai, depth)) in parts.iter().enumerate() {
                let est = tries[ai].estimate_degree(&atom_prefixes[ai], depth);
                if est < best_est {
                    best_est = est;
                    cover_idx_in_parts = pi;
                    if est == 0 {
                        break;
                    }
                }
            }
            if best_est == 0 {
                return;
            }
        }

        let (cover_ai, cover_depth) = parts[cover_idx_in_parts];
        let cover_is_leaf = cover_depth + 1 == tries[cover_ai].col_order.len();
        let mut local_cands = std::mem::take(&mut cands_per_level[vi]);
        tries[cover_ai].enumerate_keys_at(&atom_prefixes[cover_ai], cover_depth, &mut local_cands);

        'cand_loop: for &(val, cover_mult) in &local_cands {
            let mut step_mult = if cover_is_leaf {
                acc_mult.saturating_mul(cover_mult)
            } else {
                acc_mult
            };
            atom_prefixes[cover_ai][cover_depth] = val;

            for (pi, &(probe_ai, probe_depth)) in parts.iter().enumerate() {
                if pi == cover_idx_in_parts {
                    continue;
                }
                *intersections += 1;
                atom_prefixes[probe_ai][probe_depth] = val;
                let m = tries[probe_ai].probe_prefix(&atom_prefixes[probe_ai], probe_depth);
                if m == 0 {
                    continue 'cand_loop;
                }
                if probe_depth + 1 == tries[probe_ai].col_order.len() {
                    step_mult = step_mult.saturating_mul(m);
                }
            }

            tuple_binding[vi] = val;
            eval_level(
                vi + 1,
                num_vars,
                level_participants,
                tries,
                atom_prefixes,
                cands_per_level,
                tuple_binding,
                step_mult,
                out_var_indices,
                row_cap,
                intersections,
                total_mult,
                out_rows,
                truncated,
            );
        }

        cands_per_level[vi] = local_cands;
    }

    eval_level(
        0,
        num_vars,
        &level_participants,
        &mut tries,
        &mut atom_prefixes,
        &mut cands_per_level,
        &mut tuple_binding,
        1,
        &out_var_indices,
        row_cap,
        &mut intersections_performed,
        &mut total_bag_multiplicity,
        &mut out_rows,
        &mut truncated,
    );

    let lazy_nodes_expanded: u64 = tries.iter().map(|t| t.nodes_expanded).sum();
    let inline_probes_served: u64 = tries.iter().map(|t| t.inline_probes).sum();
    let cold_rows_unindexed: u64 = tries
        .iter()
        .map(|t| (t.rel.num_rows() as u64).saturating_sub(t.indexed_rows))
        .sum();

    Ok(FreeJoinReceipt {
        variable_order: var_order,
        plan_steps,
        is_cyclic,
        atom_count: norm_atoms.len(),
        lazy_nodes_expanded,
        inline_probes_served,
        cold_rows_unindexed,
        intersections_performed,
        total_bag_multiplicity,
        output_variables: out_vars,
        rows: out_rows,
        truncated,
        execution_us: t0.elapsed().as_micros() as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_free_join_4_cycle_and_k4_clique_exact_bag_multiplicity() {
        // 4-cycle 1->2->3->4->1 PLUS high-degree hub 99 with 200 dangling spokes (cold subtrees!)
        let mut rows = vec![vec![1, 2], vec![2, 3], vec![3, 4], vec![4, 1]];
        for s in 100..300 {
            rows.push(vec![99, s]);
        }
        let edges = FreeJoinRelation::from_rows("edges", 2, &rows);
        let atoms =
            parse_free_join_spec("edges(x, y); edges(y, z); edges(z, w); edges(w, x)").unwrap();
        assert!(is_hypergraph_cyclic(&atoms));
        let receipt = execute_free_join(&atoms, &[edges], None, Some(100)).unwrap();
        // Directed 4-cycle 1->2->3->4->1 has 4 rotational embeddings!
        assert_eq!(receipt.total_bag_multiplicity, 4);
        assert_eq!(receipt.rows.len(), 4);

        // Complete K4 clique on {1, 2, 3, 4} (directed a < b): 1 embedding!
        let mut k4_rows = Vec::new();
        for a in 1..=4 {
            for b in (a + 1)..=4 {
                k4_rows.push(vec![a, b]);
            }
        }
        let k4_rel = FreeJoinRelation::from_rows("g", 2, &k4_rows);
        let k4_atoms = parse_free_join_spec(
            "g(a, b); g(a, c); g(a, d); g(b, c); g(b, d); g(c, d)",
        )
        .unwrap();
        let k4_res = execute_free_join(&k4_atoms, &[k4_rel], None, Some(50)).unwrap();
        assert_eq!(k4_res.total_bag_multiplicity, 1);
        assert_eq!(k4_res.rows, vec![vec![1, 2, 3, 4]]);
    }
}
