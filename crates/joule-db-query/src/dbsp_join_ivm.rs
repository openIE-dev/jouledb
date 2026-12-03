//! Bilinear `DBSP` Z-Set Join + `GROUP BY` Incremental View Maintenance (`dbsp_join_ivm`).
//!
//! Literature foundation:
//! - Budiu, Chajed, McSherry, Ryzhyk, & Tannen (*PVLDB 2023 Best Paper*, **DBSP: Automatic
//!   Incremental View Maintenance for Rich Query Languages**):
//!   Every relational equi-join $A \bowtie_K B$ is a **bilinear operator** over $\mathbb{Z}$-sets
//!   (multisets with signed integer multiplicities $+w$ for insertions and $-w$ for retractions):
//!   $$\Delta(A \bowtie B) = (\Delta A \bowtie B_{\text{prev}}) + (A_{\text{prev}} \bowtie \Delta B) + (\Delta A \bowtie \Delta B)$$
//!   Followed by linear $\mathbb{Z}$-module homomorphisms `GROUP BY` `SUM` and `COUNT`:
//!   $$\Delta(\text{SUM}(V)) = \sum_{(g, v, w) \in \Delta(A \bowtie B)} w \cdot v$$
//!   Work per incremental tick is strictly proportional to $O(|\Delta A| \cdot \text{deg}_B + |\Delta B| \cdot \text{deg}_A)$
//!   rather than $O(|A| + |B|)$, achieving exact algebraic equivalence (`0.0` drift) with full recomputation!

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Join measure combination mode across matched `(left, right)` tuples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DbspJoinMeasureOp {
    /// `left.measure * right.measure` (e.g. `quantity * unit_price` or `revenue * weight`).
    #[default]
    Product,
    /// `left.measure + right.measure`.
    Sum,
    /// `left.measure`.
    LeftOnly,
    /// `right.measure`.
    RightOnly,
}

impl DbspJoinMeasureOp {
    pub fn parse_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "sum" | "add" | "+" => Self::Sum,
            "left" | "left_only" => Self::LeftOnly,
            "right" | "right_only" => Self::RightOnly,
            _ => Self::Product,
        }
    }

    #[inline]
    pub fn combine(self, l_val: f64, r_val: f64) -> f64 {
        match self {
            Self::Product => l_val * r_val,
            Self::Sum => l_val + r_val,
            Self::LeftOnly => l_val,
            Self::RightOnly => r_val,
        }
    }
}

/// Signed Z-set tuple delta (`weight > 0` insert, `weight < 0` delete/retraction).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DbspZTuple {
    pub row_id: String,
    pub join_key: String,
    pub group_key: String,
    pub measure: f64,
    #[serde(default = "default_weight_one")]
    pub weight: i64,
}

fn default_weight_one() -> i64 {
    1
}

impl DbspZTuple {
    /// Parse compact tuple spec `row_id:join_key:group_key:measure[:weight],...`.
    pub fn parse_batch_spec(spec: &str) -> Vec<Self> {
        let mut out = Vec::new();
        for item in spec.split([';', ',']) {
            let t = item.trim();
            if t.is_empty() {
                continue;
            }
            let parts: Vec<&str> = t.split(':').collect();
            if parts.len() >= 4
                && let Ok(m) = parts[3].trim().parse::<f64>()
            {
                let w = parts
                    .get(4)
                    .and_then(|s| s.trim().parse::<i64>().ok())
                    .unwrap_or(1);
                if w != 0 {
                    out.push(Self {
                        row_id: parts[0].trim().to_string(),
                        join_key: parts[1].trim().to_string(),
                        group_key: parts[2].trim().to_string(),
                        measure: m,
                        weight: w,
                    });
                }
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
struct StoredRow {
    group_key: String,
    measure: f64,
    weight: i64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DbspGroupAggregate {
    pub group_key: String,
    pub tuple_multiplicity: i64,
    pub weighted_sum: f64,
    pub mean: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DbspJoinDeltaReceipt {
    pub epoch: u64,
    pub delta_left_applied: usize,
    pub delta_right_applied: usize,
    pub bilinear_join_terms_emitted: usize,
    pub left_active_rows: usize,
    pub right_active_rows: usize,
    pub active_groups: usize,
    pub groups: Vec<DbspGroupAggregate>,
    pub max_abs_error_vs_full_join: Option<f64>,
}

/// Per-side CDC watermark cursor bound to `(table, id_col, join_col, group_col, measure_col)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DbspTableCdcCursor {
    pub table: String,
    pub id_col: String,
    pub join_col: String,
    pub group_col: String,
    pub measure_col: String,
    pub epoch: u64,
    pub next_seq: u64,
}

impl DbspTableCdcCursor {
    pub fn matches_spec(
        &self,
        table: &str,
        id_col: &str,
        join_col: &str,
        group_col: &str,
        measure_col: &str,
    ) -> bool {
        self.table == table
            && self.id_col == id_col
            && self.join_col == join_col
            && self.group_col == group_col
            && self.measure_col == measure_col
    }
}

/// Receipt produced when synchronizing live base-table snapshots or zero-scan CDC deltas
/// (`INSERT`/`UPDATE`/`DELETE`) automatically into signed Z-set deltas.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DbspJoinSyncReceipt {
    pub left_inserted: usize,
    pub left_updated: usize,
    pub left_deleted: usize,
    pub left_unchanged: usize,
    pub right_inserted: usize,
    pub right_updated: usize,
    pub right_deleted: usize,
    pub right_unchanged: usize,
    #[serde(default)]
    pub sync_mode: String,
    #[serde(default)]
    pub cdc_events_drained: usize,
    pub delta_receipt: DbspJoinDeltaReceipt,
}

/// Stateful indexed Z-set bilinear join + `GROUP BY` incremental view session.
#[derive(Debug, Clone)]
pub struct DbspJoinIvmSession {
    pub measure_op: DbspJoinMeasureOp,
    pub use_right_group_key: bool,
    epoch: u64,
    /// `join_key -> (row_id -> StoredRow)` for relation `A` (`left`).
    left_index: BTreeMap<String, BTreeMap<String, StoredRow>>,
    /// `join_key -> (row_id -> StoredRow)` for relation `B` (`right`).
    right_index: BTreeMap<String, BTreeMap<String, StoredRow>>,
    left_rows: usize,
    right_rows: usize,
    /// Incremental `GROUP BY` state: `group_key -> (net_multiplicity, weighted_sum)`.
    group_state: BTreeMap<String, (i64, f64)>,
    left_cdc_cursor: Option<DbspTableCdcCursor>,
    right_cdc_cursor: Option<DbspTableCdcCursor>,
}

impl DbspJoinIvmSession {
    pub fn new(measure_op: DbspJoinMeasureOp, use_right_group_key: bool) -> Self {
        Self {
            measure_op,
            use_right_group_key,
            epoch: 0,
            left_index: BTreeMap::new(),
            right_index: BTreeMap::new(),
            left_rows: 0,
            right_rows: 0,
            group_state: BTreeMap::new(),
            left_cdc_cursor: None,
            right_cdc_cursor: None,
        }
    }

    pub fn total_active_rows(&self) -> usize {
        self.left_rows.saturating_add(self.right_rows)
    }

    pub fn cdc_cursors(&self) -> (Option<&DbspTableCdcCursor>, Option<&DbspTableCdcCursor>) {
        (self.left_cdc_cursor.as_ref(), self.right_cdc_cursor.as_ref())
    }

    pub fn set_cdc_cursors(
        &mut self,
        left: Option<DbspTableCdcCursor>,
        right: Option<DbspTableCdcCursor>,
    ) {
        self.left_cdc_cursor = left;
        self.right_cdc_cursor = right;
    }

    pub fn clear_cdc_cursors(&mut self) {
        self.left_cdc_cursor = None;
        self.right_cdc_cursor = None;
    }

    fn coalesce_delta_map(deltas: &[DbspZTuple]) -> BTreeMap<String, Vec<DbspZTuple>> {
        type TupleStateKey = (String, String, u64);
        let mut by_key_state: BTreeMap<String, BTreeMap<TupleStateKey, DbspZTuple>> =
            BTreeMap::new();
        for d in deltas {
            if d.weight == 0 {
                continue;
            }
            let bucket = by_key_state.entry(d.join_key.clone()).or_default();
            let skey = (d.row_id.clone(), d.group_key.clone(), d.measure.to_bits());
            bucket
                .entry(skey)
                .and_modify(|e| {
                    e.weight += d.weight;
                })
                .or_insert_with(|| d.clone());
        }
        let mut out = BTreeMap::new();
        for (k, rmap) in by_key_state {
            let mut non_zero: Vec<DbspZTuple> =
                rmap.into_values().filter(|t| t.weight != 0).collect();
            // Apply retractions (`weight < 0`) before insertions (`weight > 0`) so in-place `row_id` updates replace cleanly!
            non_zero.sort_by_key(|t| i32::from(t.weight > 0));
            if !non_zero.is_empty() {
                out.insert(k, non_zero);
            }
        }
        out
    }

    fn apply_zset_into_index(
        index: &mut BTreeMap<String, BTreeMap<String, StoredRow>>,
        row_counter: &mut usize,
        delta_by_key: &BTreeMap<String, Vec<DbspZTuple>>,
    ) {
        for (jkey, items) in delta_by_key {
            let bucket = index.entry(jkey.clone()).or_default();
            for d in items {
                match bucket.get_mut(&d.row_id) {
                    Some(existing) => {
                        existing.weight += d.weight;
                        existing.measure = d.measure;
                        existing.group_key.clone_from(&d.group_key);
                        if existing.weight == 0 {
                            bucket.remove(&d.row_id);
                            *row_counter = row_counter.saturating_sub(1);
                        }
                    }
                    None if d.weight != 0 => {
                        bucket.insert(
                            d.row_id.clone(),
                            StoredRow {
                                group_key: d.group_key.clone(),
                                measure: d.measure,
                                weight: d.weight,
                            },
                        );
                        *row_counter += 1;
                    }
                    None => {}
                }
            }
            if bucket.is_empty() {
                index.remove(jkey);
            }
        }
    }

    #[inline]
    fn accumulate_group(
        group_state: &mut BTreeMap<String, (i64, f64)>,
        gkey: &str,
        weight_prod: i64,
        val: f64,
    ) {
        if weight_prod == 0 {
            return;
        }
        let entry = group_state.entry(gkey.to_string()).or_insert((0, 0.0));
        entry.0 += weight_prod;
        entry.1 += (weight_prod as f64) * val;
        if entry.0 == 0 && entry.1.abs() < 1e-11 {
            group_state.remove(gkey);
        }
    }

    /// Apply signed Z-set deltas `delta_left` ($\Delta A$) and `delta_right` ($\Delta B$) in
    /// $O(|\Delta A| \cdot \text{deg}_B + |\Delta B| \cdot \text{deg}_A)$ time via the exact DBSP
    /// bilinear join expansion:
    /// $\Delta(A \bowtie B) = (\Delta A \bowtie B_{\text{prev}}) + (A_{\text{prev}} \bowtie \Delta B) + (\Delta A \bowtie \Delta B)$.
    pub fn apply_deltas(
        &mut self,
        delta_left: &[DbspZTuple],
        delta_right: &[DbspZTuple],
        verify_exact: bool,
    ) -> DbspJoinDeltaReceipt {
        self.epoch += 1;
        let dl_map = Self::coalesce_delta_map(delta_left);
        let dr_map = Self::coalesce_delta_map(delta_right);
        let mut join_terms = 0usize;
        let mop = self.measure_op;
        let use_r = self.use_right_group_key;

        // Term 1: `\Delta A \bowtie B_prev`
        for (jkey, dl_rows) in &dl_map {
            if let Some(b_prev_bucket) = self.right_index.get(jkey) {
                for la in dl_rows {
                    for rb in b_prev_bucket.values() {
                        let w = la.weight.saturating_mul(rb.weight);
                        let v = mop.combine(la.measure, rb.measure);
                        let gk = if use_r { &rb.group_key } else { &la.group_key };
                        Self::accumulate_group(&mut self.group_state, gk, w, v);
                        join_terms += 1;
                    }
                }
            }
        }

        // Term 2: `A_prev \bowtie \Delta B`
        for (jkey, dr_rows) in &dr_map {
            if let Some(a_prev_bucket) = self.left_index.get(jkey) {
                for la in a_prev_bucket.values() {
                    for rb in dr_rows {
                        let w = la.weight.saturating_mul(rb.weight);
                        let v = mop.combine(la.measure, rb.measure);
                        let gk = if use_r { &rb.group_key } else { &la.group_key };
                        Self::accumulate_group(&mut self.group_state, gk, w, v);
                        join_terms += 1;
                    }
                }
            }
        }

        // Term 3: `\Delta A \bowtie \Delta B` (simultaneous two-sided stream arrivals!)
        for (jkey, dl_rows) in &dl_map {
            if let Some(dr_rows) = dr_map.get(jkey) {
                for la in dl_rows {
                    for rb in dr_rows {
                        let w = la.weight.saturating_mul(rb.weight);
                        let v = mop.combine(la.measure, rb.measure);
                        let gk = if use_r { &rb.group_key } else { &la.group_key };
                        Self::accumulate_group(&mut self.group_state, gk, w, v);
                        join_terms += 1;
                    }
                }
            }
        }

        // Advance stored indexed Z-set state `I(A) <- A_prev + \Delta A`, `I(B) <- B_prev + \Delta B`
        Self::apply_zset_into_index(&mut self.left_index, &mut self.left_rows, &dl_map);
        Self::apply_zset_into_index(&mut self.right_index, &mut self.right_rows, &dr_map);

        let max_err = verify_exact.then(|| self.verify_exact_full_recompute());
        DbspJoinDeltaReceipt {
            epoch: self.epoch,
            delta_left_applied: delta_left.len(),
            delta_right_applied: delta_right.len(),
            bilinear_join_terms_emitted: join_terms,
            left_active_rows: self.left_rows,
            right_active_rows: self.right_rows,
            active_groups: self.group_state.len(),
            groups: self.current_groups(),
            max_abs_error_vs_full_join: max_err,
        }
    }

    pub fn current_groups(&self) -> Vec<DbspGroupAggregate> {
        self.group_state
            .iter()
            .filter(|(_, (cnt, _))| *cnt != 0)
            .map(|(gk, &(cnt, sum))| DbspGroupAggregate {
                group_key: gk.clone(),
                tuple_multiplicity: cnt,
                weighted_sum: sum,
                mean: if cnt != 0 { sum / (cnt as f64) } else { 0.0 },
            })
            .collect()
    }

    /// Recompute `(A \bowtie B)` from scratch over the full indexed relations and return
    /// $\max_g |\text{IVM}(g) - \text{Exact}(g)|$ (`0.0` up to IEEE-754 rounding).
    pub fn verify_exact_full_recompute(&self) -> f64 {
        let mut scratch: BTreeMap<String, (i64, f64)> = BTreeMap::new();
        for (jkey, l_bucket) in &self.left_index {
            if let Some(r_bucket) = self.right_index.get(jkey) {
                for la in l_bucket.values() {
                    for rb in r_bucket.values() {
                        let w = la.weight.saturating_mul(rb.weight);
                        if w == 0 {
                            continue;
                        }
                        let v = self.measure_op.combine(la.measure, rb.measure);
                        let gk = if self.use_right_group_key {
                            &rb.group_key
                        } else {
                            &la.group_key
                        };
                        let e = scratch.entry(gk.clone()).or_insert((0, 0.0));
                        e.0 += w;
                        e.1 += (w as f64) * v;
                    }
                }
            }
        }
        scratch.retain(|_, (c, _)| *c != 0);

        let mut max_err = 0.0f64;
        for (gk, &(c_ivm, s_ivm)) in &self.group_state {
            if c_ivm == 0 {
                continue;
            }
            let (c_ex, s_ex) = scratch.remove(gk).unwrap_or((0, 0.0));
            let cnt_diff = (c_ivm - c_ex).unsigned_abs() as f64;
            let sum_diff = (s_ivm - s_ex).abs();
            max_err = max_err.max(cnt_diff).max(sum_diff);
        }
        for (_, (c_ex, s_ex)) in scratch {
            max_err = max_err.max(c_ex.unsigned_abs() as f64).max(s_ex.abs());
        }
        max_err
    }

    fn diff_snapshot_side(
        prev_index: &BTreeMap<String, BTreeMap<String, StoredRow>>,
        next_rows: &[DbspZTuple],
    ) -> (Vec<DbspZTuple>, usize, usize, usize, usize) {
        let mut prev_by_id: BTreeMap<&str, (&str, &StoredRow)> = BTreeMap::new();
        for (jkey, bucket) in prev_index {
            for (rid, srow) in bucket {
                if srow.weight != 0 {
                    prev_by_id.insert(rid.as_str(), (jkey.as_str(), srow));
                }
            }
        }
        let mut next_coalesced: BTreeMap<String, DbspZTuple> = BTreeMap::new();
        for nr in next_rows {
            if nr.weight == 0 {
                continue;
            }
            next_coalesced
                .entry(nr.row_id.clone())
                .and_modify(|e| {
                    e.weight += nr.weight;
                    e.join_key.clone_from(&nr.join_key);
                    e.group_key.clone_from(&nr.group_key);
                    e.measure = nr.measure;
                })
                .or_insert_with(|| nr.clone());
        }
        next_coalesced.retain(|_, v| v.weight != 0);

        let mut deltas: Vec<DbspZTuple> = Vec::new();
        let mut inserted = 0usize;
        let mut updated = 0usize;
        let mut deleted = 0usize;
        let mut unchanged = 0usize;

        for (rid, nxt) in &next_coalesced {
            if let Some((old_jk, old_sr)) = prev_by_id.remove(rid.as_str()) {
                let same_jk = old_jk == nxt.join_key;
                let same_gk = old_sr.group_key == nxt.group_key;
                let same_w = old_sr.weight == nxt.weight;
                let same_m = (old_sr.measure - nxt.measure).abs() <= 1e-12;
                if same_jk && same_gk && same_w && same_m {
                    unchanged += 1;
                } else {
                    updated += 1;
                    // Retract previous tuple state (`-old_sr.weight`) and insert updated tuple state (`+nxt.weight`)!
                    deltas.push(DbspZTuple {
                        row_id: rid.clone(),
                        join_key: old_jk.to_string(),
                        group_key: old_sr.group_key.clone(),
                        measure: old_sr.measure,
                        weight: -old_sr.weight,
                    });
                    deltas.push(nxt.clone());
                }
            } else {
                inserted += 1;
                deltas.push(nxt.clone());
            }
        }

        for (rid, (old_jk, old_sr)) in prev_by_id {
            deleted += 1;
            deltas.push(DbspZTuple {
                row_id: rid.to_string(),
                join_key: old_jk.to_string(),
                group_key: old_sr.group_key.clone(),
                measure: old_sr.measure,
                weight: -old_sr.weight,
            });
        }

        (deltas, inserted, updated, deleted, unchanged)
    }

    /// Automatically diff current SQL base-table snapshots `(next_left, next_right)` against the
    /// session's indexed Z-sets to synthesize minimal `INSERT` (`+1`), `DELETE` (`-1`), and
    /// `UPDATE` (`-1` + `+1`, even across changed join keys!) deltas, then execute the exact
    /// bilinear `DBSP` incremental join update.
    pub fn sync_snapshots(
        &mut self,
        next_left: &[DbspZTuple],
        next_right: &[DbspZTuple],
        verify_exact: bool,
    ) -> DbspJoinSyncReceipt {
        self.sync_snapshots_with_mode(next_left, next_right, verify_exact, "snapshot_diff")
    }

    pub fn sync_snapshots_with_mode(
        &mut self,
        next_left: &[DbspZTuple],
        next_right: &[DbspZTuple],
        verify_exact: bool,
        mode: &str,
    ) -> DbspJoinSyncReceipt {
        let (dl, l_ins, l_upd, l_del, l_unc) = Self::diff_snapshot_side(&self.left_index, next_left);
        let (dr, r_ins, r_upd, r_del, r_unc) =
            Self::diff_snapshot_side(&self.right_index, next_right);
        let delta_receipt = self.apply_deltas(&dl, &dr, verify_exact);
        DbspJoinSyncReceipt {
            left_inserted: l_ins,
            left_updated: l_upd,
            left_deleted: l_del,
            left_unchanged: l_unc,
            right_inserted: r_ins,
            right_updated: r_upd,
            right_deleted: r_del,
            right_unchanged: r_unc,
            sync_mode: mode.to_string(),
            cdc_events_drained: 0,
            delta_receipt,
        }
    }

    fn coalesce_cdc_side(
        prev_active_rows: usize,
        transitions: &[(Option<DbspZTuple>, Option<DbspZTuple>)],
    ) -> (Vec<DbspZTuple>, usize, usize, usize, usize) {
        if transitions.is_empty() {
            return (Vec::new(), 0, 0, 0, prev_active_rows);
        }
        let mut by_rid: BTreeMap<String, (Option<DbspZTuple>, Option<DbspZTuple>)> =
            BTreeMap::new();
        let mut apply_one = |rid: String,
                             old_opt: Option<DbspZTuple>,
                             new_opt: Option<DbspZTuple>| {
            by_rid
                .entry(rid)
                .and_modify(|e| {
                    e.1 = new_opt.clone();
                })
                .or_insert((old_opt, new_opt));
        };

        for (old_opt, new_opt) in transitions {
            match (old_opt, new_opt) {
                (Some(old_t), Some(new_t)) if old_t.row_id != new_t.row_id => {
                    apply_one(old_t.row_id.clone(), Some(old_t.clone()), None);
                    apply_one(new_t.row_id.clone(), None, Some(new_t.clone()));
                }
                (Some(old_t), new_other) => {
                    apply_one(
                        old_t.row_id.clone(),
                        Some(old_t.clone()),
                        new_other.clone(),
                    );
                }
                (None, Some(new_t)) => {
                    apply_one(new_t.row_id.clone(), None, Some(new_t.clone()));
                }
                (None, None) => {}
            }
        }

        let mut deltas = Vec::with_capacity(by_rid.len() * 2);
        let mut inserted = 0usize;
        let mut updated = 0usize;
        let mut deleted = 0usize;

        for (rid, (init_old, final_new)) in by_rid {
            match (init_old, final_new) {
                (None, Some(nxt)) if nxt.weight != 0 => {
                    inserted += 1;
                    deltas.push(nxt);
                }
                (Some(old), None) if old.weight != 0 => {
                    deleted += 1;
                    deltas.push(DbspZTuple {
                        row_id: rid,
                        join_key: old.join_key,
                        group_key: old.group_key,
                        measure: old.measure,
                        weight: -old.weight,
                    });
                }
                (Some(old), Some(nxt)) => {
                    let same_jk = old.join_key == nxt.join_key;
                    let same_gk = old.group_key == nxt.group_key;
                    let same_w = old.weight == nxt.weight;
                    let same_m = (old.measure - nxt.measure).abs() <= 1e-12;
                    if !(same_jk && same_gk && same_w && same_m) {
                        updated += 1;
                        deltas.push(DbspZTuple {
                            row_id: rid,
                            join_key: old.join_key,
                            group_key: old.group_key,
                            measure: old.measure,
                            weight: -old.weight,
                        });
                        deltas.push(nxt);
                    }
                }
                _ => {}
            }
        }
        let unchanged = prev_active_rows.saturating_sub(updated.saturating_add(deleted));
        (deltas, inserted, updated, deleted, unchanged)
    }

    /// Apply zero-scan $O(|\Delta L| + |\Delta R|)$ CDC row transitions (`(old_tuple, new_tuple)`)
    /// directly without scanning base tables, advancing both sides' CDC sequence cursors.
    pub fn apply_cdc_transitions(
        &mut self,
        left_transitions: &[(Option<DbspZTuple>, Option<DbspZTuple>)],
        new_left_seq: u64,
        right_transitions: &[(Option<DbspZTuple>, Option<DbspZTuple>)],
        new_right_seq: u64,
        verify_exact: bool,
    ) -> DbspJoinSyncReceipt {
        let prev_l = self.left_rows;
        let prev_r = self.right_rows;
        let (dl, l_ins, l_upd, l_del, l_unc) = Self::coalesce_cdc_side(prev_l, left_transitions);
        let (dr, r_ins, r_upd, r_del, r_unc) = Self::coalesce_cdc_side(prev_r, right_transitions);
        if let Some(ref mut lc) = self.left_cdc_cursor {
            lc.next_seq = new_left_seq;
        }
        if let Some(ref mut rc) = self.right_cdc_cursor {
            rc.next_seq = new_right_seq;
        }
        let delta_receipt = self.apply_deltas(&dl, &dr, verify_exact);
        DbspJoinSyncReceipt {
            left_inserted: l_ins,
            left_updated: l_upd,
            left_deleted: l_del,
            left_unchanged: l_unc,
            right_inserted: r_ins,
            right_updated: r_upd,
            right_deleted: r_del,
            right_unchanged: r_unc,
            sync_mode: "cdc_zero_scan".to_string(),
            cdc_events_drained: left_transitions.len() + right_transitions.len(),
            delta_receipt,
        }
    }
}

// ============================================================================
// Multi-Way (`2..=6` Relations) Telescoping Zero-Scan CDC `DBSP` Z-Set Join IVM
// ============================================================================

/// Schema binding for one relation $R_i$ in a multi-way chain/star equi-join
/// $R_0 \bowtie_{R_0.\text{out} = R_1.\text{in}} R_1 \bowtie \dots \bowtie R_{k-1}$.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DbspMultiTableSpec {
    pub table: String,
    pub id_col: String,
    #[serde(default)]
    pub in_join_col: String,
    #[serde(default)]
    pub out_join_col: String,
    #[serde(default)]
    pub group_col: String,
    #[serde(default)]
    pub measure_col: String,
}

/// Signed Z-set tuple for a multi-way join relation $R_i$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DbspMultiZTuple {
    pub row_id: String,
    pub in_key: String,
    pub out_key: String,
    pub group_key: String,
    pub measure: f64,
    #[serde(default = "default_weight_one")]
    pub weight: i64,
}

#[derive(Debug, Clone)]
struct MultiStoredRow {
    in_key: String,
    out_key: String,
    group_key: String,
    measure: f64,
    weight: i64,
}

#[derive(Debug, Clone, Default)]
struct MultiRelState {
    /// Ground truth by `row_id` for snapshot diffing and exact verification.
    by_row_id: BTreeMap<String, MultiStoredRow>,
    /// Indexed by `in_key -> (row_id -> MultiStoredRow)` for forward expansion ($i > 0$).
    by_in_key: BTreeMap<String, BTreeMap<String, MultiStoredRow>>,
    /// Indexed by `out_key -> (row_id -> MultiStoredRow)` for backward expansion ($i + 1 < k$).
    by_out_key: BTreeMap<String, BTreeMap<String, MultiStoredRow>>,
}

impl MultiRelState {
    fn apply_tuple(&mut self, t: &DbspMultiZTuple, index_in: bool, index_out: bool) {
        if t.weight == 0 {
            return;
        }
        // Remove previous `in_key`/`out_key` index entries if `row_id` already existed
        let next_opt = if let Some(prev) = self.by_row_id.remove(&t.row_id) {
            if index_in
                && let Some(bucket) = self.by_in_key.get_mut(&prev.in_key)
            {
                bucket.remove(&t.row_id);
                if bucket.is_empty() {
                    self.by_in_key.remove(&prev.in_key);
                }
            }
            if index_out
                && let Some(bucket) = self.by_out_key.get_mut(&prev.out_key)
            {
                bucket.remove(&t.row_id);
                if bucket.is_empty() {
                    self.by_out_key.remove(&prev.out_key);
                }
            }
            if prev.in_key == t.in_key
                && prev.out_key == t.out_key
                && prev.group_key == t.group_key
                && (prev.measure - t.measure).abs() <= 1e-12
            {
                let nw = prev.weight + t.weight;
                if nw != 0 {
                    Some(MultiStoredRow {
                        in_key: prev.in_key,
                        out_key: prev.out_key,
                        group_key: prev.group_key,
                        measure: prev.measure,
                        weight: nw,
                    })
                } else {
                    None
                }
            } else if t.weight > 0 {
                Some(MultiStoredRow {
                    in_key: t.in_key.clone(),
                    out_key: t.out_key.clone(),
                    group_key: t.group_key.clone(),
                    measure: t.measure,
                    weight: t.weight,
                })
            } else {
                None
            }
        } else if t.weight > 0 {
            Some(MultiStoredRow {
                in_key: t.in_key.clone(),
                out_key: t.out_key.clone(),
                group_key: t.group_key.clone(),
                measure: t.measure,
                weight: t.weight,
            })
        } else {
            None
        };

        if let Some(nr) = next_opt {
            if index_in {
                self.by_in_key
                    .entry(nr.in_key.clone())
                    .or_default()
                    .insert(t.row_id.clone(), nr.clone());
            }
            if index_out {
                self.by_out_key
                    .entry(nr.out_key.clone())
                    .or_default()
                    .insert(t.row_id.clone(), nr.clone());
            }
            self.by_row_id.insert(t.row_id.clone(), nr);
        }
    }
}

/// Receipt emitted by `DbspMultiWayJoinSession`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DbspMultiJoinSyncReceipt {
    pub epoch: u64,
    pub num_tables: usize,
    pub sync_mode: String,
    pub per_table_deltas_applied: Vec<usize>,
    pub per_table_active_rows: Vec<usize>,
    pub cdc_events_drained: usize,
    pub telescoping_join_terms_emitted: usize,
    pub active_groups: usize,
    pub groups: Vec<DbspGroupAggregate>,
    pub max_abs_error_vs_full_join: Option<f64>,
}

/// Multi-way (`2..=6` tables) telescoping $\mathbb{Z}$-set join + `GROUP BY` IVM session:
/// $$\Delta\left(\bowtie_{i=0}^{k-1} R_i\right) = \sum_{j=0}^{k-1} \left(R_{0..j}^{\text{curr}} \bowtie \Delta R_j \bowtie R_{j+1..k}^{\text{prev}}\right)$$
#[derive(Debug, Clone)]
pub struct DbspMultiWayJoinSession {
    pub specs: Vec<DbspMultiTableSpec>,
    pub group_table_idx: usize,
    pub measure_op: DbspJoinMeasureOp,
    pub epoch: u64,
    pub cdc_cursors: Option<Vec<u64>>,
    rels: Vec<MultiRelState>,
    groups: BTreeMap<String, (i64, f64)>,
    dirty_rel_row_ids: Vec<BTreeSet<String>>,
    dirty_group_keys: BTreeSet<String>,
    last_checkpointed_sha256: Option<String>,
    last_checkpointed_epoch: u64,
    delta_frames_since_base: u64,
}

impl DbspMultiWayJoinSession {
    pub fn new(
        specs: Vec<DbspMultiTableSpec>,
        group_table_idx: usize,
        measure_op: DbspJoinMeasureOp,
    ) -> Self {
        let k = specs.len();
        let g_idx = if k == 0 {
            0
        } else {
            group_table_idx.min(k - 1)
        };
        Self {
            specs,
            group_table_idx: g_idx,
            measure_op,
            epoch: 0,
            cdc_cursors: None,
            rels: (0..k).map(|_| MultiRelState::default()).collect(),
            groups: BTreeMap::new(),
            dirty_rel_row_ids: (0..k).map(|_| BTreeSet::new()).collect(),
            dirty_group_keys: BTreeSet::new(),
            last_checkpointed_sha256: None,
            last_checkpointed_epoch: 0,
            delta_frames_since_base: 0,
        }
    }

    pub fn active_row_counts(&self) -> Vec<usize> {
        self.rels.iter().map(|r| r.by_row_id.len()).collect()
    }

    fn combine_measures(&self, vals: &[f64]) -> f64 {
        match self.measure_op {
            DbspJoinMeasureOp::Product => vals.iter().copied().product(),
            DbspJoinMeasureOp::Sum => vals.iter().copied().sum(),
            DbspJoinMeasureOp::LeftOnly => vals.first().copied().unwrap_or(0.0),
            DbspJoinMeasureOp::RightOnly => vals.last().copied().unwrap_or(0.0),
        }
    }

    /// Apply explicit signed Z-set delta batches across all $k$ relations via telescoping differentiation.
    pub fn apply_deltas(
        &mut self,
        deltas_per_table: &[Vec<DbspMultiZTuple>],
        sync_mode: &str,
        cdc_events_drained: usize,
        verify_full_join: bool,
    ) -> DbspMultiJoinSyncReceipt {
        self.epoch += 1;
        let k = self.rels.len();
        let mut emitted = 0usize;
        let mut applied_counts = vec![0usize; k];

        if k >= 2 {
            for (j, d_batch) in deltas_per_table.iter().enumerate().take(k) {
                if !d_batch.is_empty() {
                    applied_counts[j] = d_batch.len();
                    for t in d_batch {
                        if t.weight == 0 {
                            continue;
                        }
                        self.probe_telescoping_tuple(j, t, &mut emitted);
                    }
                    let index_in = j > 0;
                    let index_out = j + 1 < k;
                    for t in d_batch {
                        self.rels[j].apply_tuple(t, index_in, index_out);
                        if let Some(ds) = self.dirty_rel_row_ids.get_mut(j) {
                            ds.insert(t.row_id.clone());
                        }
                    }
                }
            }
        }

        let groups_vec = self.snapshot_groups();
        let max_err = if verify_full_join {
            Some(self.compute_max_abs_error_vs_full_join(&groups_vec))
        } else {
            None
        };

        DbspMultiJoinSyncReceipt {
            epoch: self.epoch,
            num_tables: k,
            sync_mode: sync_mode.to_string(),
            per_table_deltas_applied: applied_counts,
            per_table_active_rows: self.active_row_counts(),
            cdc_events_drained,
            telescoping_join_terms_emitted: emitted,
            active_groups: groups_vec.len(),
            groups: groups_vec,
            max_abs_error_vs_full_join: max_err,
        }
    }

    fn probe_telescoping_tuple(
        &mut self,
        j: usize,
        center: &DbspMultiZTuple,
        emitted: &mut usize,
    ) {
        let k = self.rels.len();
        // Collect all prefix partial states `(group_opt, measures_prefix, weight_prefix)` over `0..j`
        let mut prefixes: Vec<(Option<String>, f64, i64)> = Vec::new();
        if j == 0 {
            let g_opt = if self.group_table_idx == 0 {
                Some(center.group_key.clone())
            } else {
                None
            };
            prefixes.push((g_opt, center.measure, center.weight));
        } else {
            let mut cur: Vec<(String, Option<String>, f64, i64)> = vec![(
                center.in_key.clone(),
                if self.group_table_idx == j {
                    Some(center.group_key.clone())
                } else {
                    None
                },
                center.measure,
                center.weight,
            )];
            for step in (0..j).rev() {
                let mut next_cur = Vec::new();
                for (need_out, g_acc, m_acc, w_acc) in cur {
                    if let Some(bucket) = self.rels[step].by_out_key.get(&need_out) {
                        for row in bucket.values() {
                            if row.weight == 0 {
                                continue;
                            }
                            let g_next = if self.group_table_idx == step {
                                Some(row.group_key.clone())
                            } else {
                                g_acc.clone()
                            };
                            let m_next = match self.measure_op {
                                DbspJoinMeasureOp::Product => m_acc * row.measure,
                                DbspJoinMeasureOp::Sum => m_acc + row.measure,
                                DbspJoinMeasureOp::LeftOnly => {
                                    if step == 0 {
                                        row.measure
                                    } else {
                                        m_acc
                                    }
                                }
                                DbspJoinMeasureOp::RightOnly => m_acc,
                            };
                            next_cur.push((
                                row.in_key.clone(),
                                g_next,
                                m_next,
                                w_acc * row.weight,
                            ));
                        }
                    }
                }
                cur = next_cur;
                if cur.is_empty() {
                    return;
                }
            }
            for (_, g_opt, m_val, w_val) in cur {
                prefixes.push((g_opt, m_val, w_val));
            }
        }

        // Expand suffix `j + 1 .. k` starting from `center.out_key`
        let mut suffixes: Vec<(Option<String>, f64, i64)> = Vec::new();
        if j + 1 == k {
            let init_m = match self.measure_op {
                DbspJoinMeasureOp::Product => 1.0,
                _ => 0.0,
            };
            suffixes.push((None, init_m, 1));
        } else {
            let init_m = match self.measure_op {
                DbspJoinMeasureOp::Product => 1.0,
                _ => 0.0,
            };
            let mut cur: Vec<(String, Option<String>, f64, i64)> =
                vec![(center.out_key.clone(), None, init_m, 1)];
            for step in (j + 1)..k {
                let mut next_cur = Vec::new();
                for (need_in, g_acc, m_acc, w_acc) in cur {
                    if let Some(bucket) = self.rels[step].by_in_key.get(&need_in) {
                        for row in bucket.values() {
                            if row.weight == 0 {
                                continue;
                            }
                            let g_next = if self.group_table_idx == step {
                                Some(row.group_key.clone())
                            } else {
                                g_acc.clone()
                            };
                            let m_next = match self.measure_op {
                                DbspJoinMeasureOp::Product => m_acc * row.measure,
                                DbspJoinMeasureOp::Sum => m_acc + row.measure,
                                DbspJoinMeasureOp::LeftOnly => m_acc,
                                DbspJoinMeasureOp::RightOnly => {
                                    if step + 1 == k {
                                        row.measure
                                    } else {
                                        m_acc
                                    }
                                }
                            };
                            next_cur.push((
                                row.out_key.clone(),
                                g_next,
                                m_next,
                                w_acc * row.weight,
                            ));
                        }
                    }
                }
                cur = next_cur;
                if cur.is_empty() {
                    return;
                }
            }
            for (_, g_opt, m_val, w_val) in cur {
                suffixes.push((g_opt, m_val, w_val));
            }
        }

        for (gp, mp, wp) in &prefixes {
            for (gs, ms, ws) in &suffixes {
                let g_key = gp
                    .as_ref()
                    .or(gs.as_ref())
                    .cloned()
                    .unwrap_or_default();
                let total_w = (*wp) * (*ws);
                if total_w == 0 {
                    continue;
                }
                let val = match self.measure_op {
                    DbspJoinMeasureOp::Product => (*mp) * (*ms),
                    DbspJoinMeasureOp::Sum => (*mp) + (*ms),
                    DbspJoinMeasureOp::LeftOnly => *mp,
                    DbspJoinMeasureOp::RightOnly => {
                        if j + 1 == k {
                            *mp
                        } else {
                            *ms
                        }
                    }
                };
                *emitted += 1;
                self.dirty_group_keys.insert(g_key.clone());
                let entry = self.groups.entry(g_key.clone()).or_insert((0, 0.0));
                entry.0 += total_w;
                entry.1 += (total_w as f64) * val;
                if entry.0 == 0 && entry.1.abs() < 1e-11 {
                    self.groups.remove(&g_key);
                }
            }
        }
    }

    /// Convert per-table `(old_tuple, new_tuple)` CDC transitions directly into signed Z-set deltas!
    pub fn apply_cdc_transitions(
        &mut self,
        transitions_per_table: &[Vec<(Option<DbspMultiZTuple>, Option<DbspMultiZTuple>)>],
        next_cursors: Vec<u64>,
        verify_full_join: bool,
    ) -> DbspMultiJoinSyncReceipt {
        let mut deltas = Vec::with_capacity(self.rels.len());
        let mut total_events = 0usize;
        for (j, trans) in transitions_per_table.iter().enumerate().take(self.rels.len()) {
            total_events += trans.len();
            // Coalesce multiple mutations to the same `row_id` within a single CDC batch
            let mut net_by_id: BTreeMap<String, Option<DbspMultiZTuple>> = BTreeMap::new();
            for (old_opt, new_opt) in trans {
                if let Some(n) = new_opt {
                    net_by_id.insert(n.row_id.clone(), Some(n.clone()));
                } else if let Some(o) = old_opt {
                    net_by_id.insert(o.row_id.clone(), None);
                }
            }
            let mut d_j = Vec::new();
            for (rid, final_new) in net_by_id {
                let prev_stored = self.rels[j].by_row_id.get(&rid);
                match (prev_stored, final_new) {
                    (None, Some(nt)) => {
                        d_j.push(DbspMultiZTuple { weight: 1, ..nt });
                    }
                    (Some(p), None) => {
                        d_j.push(DbspMultiZTuple {
                            row_id: rid,
                            in_key: p.in_key.clone(),
                            out_key: p.out_key.clone(),
                            group_key: p.group_key.clone(),
                            measure: p.measure,
                            weight: -p.weight,
                        });
                    }
                    (Some(p), Some(nt)) => {
                        let unchanged = p.in_key == nt.in_key
                            && p.out_key == nt.out_key
                            && p.group_key == nt.group_key
                            && (p.measure - nt.measure).abs() <= 1e-12
                            && p.weight == 1;
                        if !unchanged {
                            d_j.push(DbspMultiZTuple {
                                row_id: rid.clone(),
                                in_key: p.in_key.clone(),
                                out_key: p.out_key.clone(),
                                group_key: p.group_key.clone(),
                                measure: p.measure,
                                weight: -p.weight,
                            });
                            d_j.push(DbspMultiZTuple { weight: 1, ..nt });
                        }
                    }
                    (None, None) => {}
                }
            }
            deltas.push(d_j);
        }
        self.cdc_cursors = Some(next_cursors);
        self.apply_deltas(&deltas, "cdc_zero_scan", total_events, verify_full_join)
    }

    /// Snapshot diff fallback (used on Epoch 1 seed or inside isolated session sandboxes).
    pub fn sync_snapshots(
        &mut self,
        snapshots: &[Vec<DbspMultiZTuple>],
        sync_mode: &str,
        verify_full_join: bool,
    ) -> DbspMultiJoinSyncReceipt {
        let mut deltas = Vec::with_capacity(self.rels.len());
        for (j, snap) in snapshots.iter().enumerate().take(self.rels.len()) {
            let mut next_map: BTreeMap<String, DbspMultiZTuple> = BTreeMap::new();
            for t in snap {
                next_map.insert(t.row_id.clone(), t.clone());
            }
            let mut d_j = Vec::new();
            for (rid, prev) in &self.rels[j].by_row_id {
                if !next_map.contains_key(rid) {
                    d_j.push(DbspMultiZTuple {
                        row_id: rid.clone(),
                        in_key: prev.in_key.clone(),
                        out_key: prev.out_key.clone(),
                        group_key: prev.group_key.clone(),
                        measure: prev.measure,
                        weight: -prev.weight,
                    });
                }
            }
            for (rid, nt) in next_map {
                if let Some(prev) = self.rels[j].by_row_id.get(&rid) {
                    let unchanged = prev.in_key == nt.in_key
                        && prev.out_key == nt.out_key
                        && prev.group_key == nt.group_key
                        && (prev.measure - nt.measure).abs() <= 1e-12
                        && prev.weight == 1;
                    if !unchanged {
                        d_j.push(DbspMultiZTuple {
                            row_id: rid.clone(),
                            in_key: prev.in_key.clone(),
                            out_key: prev.out_key.clone(),
                            group_key: prev.group_key.clone(),
                            measure: prev.measure,
                            weight: -prev.weight,
                        });
                        d_j.push(DbspMultiZTuple { weight: 1, ..nt });
                    }
                } else {
                    d_j.push(DbspMultiZTuple { weight: 1, ..nt });
                }
            }
            deltas.push(d_j);
        }
        self.apply_deltas(&deltas, sync_mode, 0, verify_full_join)
    }

    pub fn snapshot_groups(&self) -> Vec<DbspGroupAggregate> {
        self.groups
            .iter()
            .filter(|&(_, &(mult, _))| mult != 0)
            .map(|(gk, &(mult, wsum))| DbspGroupAggregate {
                group_key: gk.clone(),
                tuple_multiplicity: mult,
                weighted_sum: wsum,
                mean: if mult != 0 {
                    wsum / (mult as f64)
                } else {
                    0.0
                },
            })
            .collect()
    }

    fn compute_max_abs_error_vs_full_join(&self, ivm_groups: &[DbspGroupAggregate]) -> f64 {
        let k = self.rels.len();
        if k < 2 {
            return 0.0;
        }
        let mut full_groups: BTreeMap<String, (i64, f64)> = BTreeMap::new();
        let mut cur: Vec<(String, String, Vec<f64>, i64)> = self.rels[0]
            .by_row_id
            .values()
            .filter(|r| r.weight != 0)
            .map(|r| {
                let g = if self.group_table_idx == 0 {
                    r.group_key.clone()
                } else {
                    String::new()
                };
                (r.out_key.clone(), g, vec![r.measure], r.weight)
            })
            .collect();

        for step in 1..k {
            let mut next_cur = Vec::new();
            for (out_k, g_acc, m_vec, w_acc) in cur {
                if let Some(bucket) = self.rels[step].by_in_key.get(&out_k) {
                    for row in bucket.values() {
                        if row.weight == 0 {
                            continue;
                        }
                        let g_next = if self.group_table_idx == step {
                            row.group_key.clone()
                        } else {
                            g_acc.clone()
                        };
                        let mut mv = m_vec.clone();
                        mv.push(row.measure);
                        next_cur.push((row.out_key.clone(), g_next, mv, w_acc * row.weight));
                    }
                }
            }
            cur = next_cur;
        }

        for (_, gk, mv, w) in cur {
            if w != 0 {
                let val = self.combine_measures(&mv);
                let e = full_groups.entry(gk).or_insert((0, 0.0));
                e.0 += w;
                e.1 += (w as f64) * val;
            }
        }

        let mut max_err = 0.0f64;
        let mut ivm_map: BTreeMap<&str, (i64, f64)> = BTreeMap::new();
        for g in ivm_groups {
            ivm_map.insert(g.group_key.as_str(), (g.tuple_multiplicity, g.weighted_sum));
        }
        for (gk, &(f_mult, f_sum)) in &full_groups {
            if f_mult == 0 {
                continue;
            }
            let (i_mult, i_sum) = ivm_map.remove(gk.as_str()).unwrap_or((0, 0.0));
            let err = (f_sum - i_sum).abs().max((f_mult - i_mult).abs() as f64);
            if err > max_err {
                max_err = err;
            }
        }
        for (_, (_, i_sum)) in ivm_map {
            if i_sum.abs() > max_err {
                max_err = i_sum.abs();
            }
        }
        max_err
    }

    /// Compute a canonical `SHA-256` hex digest over the live `DbspMultiWayJoinSession` state
    /// (`epoch`, `cdc_cursors`, `k` relation `by_row_id` maps, and grouped `ZSet` output).
    pub fn state_sha256_hex(&self) -> String {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(b"JMJD-STATE-V1:");
        h.update(self.epoch.to_le_bytes());
        h.update((self.group_table_idx as u64).to_le_bytes());
        for c in self.cdc_cursors.as_deref().unwrap_or(&[]) {
            h.update(c.to_le_bytes());
        }
        for (ri, rel) in self.rels.iter().enumerate() {
            h.update((ri as u64).to_le_bytes());
            h.update((rel.by_row_id.len() as u64).to_le_bytes());
            for (rid, row) in &rel.by_row_id {
                h.update((rid.len() as u32).to_le_bytes());
                h.update(rid.as_bytes());
                h.update(row.in_key.as_bytes());
                h.update([0x1F]);
                h.update(row.out_key.as_bytes());
                h.update([0x1F]);
                h.update(row.group_key.as_bytes());
                h.update(row.measure.to_bits().to_le_bytes());
                h.update(row.weight.to_le_bytes());
            }
        }
        for (gk, &(mult, wsum)) in &self.groups {
            if mult != 0 {
                h.update((gk.len() as u32).to_le_bytes());
                h.update(gk.as_bytes());
                h.update(mult.to_le_bytes());
                h.update(wsum.to_bits().to_le_bytes());
            }
        }
        let digest = h.finalize();
        let mut out = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }

    /// Serialize this `DbspMultiWayJoinSession` into a compact, versioned `JMJD\x01` + `SHA-256` + `CRC-32`
    /// binary checkpoint envelope (`0` duplicate secondary index maps stored on disk; `by_in_key` and
    /// `by_out_key` reconstruct deterministically in linear $O(\sum |R_i|)$ on restore!).
    pub fn to_jmjd_bytes(&self) -> Result<(Vec<u8>, DbspCheckpointReceipt), String> {
        let state_sha256_hex = self.state_sha256_hex();
        let rel_rows: Vec<Vec<JmjdStoredTuple>> = self
            .rels
            .iter()
            .map(|r| {
                r.by_row_id
                    .iter()
                    .map(|(rid, row)| JmjdStoredTuple {
                        row_id: rid.clone(),
                        in_key: row.in_key.clone(),
                        out_key: row.out_key.clone(),
                        group_key: row.group_key.clone(),
                        measure_bits: row.measure.to_bits(),
                        weight: row.weight,
                    })
                    .collect()
            })
            .collect();
        let group_entries: Vec<(String, i64, u64)> = self
            .groups
            .iter()
            .filter(|&(_, &(m, _))| m != 0)
            .map(|(k, &(m, s))| (k.clone(), m, s.to_bits()))
            .collect();
        let total_tuples: usize = rel_rows.iter().map(Vec::len).sum();
        let active_groups = group_entries.len();

        let payload = JmjdWirePayload {
            specs: self.specs.clone(),
            group_table_idx: self.group_table_idx,
            measure_op: self.measure_op,
            epoch: self.epoch,
            cdc_cursors: self.cdc_cursors.clone(),
            rel_rows,
            group_entries,
            state_sha256_hex: state_sha256_hex.clone(),
        };
        let body = serde_json::to_vec(&payload).map_err(|e| e.to_string())?;
        let mut buf = Vec::with_capacity(13 + body.len());
        buf.extend_from_slice(JMJD_MAGIC);
        buf.extend_from_slice(&(body.len() as u32).to_le_bytes());
        buf.extend_from_slice(&body);
        let crc = jmjd_crc32(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());

        let receipt = DbspCheckpointReceipt {
            magic: "JMJD\\x01".to_string(),
            epoch: self.epoch,
            num_tables: self.specs.len(),
            total_stored_tuples: total_tuples,
            active_groups,
            cdc_cursors: self.cdc_cursors.clone().unwrap_or_default(),
            checkpoint_bytes: buf.len(),
            state_sha256_hex,
            crc32_hex: format!("{crc:08x}"),
            rows_scanned_from_sql: 0,
        };
        Ok((buf, receipt))
    }

    /// Restore a `DbspMultiWayJoinSession` from a `JMJD\x01` binary envelope, verifying `CRC-32`
    /// and `SHA-256` state equivalence with **zero base-table SQL scans (`rows_scanned_from_sql = 0`)**.
    pub fn from_jmjd_bytes(bytes: &[u8]) -> Result<(Self, DbspCheckpointReceipt), String> {
        if bytes.len() < 13 || &bytes[0..5] != JMJD_MAGIC {
            return Err("invalid JMJD\\x01 checkpoint magic".to_string());
        }
        let body_len = u32::from_le_bytes([bytes[5], bytes[6], bytes[7], bytes[8]]) as usize;
        if bytes.len() != 13 + body_len {
            return Err("truncated or trailing JMJD\\x01 checkpoint bytes".to_string());
        }
        let expected_crc = u32::from_le_bytes([
            bytes[9 + body_len],
            bytes[10 + body_len],
            bytes[11 + body_len],
            bytes[12 + body_len],
        ]);
        let actual_crc = jmjd_crc32(&bytes[..9 + body_len]);
        if expected_crc != actual_crc {
            return Err(format!(
                "JMJD\\x01 CRC-32 mismatch: expected {expected_crc:08x}, got {actual_crc:08x}"
            ));
        }
        let payload: JmjdWirePayload =
            serde_json::from_slice(&bytes[9..9 + body_len]).map_err(|e| e.to_string())?;
        let k = payload.specs.len();
        if payload.rel_rows.len() != k {
            return Err("JMJD\\x01 relation count mismatch vs specs".to_string());
        }

        let mut rels: Vec<MultiRelState> = (0..k).map(|_| MultiRelState::default()).collect();
        let mut total_tuples = 0usize;
        for (ri, rows) in payload.rel_rows.into_iter().enumerate() {
            let index_in = ri > 0;
            let index_out = ri + 1 < k;
            total_tuples += rows.len();
            for t in rows {
                let stored = MultiStoredRow {
                    in_key: t.in_key,
                    out_key: t.out_key,
                    group_key: t.group_key,
                    measure: f64::from_bits(t.measure_bits),
                    weight: t.weight,
                };
                if index_in {
                    rels[ri]
                        .by_in_key
                        .entry(stored.in_key.clone())
                        .or_default()
                        .insert(t.row_id.clone(), stored.clone());
                }
                if index_out {
                    rels[ri]
                        .by_out_key
                        .entry(stored.out_key.clone())
                        .or_default()
                        .insert(t.row_id.clone(), stored.clone());
                }
                rels[ri].by_row_id.insert(t.row_id, stored);
            }
        }

        let mut groups = BTreeMap::new();
        for (gk, mult, wsum_bits) in payload.group_entries {
            if mult != 0 {
                groups.insert(gk, (mult, f64::from_bits(wsum_bits)));
            }
        }
        let active_groups = groups.len();

        let mut session = Self {
            specs: payload.specs,
            group_table_idx: if k == 0 {
                0
            } else {
                payload.group_table_idx.min(k - 1)
            },
            measure_op: payload.measure_op,
            epoch: payload.epoch,
            cdc_cursors: payload.cdc_cursors,
            rels,
            groups,
            dirty_rel_row_ids: (0..k).map(|_| BTreeSet::new()).collect(),
            dirty_group_keys: BTreeSet::new(),
            last_checkpointed_sha256: None,
            last_checkpointed_epoch: payload.epoch,
            delta_frames_since_base: 0,
        };
        let computed_sha = session.state_sha256_hex();
        if computed_sha != payload.state_sha256_hex {
            return Err(format!(
                "JMJD\\x01 SHA-256 state digest mismatch: expected {}, got {}",
                payload.state_sha256_hex, computed_sha
            ));
        }
        session.last_checkpointed_sha256 = Some(computed_sha.clone());

        let receipt = DbspCheckpointReceipt {
            magic: "JMJD\\x01".to_string(),
            epoch: session.epoch,
            num_tables: session.specs.len(),
            total_stored_tuples: total_tuples,
            active_groups,
            cdc_cursors: session.cdc_cursors.clone().unwrap_or_default(),
            checkpoint_bytes: bytes.len(),
            state_sha256_hex: computed_sha,
            crc32_hex: format!("{actual_crc:08x}"),
            rows_scanned_from_sql: 0,
        };
        Ok((session, receipt))
    }

    /// Atomically persist `JMJD\x01` snapshot to disk (`tmp -> sync_all -> rename`).
    pub fn save_jmjd_file(
        &self,
        path: &std::path::Path,
    ) -> Result<DbspCheckpointReceipt, String> {
        use std::io::Write as _;
        let (bytes, receipt) = self.to_jmjd_bytes()?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let tmp_path = path.with_extension("jmjd.tmp");
        {
            let mut f = std::fs::File::create(&tmp_path).map_err(|e| e.to_string())?;
            f.write_all(&bytes).map_err(|e| e.to_string())?;
            f.sync_all().map_err(|e| e.to_string())?;
        }
        std::fs::rename(&tmp_path, path).map_err(|e| e.to_string())?;
        Ok(receipt)
    }

    /// Cold-load and cryptographically verify a `JMJD\x01` snapshot from disk (`0` SQL scans).
    pub fn load_jmjd_file(
        path: &std::path::Path,
    ) -> Result<(Self, DbspCheckpointReceipt), String> {
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        Self::from_jmjd_bytes(&bytes)
    }

    /// Encode only the dirty base-relation rows (`Option<JmjdStoredTuple>`) and dirty output
    /// group aggregates (`Option<(i64, u64)>` with IEEE-754 `u64` float bits) since `prev_state_sha256_hex`
    /// into a self-framing `JMDL\x01` + `CRC-32` delta frame!
    pub fn to_jmdl_delta_bytes(
        &self,
        prev_state_sha256_hex: &str,
        prev_epoch: u64,
    ) -> Result<(Vec<u8>, String, String, usize, usize), String> {
        let cur_sha = self.state_sha256_hex();
        let mut dirty_rows_flushed = 0usize;
        let mut rel_deltas: Vec<Vec<(String, Option<JmjdStoredTuple>)>> =
            Vec::with_capacity(self.rels.len());
        for (ri, rel) in self.rels.iter().enumerate() {
            let mut changes = Vec::new();
            if let Some(dset) = self.dirty_rel_row_ids.get(ri) {
                dirty_rows_flushed += dset.len();
                for rid in dset {
                    let next_opt = rel.by_row_id.get(rid).map(|row| JmjdStoredTuple {
                        row_id: rid.clone(),
                        in_key: row.in_key.clone(),
                        out_key: row.out_key.clone(),
                        group_key: row.group_key.clone(),
                        measure_bits: row.measure.to_bits(),
                        weight: row.weight,
                    });
                    changes.push((rid.clone(), next_opt));
                }
            }
            rel_deltas.push(changes);
        }

        let dirty_groups_flushed = self.dirty_group_keys.len();
        let mut group_deltas: Vec<(String, Option<(i64, u64)>)> =
            Vec::with_capacity(dirty_groups_flushed);
        for gk in &self.dirty_group_keys {
            let g_opt = self
                .groups
                .get(gk)
                .filter(|&&(m, _)| m != 0)
                .map(|&(m, s)| (m, s.to_bits()));
            group_deltas.push((gk.clone(), g_opt));
        }

        let frame = JmdlWireFrame {
            prev_epoch,
            epoch: self.epoch,
            cdc_cursors: self.cdc_cursors.clone(),
            rel_deltas,
            group_deltas,
            prev_state_sha256_hex: prev_state_sha256_hex.to_string(),
            state_sha256_hex: cur_sha.clone(),
        };
        let body = serde_json::to_vec(&frame).map_err(|e| e.to_string())?;
        let body_len_u32 = u32::try_from(body.len())
            .map_err(|_| "JMDL\\x01 frame exceeds 4 GiB".to_string())?;
        let mut buf = Vec::with_capacity(13 + body.len());
        buf.extend_from_slice(JMDL_MAGIC);
        buf.extend_from_slice(&body_len_u32.to_le_bytes());
        buf.extend_from_slice(&body);
        let crc = jmjd_crc32(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());
        Ok((
            buf,
            cur_sha,
            format!("{crc:08x}"),
            dirty_rows_flushed,
            dirty_groups_flushed,
        ))
    }

    /// Replay a stream of one or more concatenated `JMDL\x01` delta frames onto `self`, verifying
    /// `CRC-32`, `prev_state_sha256 -> state_sha256` hash-chain continuity, and post-apply state!
    pub fn apply_jmdl_delta_stream(&mut self, stream: &[u8]) -> Result<(usize, String), String> {
        let mut pos = 0usize;
        let mut frames_applied = 0usize;
        let mut last_crc_hex = "00000000".to_string();
        let k = self.rels.len();

        while pos < stream.len() {
            if stream.len() - pos < 13 || &stream[pos..pos + 5] != JMDL_MAGIC {
                return Err(format!(
                    "invalid JMDL\\x01 frame magic at byte offset {pos}"
                ));
            }
            let body_len = u32::from_le_bytes([
                stream[pos + 5],
                stream[pos + 6],
                stream[pos + 7],
                stream[pos + 8],
            ]) as usize;
            let frame_end = pos
                .checked_add(13)
                .and_then(|v| v.checked_add(body_len))
                .ok_or_else(|| "JMDL\\x01 frame length overflow".to_string())?;
            if frame_end > stream.len() {
                return Err(format!(
                    "truncated JMDL\\x01 frame at offset {pos}: need {frame_end}, len {}",
                    stream.len()
                ));
            }
            let crc_off = pos + 9 + body_len;
            let expected_crc = u32::from_le_bytes([
                stream[crc_off],
                stream[crc_off + 1],
                stream[crc_off + 2],
                stream[crc_off + 3],
            ]);
            let actual_crc = jmjd_crc32(&stream[pos..crc_off]);
            if expected_crc != actual_crc {
                return Err(format!(
                    "JMDL\\x01 CRC-32 mismatch at frame {}: expected {expected_crc:08x}, got {actual_crc:08x}",
                    frames_applied
                ));
            }
            last_crc_hex = format!("{actual_crc:08x}");

            let frame: JmdlWireFrame =
                serde_json::from_slice(&stream[pos + 9..crc_off]).map_err(|e| e.to_string())?;
            let pre_sha = self.state_sha256_hex();
            if pre_sha != frame.prev_state_sha256_hex {
                return Err(format!(
                    "JMDL\\x01 hash-chain break at frame {} (epoch {} -> {}): expected prev_sha {}, got {}",
                    frames_applied,
                    frame.prev_epoch,
                    frame.epoch,
                    frame.prev_state_sha256_hex,
                    pre_sha
                ));
            }
            if frame.rel_deltas.len() != k {
                return Err("JMDL\\x01 relation count mismatch vs session specs".to_string());
            }

            for (ri, row_changes) in frame.rel_deltas.into_iter().enumerate() {
                let index_in = ri > 0;
                let index_out = ri + 1 < k;
                for (rid, next_opt) in row_changes {
                    if let Some(prev) = self.rels[ri].by_row_id.remove(&rid) {
                        if index_in
                            && let Some(b) = self.rels[ri].by_in_key.get_mut(&prev.in_key)
                        {
                            b.remove(&rid);
                            if b.is_empty() {
                                self.rels[ri].by_in_key.remove(&prev.in_key);
                            }
                        }
                        if index_out
                            && let Some(b) = self.rels[ri].by_out_key.get_mut(&prev.out_key)
                        {
                            b.remove(&rid);
                            if b.is_empty() {
                                self.rels[ri].by_out_key.remove(&prev.out_key);
                            }
                        }
                    }
                    if let Some(nt) = next_opt {
                        let stored = MultiStoredRow {
                            in_key: nt.in_key,
                            out_key: nt.out_key,
                            group_key: nt.group_key,
                            measure: f64::from_bits(nt.measure_bits),
                            weight: nt.weight,
                        };
                        if index_in {
                            self.rels[ri]
                                .by_in_key
                                .entry(stored.in_key.clone())
                                .or_default()
                                .insert(rid.clone(), stored.clone());
                        }
                        if index_out {
                            self.rels[ri]
                                .by_out_key
                                .entry(stored.out_key.clone())
                                .or_default()
                                .insert(rid.clone(), stored.clone());
                        }
                        self.rels[ri].by_row_id.insert(rid, stored);
                    }
                }
            }

            for (gk, g_opt) in frame.group_deltas {
                match g_opt {
                    Some((mult, wsum_bits)) if mult != 0 => {
                        self.groups.insert(gk, (mult, f64::from_bits(wsum_bits)));
                    }
                    _ => {
                        self.groups.remove(&gk);
                    }
                }
            }

            self.epoch = frame.epoch;
            self.cdc_cursors = frame.cdc_cursors;

            let post_sha = self.state_sha256_hex();
            if post_sha != frame.state_sha256_hex {
                return Err(format!(
                    "JMDL\\x01 post-replay SHA-256 mismatch at epoch {}: expected {}, got {}",
                    self.epoch, frame.state_sha256_hex, post_sha
                ));
            }
            self.last_checkpointed_sha256 = Some(post_sha);
            self.last_checkpointed_epoch = self.epoch;
            frames_applied += 1;
            pos = frame_end;
        }

        for ds in &mut self.dirty_rel_row_ids {
            ds.clear();
        }
        self.dirty_group_keys.clear();
        self.delta_frames_since_base = frames_applied as u64;
        Ok((frames_applied, last_crc_hex))
    }

    /// Persist an incremental `JMDL\x01` delta frame (or write/compact a base `JMJD\x01` snapshot
    /// when no base exists yet, `force_compact` is set, or `delta_frames_since_base >= max_delta_frames`).
    pub fn save_or_append_delta_checkpoint(
        &mut self,
        base_jmjd_path: &std::path::Path,
        delta_jmdl_path: &std::path::Path,
        max_delta_frames_before_compact: usize,
        force_compact: bool,
    ) -> Result<DbspDeltaCheckpointReceipt, String> {
        use std::io::Write as _;
        let max_frames = max_delta_frames_before_compact.max(1) as u64;
        let base_exists = base_jmjd_path.exists();
        let need_full_base = force_compact
            || !base_exists
            || self.last_checkpointed_sha256.is_none()
            || self.delta_frames_since_base >= max_frames;

        if need_full_base {
            let mode = if force_compact || (base_exists && self.delta_frames_since_base >= max_frames)
            {
                "auto_compacted_jmjd"
            } else {
                "full_base_jmjd"
            };
            let prev_sha = self.last_checkpointed_sha256.clone();
            let dirty_rows: usize = self.dirty_rel_row_ids.iter().map(BTreeSet::len).sum();
            let dirty_groups = self.dirty_group_keys.len();
            let base_rec = self.save_jmjd_file(base_jmjd_path)?;
            if let Some(parent) = delta_jmdl_path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            {
                let f = std::fs::File::create(delta_jmdl_path).map_err(|e| e.to_string())?;
                f.sync_all().map_err(|e| e.to_string())?;
            }
            for ds in &mut self.dirty_rel_row_ids {
                ds.clear();
            }
            self.dirty_group_keys.clear();
            self.last_checkpointed_sha256 = Some(base_rec.state_sha256_hex.clone());
            self.last_checkpointed_epoch = self.epoch;
            self.delta_frames_since_base = 0;

            return Ok(DbspDeltaCheckpointReceipt {
                magic: "JMJD\\x01".to_string(),
                mode: mode.to_string(),
                epoch: self.epoch,
                num_tables: self.specs.len(),
                total_stored_tuples: base_rec.total_stored_tuples,
                active_groups: base_rec.active_groups,
                dirty_rows_flushed: dirty_rows,
                dirty_groups_flushed: dirty_groups,
                frame_bytes: base_rec.checkpoint_bytes,
                base_jmjd_bytes: base_rec.checkpoint_bytes,
                delta_log_total_bytes: 0,
                delta_frames_in_log: 0,
                write_amplification_reduction_x: 1.0,
                cdc_cursors: base_rec.cdc_cursors,
                prev_state_sha256_hex: prev_sha,
                state_sha256_hex: base_rec.state_sha256_hex,
                crc32_hex: base_rec.crc32_hex,
                rows_scanned_from_sql: 0,
            });
        }

        let prev_sha = self
            .last_checkpointed_sha256
            .clone()
            .unwrap_or_default();
        let prev_ep = self.last_checkpointed_epoch;
        let (frame_buf, cur_sha, crc_hex, dirty_rows, dirty_groups) =
            self.to_jmdl_delta_bytes(&prev_sha, prev_ep)?;
        if let Some(parent) = delta_jmdl_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        {
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(delta_jmdl_path)
                .map_err(|e| e.to_string())?;
            f.write_all(&frame_buf).map_err(|e| e.to_string())?;
            f.sync_all().map_err(|e| e.to_string())?;
        }

        for ds in &mut self.dirty_rel_row_ids {
            ds.clear();
        }
        self.dirty_group_keys.clear();
        self.last_checkpointed_sha256 = Some(cur_sha.clone());
        self.last_checkpointed_epoch = self.epoch;
        self.delta_frames_since_base += 1;

        let base_bytes = std::fs::metadata(base_jmjd_path)
            .map(|m| m.len() as usize)
            .unwrap_or(0);
        let delta_total = std::fs::metadata(delta_jmdl_path)
            .map(|m| m.len() as usize)
            .unwrap_or(frame_buf.len());
        let total_tuples: usize = self.rels.iter().map(|r| r.by_row_id.len()).sum();
        let active_groups = self.groups.values().filter(|&&(m, _)| m != 0).count();
        let reduction_x = if frame_buf.is_empty() {
            1.0
        } else {
            (base_bytes.max(frame_buf.len()) as f64) / (frame_buf.len() as f64)
        };

        Ok(DbspDeltaCheckpointReceipt {
            magic: "JMDL\\x01".to_string(),
            mode: "append_delta_jmdl".to_string(),
            epoch: self.epoch,
            num_tables: self.specs.len(),
            total_stored_tuples: total_tuples,
            active_groups,
            dirty_rows_flushed: dirty_rows,
            dirty_groups_flushed: dirty_groups,
            frame_bytes: frame_buf.len(),
            base_jmjd_bytes: base_bytes,
            delta_log_total_bytes: delta_total,
            delta_frames_in_log: self.delta_frames_since_base,
            write_amplification_reduction_x: reduction_x,
            cdc_cursors: self.cdc_cursors.clone().unwrap_or_default(),
            prev_state_sha256_hex: Some(prev_sha),
            state_sha256_hex: cur_sha,
            crc32_hex: crc_hex,
            rows_scanned_from_sql: 0,
        })
    }

    /// Cold-load `base_jmjd_path` (`JMJD\x01`) and replay all appended `JMDL\x01` frames from
    /// `delta_jmdl_path` with zero base-table SQL scans (`rows_scanned_from_sql = 0`)!
    pub fn load_jmjd_with_delta_log(
        base_jmjd_path: &std::path::Path,
        delta_jmdl_path: &std::path::Path,
    ) -> Result<(Self, DbspDeltaCheckpointReceipt), String> {
        let (mut session, base_rec) = Self::load_jmjd_file(base_jmjd_path)?;
        let base_sha = base_rec.state_sha256_hex.clone();
        let mut delta_total_bytes = 0usize;
        let mut frames_replayed = 0usize;
        let mut final_crc = base_rec.crc32_hex.clone();
        if delta_jmdl_path.exists() {
            let stream = std::fs::read(delta_jmdl_path).map_err(|e| e.to_string())?;
            delta_total_bytes = stream.len();
            if !stream.is_empty() {
                let (applied, last_crc) = session.apply_jmdl_delta_stream(&stream)?;
                frames_replayed = applied;
                final_crc = last_crc;
            }
        }
        let total_tuples: usize = session.rels.iter().map(|r| r.by_row_id.len()).sum();
        let active_groups = session.groups.values().filter(|&&(m, _)| m != 0).count();
        let final_sha = session
            .last_checkpointed_sha256
            .clone()
            .unwrap_or_else(|| session.state_sha256_hex());
        let avg_frame_bytes = if frames_replayed > 0 {
            delta_total_bytes / frames_replayed
        } else {
            base_rec.checkpoint_bytes
        };
        let reduction_x = if frames_replayed > 0 && avg_frame_bytes > 0 {
            (base_rec.checkpoint_bytes as f64) / (avg_frame_bytes as f64)
        } else {
            1.0
        };

        let receipt = DbspDeltaCheckpointReceipt {
            magic: if frames_replayed > 0 {
                "JMJD\\x01+JMDL\\x01".to_string()
            } else {
                "JMJD\\x01".to_string()
            },
            mode: "cold_replay_jmjd_plus_jmdl".to_string(),
            epoch: session.epoch,
            num_tables: session.specs.len(),
            total_stored_tuples: total_tuples,
            active_groups,
            dirty_rows_flushed: 0,
            dirty_groups_flushed: 0,
            frame_bytes: delta_total_bytes,
            base_jmjd_bytes: base_rec.checkpoint_bytes,
            delta_log_total_bytes: delta_total_bytes,
            delta_frames_in_log: frames_replayed as u64,
            write_amplification_reduction_x: reduction_x,
            cdc_cursors: session.cdc_cursors.clone().unwrap_or_default(),
            prev_state_sha256_hex: Some(base_sha),
            state_sha256_hex: final_sha,
            crc32_hex: final_crc,
            rows_scanned_from_sql: 0,
        };
        Ok((session, receipt))
    }

    /// Read-only inspection summary for SQL TVF `DBSP_DELTA_CHECKPOINT_INFO('session')`.
    pub fn delta_checkpoint_status(
        &self,
        base_jmjd_path: &std::path::Path,
        delta_jmdl_path: &std::path::Path,
    ) -> DbspDeltaCheckpointStatus {
        let pending_dirty_rows: usize = self.dirty_rel_row_ids.iter().map(BTreeSet::len).sum();
        let pending_dirty_groups = self.dirty_group_keys.len();
        let base_jmjd_bytes = std::fs::metadata(base_jmjd_path)
            .map(|m| m.len() as usize)
            .unwrap_or(0);
        let delta_log_total_bytes = std::fs::metadata(delta_jmdl_path)
            .map(|m| m.len() as usize)
            .unwrap_or(0);
        DbspDeltaCheckpointStatus {
            current_epoch: self.epoch,
            last_checkpointed_epoch: self.last_checkpointed_epoch,
            delta_frames_since_base: self.delta_frames_since_base,
            pending_dirty_rows,
            pending_dirty_groups,
            base_jmjd_exists: base_jmjd_path.exists(),
            base_jmjd_bytes,
            delta_jmdl_exists: delta_jmdl_path.exists(),
            delta_log_total_bytes,
            last_checkpointed_sha256: self.last_checkpointed_sha256.clone(),
            live_state_sha256: self.state_sha256_hex(),
        }
    }
}

const JMJD_MAGIC: &[u8; 5] = b"JMJD\x01";
const JMDL_MAGIC: &[u8; 5] = b"JMDL\x01";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct JmjdStoredTuple {
    row_id: String,
    in_key: String,
    out_key: String,
    group_key: String,
    measure_bits: u64,
    weight: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct JmjdWirePayload {
    specs: Vec<DbspMultiTableSpec>,
    group_table_idx: usize,
    measure_op: DbspJoinMeasureOp,
    epoch: u64,
    cdc_cursors: Option<Vec<u64>>,
    rel_rows: Vec<Vec<JmjdStoredTuple>>,
    group_entries: Vec<(String, i64, u64)>,
    state_sha256_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct JmdlWireFrame {
    prev_epoch: u64,
    epoch: u64,
    cdc_cursors: Option<Vec<u64>>,
    rel_deltas: Vec<Vec<(String, Option<JmjdStoredTuple>)>>,
    group_deltas: Vec<(String, Option<(i64, u64)>)>,
    prev_state_sha256_hex: String,
    state_sha256_hex: String,
}

/// Receipt emitted by `JMJD\x01` durable `DBSP` checkpointing and zero-scan cold restore.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DbspCheckpointReceipt {
    pub magic: String,
    pub epoch: u64,
    pub num_tables: usize,
    pub total_stored_tuples: usize,
    pub active_groups: usize,
    pub cdc_cursors: Vec<u64>,
    pub checkpoint_bytes: usize,
    pub state_sha256_hex: String,
    pub crc32_hex: String,
    pub rows_scanned_from_sql: usize,
}

/// Receipt emitted by incremental `JMDL\x01` append-only delta-log checkpointing and cold replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DbspDeltaCheckpointReceipt {
    pub magic: String,
    pub mode: String,
    pub epoch: u64,
    pub num_tables: usize,
    pub total_stored_tuples: usize,
    pub active_groups: usize,
    pub dirty_rows_flushed: usize,
    pub dirty_groups_flushed: usize,
    pub frame_bytes: usize,
    pub base_jmjd_bytes: usize,
    pub delta_log_total_bytes: usize,
    pub delta_frames_in_log: u64,
    pub write_amplification_reduction_x: f64,
    pub cdc_cursors: Vec<u64>,
    pub prev_state_sha256_hex: Option<String>,
    pub state_sha256_hex: String,
    pub crc32_hex: String,
    pub rows_scanned_from_sql: usize,
}

/// Read-only status returned by `DBSP_DELTA_CHECKPOINT_INFO('session')`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DbspDeltaCheckpointStatus {
    pub current_epoch: u64,
    pub last_checkpointed_epoch: u64,
    pub delta_frames_since_base: u64,
    pub pending_dirty_rows: usize,
    pub pending_dirty_groups: usize,
    pub base_jmjd_exists: bool,
    pub base_jmjd_bytes: usize,
    pub delta_jmdl_exists: bool,
    pub delta_log_total_bytes: usize,
    pub last_checkpointed_sha256: Option<String>,
    pub live_state_sha256: String,
}

fn jmjd_crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dbsp_bilinear_join_insert_update_retract_exactness() {
        let mut sess = DbspJoinIvmSession::new(DbspJoinMeasureOp::Product, true);
        let init_orders = vec![
            DbspZTuple {
                row_id: "o1".into(),
                join_key: "c1".into(),
                group_key: "ignored".into(),
                measure: 100.0,
                weight: 1,
            },
            DbspZTuple {
                row_id: "o2".into(),
                join_key: "c2".into(),
                group_key: "ignored".into(),
                measure: 250.0,
                weight: 1,
            },
        ];
        let init_custs = vec![
            DbspZTuple {
                row_id: "u1".into(),
                join_key: "c1".into(),
                group_key: "BUILDING".into(),
                measure: 1.0,
                weight: 1,
            },
            DbspZTuple {
                row_id: "u2".into(),
                join_key: "c2".into(),
                group_key: "AUTOMOBILE".into(),
                measure: 1.0,
                weight: 1,
            },
        ];
        let r1 = sess.apply_deltas(&init_orders, &init_custs, true);
        assert_eq!(r1.active_groups, 2);
        assert!(r1.max_abs_error_vs_full_join.unwrap() < 1e-9);

        // Simultaneous retraction of `o1` (-100), replacement `o1` (+180), new order `o3` on new customer `c3`!
        let d_left = vec![
            DbspZTuple {
                row_id: "o1".into(),
                join_key: "c1".into(),
                group_key: "ignored".into(),
                measure: 100.0,
                weight: -1,
            },
            DbspZTuple {
                row_id: "o1b".into(),
                join_key: "c1".into(),
                group_key: "ignored".into(),
                measure: 180.0,
                weight: 1,
            },
            DbspZTuple {
                row_id: "o3".into(),
                join_key: "c3".into(),
                group_key: "ignored".into(),
                measure: 90.0,
                weight: 1,
            },
        ];
        let d_right = vec![DbspZTuple {
            row_id: "u3".into(),
            join_key: "c3".into(),
            group_key: "BUILDING".into(),
            measure: 1.0,
            weight: 1,
        }];
        let r2 = sess.apply_deltas(&d_left, &d_right, true);
        assert!(r2.max_abs_error_vs_full_join.unwrap() < 1e-9);
        let bldg = r2
            .groups
            .iter()
            .find(|g| g.group_key == "BUILDING")
            .unwrap();
        assert_eq!(bldg.tuple_multiplicity, 2);
        assert!((bldg.weighted_sum - 270.0).abs() < 1e-9);

        // Verify `sync_snapshots` automatic INSERT + in-place UPDATE (same `row_id`) + DELETE!
        let next_orders = vec![
            DbspZTuple {
                row_id: "o1b".into(),
                join_key: "c1".into(),
                group_key: "ignored".into(),
                measure: 225.0, // in-place UPDATE from 180.0 -> 225.0!
                weight: 1,
            },
            // o2 deleted!
            DbspZTuple {
                row_id: "o3".into(),
                join_key: "c2".into(), // join_key reassigned from c3 -> c2!
                group_key: "ignored".into(),
                measure: 90.0,
                weight: 1,
            },
            DbspZTuple {
                row_id: "o4".into(), // new INSERT!
                join_key: "c3".into(),
                group_key: "ignored".into(),
                measure: 50.0,
                weight: 1,
            },
        ];
        let next_custs = vec![
            init_custs[0].clone(),
            init_custs[1].clone(),
            DbspZTuple {
                row_id: "u3".into(),
                join_key: "c3".into(),
                group_key: "BUILDING".into(),
                measure: 1.0,
                weight: 1,
            },
        ];
        let sync_rec = sess.sync_snapshots(&next_orders, &next_custs, true);
        assert_eq!(sync_rec.left_inserted, 1);
        assert_eq!(sync_rec.left_updated, 2);
        assert_eq!(sync_rec.left_deleted, 1);
        assert_eq!(sync_rec.right_unchanged, 3);
        assert!(
            sync_rec
                .delta_receipt
                .max_abs_error_vs_full_join
                .unwrap_or(1.0)
                < 1e-9
        );
    }

    #[test]
    fn test_dbsp_multi_way_3table_telescoping_exactness() {
        let specs = vec![
            DbspMultiTableSpec {
                table: "customers".into(),
                id_col: "cid".into(),
                in_join_col: String::new(),
                out_join_col: "cid".into(),
                group_col: "segment".into(),
                measure_col: "tier_mult".into(),
            },
            DbspMultiTableSpec {
                table: "orders".into(),
                id_col: "oid".into(),
                in_join_col: "cid".into(),
                out_join_col: "oid".into(),
                group_col: String::new(),
                measure_col: "disc_mult".into(),
            },
            DbspMultiTableSpec {
                table: "lineitems".into(),
                id_col: "lid".into(),
                in_join_col: "oid".into(),
                out_join_col: String::new(),
                group_col: String::new(),
                measure_col: "price".into(),
            },
        ];
        let mut sess = DbspMultiWayJoinSession::new(specs, 0, DbspJoinMeasureOp::Product);
        let c0 = vec![
            DbspMultiZTuple {
                row_id: "c1".into(),
                in_key: String::new(),
                out_key: "c1".into(),
                group_key: "ENTERPRISE".into(),
                measure: 1.1,
                weight: 1,
            },
            DbspMultiZTuple {
                row_id: "c2".into(),
                in_key: String::new(),
                out_key: "c2".into(),
                group_key: "SMB".into(),
                measure: 1.0,
                weight: 1,
            },
        ];
        let o0 = vec![
            DbspMultiZTuple {
                row_id: "o1".into(),
                in_key: "c1".into(),
                out_key: "o1".into(),
                group_key: String::new(),
                measure: 0.9,
                weight: 1,
            },
            DbspMultiZTuple {
                row_id: "o2".into(),
                in_key: "c2".into(),
                out_key: "o2".into(),
                group_key: String::new(),
                measure: 0.95,
                weight: 1,
            },
        ];
        let l0 = vec![
            DbspMultiZTuple {
                row_id: "l1".into(),
                in_key: "o1".into(),
                out_key: String::new(),
                group_key: String::new(),
                measure: 200.0,
                weight: 1,
            },
            DbspMultiZTuple {
                row_id: "l2".into(),
                in_key: "o2".into(),
                out_key: String::new(),
                group_key: String::new(),
                measure: 100.0,
                weight: 1,
            },
        ];
        let r1 = sess.sync_snapshots(&[c0, o0, l0], "snapshot_seed", true);
        assert!(r1.max_abs_error_vs_full_join.unwrap_or(1.0) < 1e-9);

        // Simultaneously mutate ALL 3 tables in one CDC tick:
        // - c1 tier_mult updated 1.1 -> 1.25
        // - o1 reassigned from c1 -> c2 AND o3 inserted for c1
        // - l1 updated 200 -> 300, l2 deleted, l3 inserted on o3
        let r2 = sess.apply_cdc_transitions(
            &[
                vec![(
                    None,
                    Some(DbspMultiZTuple {
                        row_id: "c1".into(),
                        in_key: String::new(),
                        out_key: "c1".into(),
                        group_key: "ENTERPRISE".into(),
                        measure: 1.25,
                        weight: 1,
                    }),
                )],
                vec![
                    (
                        None,
                        Some(DbspMultiZTuple {
                            row_id: "o1".into(),
                            in_key: "c2".into(),
                            out_key: "o1".into(),
                            group_key: String::new(),
                            measure: 0.9,
                            weight: 1,
                        }),
                    ),
                    (
                        None,
                        Some(DbspMultiZTuple {
                            row_id: "o3".into(),
                            in_key: "c1".into(),
                            out_key: "o3".into(),
                            group_key: String::new(),
                            measure: 0.8,
                            weight: 1,
                        }),
                    ),
                ],
                vec![
                    (
                        None,
                        Some(DbspMultiZTuple {
                            row_id: "l1".into(),
                            in_key: "o1".into(),
                            out_key: String::new(),
                            group_key: String::new(),
                            measure: 300.0,
                            weight: 1,
                        }),
                    ),
                    (
                        Some(DbspMultiZTuple {
                            row_id: "l2".into(),
                            in_key: "o2".into(),
                            out_key: String::new(),
                            group_key: String::new(),
                            measure: 100.0,
                            weight: 1,
                        }),
                        None,
                    ),
                    (
                        None,
                        Some(DbspMultiZTuple {
                            row_id: "l3".into(),
                            in_key: "o3".into(),
                            out_key: String::new(),
                            group_key: String::new(),
                            measure: 500.0,
                            weight: 1,
                        }),
                    ),
                ],
            ],
            vec![1, 2, 3],
            true,
        );
        assert_eq!(r2.sync_mode, "cdc_zero_scan");
        assert!(r2.max_abs_error_vs_full_join.unwrap_or(1.0) < 1e-9);

        // Verify JMJD\x01 durable checkpoint + cold-restart zero-scan restore + Epoch-3 CDC continuation
        let pre_sha = sess.state_sha256_hex();
        let pre_groups = sess.snapshot_groups();
        let tmp_dir = std::env::temp_dir().join(format!(
            "jouledb_jmjd_test_{}_{}",
            std::process::id(),
            sess.epoch
        ));
        let ckpt_path = tmp_dir.join("orders_3way.jmjd");
        let save_rec = sess.save_jmjd_file(&ckpt_path).expect("save_jmjd_file");
        assert_eq!(save_rec.rows_scanned_from_sql, 0);
        assert_eq!(save_rec.epoch, 2);
        assert_eq!(save_rec.num_tables, 3);
        assert_eq!(save_rec.cdc_cursors, vec![1, 2, 3]);
        assert_eq!(save_rec.state_sha256_hex, pre_sha);

        // Corrupting a payload byte must fail CRC-32 verification cleanly
        let mut raw_bytes = std::fs::read(&ckpt_path).expect("read jmjd");
        let mid = raw_bytes.len() / 2;
        raw_bytes[mid] ^= 0x5A;
        assert!(DbspMultiWayJoinSession::from_jmjd_bytes(&raw_bytes).is_err());

        // Cold restore from disk (`0` SQL scans) and apply Epoch-3 CDC delta
        let (mut restored, load_rec) =
            DbspMultiWayJoinSession::load_jmjd_file(&ckpt_path).expect("load_jmjd_file");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        assert_eq!(load_rec, save_rec);
        assert_eq!(restored.snapshot_groups(), pre_groups);

        let r3_orig = sess.apply_cdc_transitions(
            &[
                Vec::new(),
                Vec::new(),
                vec![(
                    None,
                    Some(DbspMultiZTuple {
                        row_id: "l4".into(),
                        in_key: "o3".into(),
                        out_key: String::new(),
                        group_key: String::new(),
                        measure: 250.0,
                        weight: 1,
                    }),
                )],
            ],
            vec![1, 2, 4],
            true,
        );
        let r3_restored = restored.apply_cdc_transitions(
            &[
                Vec::new(),
                Vec::new(),
                vec![(
                    None,
                    Some(DbspMultiZTuple {
                        row_id: "l4".into(),
                        in_key: "o3".into(),
                        out_key: String::new(),
                        group_key: String::new(),
                        measure: 250.0,
                        weight: 1,
                    }),
                )],
            ],
            vec![1, 2, 4],
            true,
        );
        assert_eq!(r3_restored.groups, r3_orig.groups);
        assert!(r3_restored.max_abs_error_vs_full_join.unwrap_or(1.0) < 1e-9);
    }

    #[test]
    fn test_dbsp_jmdl_delta_log_hash_chain_replay_and_auto_compaction() {
        let specs = vec![
            DbspMultiTableSpec {
                table: "customers".into(),
                id_col: "cid".into(),
                in_join_col: String::new(),
                out_join_col: "cid".into(),
                group_col: "segment".into(),
                measure_col: "tier_mult".into(),
            },
            DbspMultiTableSpec {
                table: "orders".into(),
                id_col: "oid".into(),
                in_join_col: "cid".into(),
                out_join_col: "oid".into(),
                group_col: String::new(),
                measure_col: "disc_mult".into(),
            },
            DbspMultiTableSpec {
                table: "lineitems".into(),
                id_col: "lid".into(),
                in_join_col: "oid".into(),
                out_join_col: String::new(),
                group_col: String::new(),
                measure_col: "price".into(),
            },
        ];
        let mut sess = DbspMultiWayJoinSession::new(specs, 0, DbspJoinMeasureOp::Product);
        let mut c0 = Vec::new();
        let mut o0 = Vec::new();
        let mut l0 = Vec::new();
        for i in 0..200 {
            let cid = format!("c{i}");
            let seg = if i % 2 == 0 { "ENTERPRISE" } else { "SMB" };
            c0.push(DbspMultiZTuple {
                row_id: cid.clone(),
                in_key: String::new(),
                out_key: cid.clone(),
                group_key: seg.into(),
                measure: 1.0 + (i % 5) as f64 * 0.05,
                weight: 1,
            });
            let oid = format!("o{i}");
            o0.push(DbspMultiZTuple {
                row_id: oid.clone(),
                in_key: cid,
                out_key: oid.clone(),
                group_key: String::new(),
                measure: 0.95,
                weight: 1,
            });
            for k in 0..4 {
                l0.push(DbspMultiZTuple {
                    row_id: format!("l_{i}_{k}"),
                    in_key: oid.clone(),
                    out_key: String::new(),
                    group_key: String::new(),
                    measure: 100.0 + (k as f64) * 25.0,
                    weight: 1,
                });
            }
        }
        sess.sync_snapshots(&[c0, o0, l0], "seed", true);

        let tmp_dir = std::env::temp_dir().join(format!(
            "jouledb_jmdl_test_{}_{}",
            std::process::id(),
            sess.epoch
        ));
        let base_path = tmp_dir.join("3way.jmjd");
        let delta_path = tmp_dir.join("3way.jmdl");

        // 1. Initial checkpoint writes full base JMJD\x01
        let c1 = sess
            .save_or_append_delta_checkpoint(&base_path, &delta_path, 3, false)
            .expect("initial base checkpoint");
        assert_eq!(c1.mode, "full_base_jmjd");
        assert_eq!(c1.delta_frames_in_log, 0);
        assert!(c1.base_jmjd_bytes > 50_000);

        // 2. Three tiny CDC ticks append JMDL\x01 frames much smaller than full base!
        for tick in 1..=3u64 {
            sess.apply_cdc_transitions(
                &[
                    Vec::new(),
                    Vec::new(),
                    vec![
                        (
                            None,
                            Some(DbspMultiZTuple {
                                row_id: format!("l_new_{tick}"),
                                in_key: "o0".into(),
                                out_key: String::new(),
                                group_key: String::new(),
                                measure: 250.0 + (tick as f64),
                                weight: 1,
                            }),
                        ),
                        (
                            Some(DbspMultiZTuple {
                                row_id: format!("l_{}_0", tick),
                                in_key: format!("o{tick}"),
                                out_key: String::new(),
                                group_key: String::new(),
                                measure: 100.0,
                                weight: 1,
                            }),
                            None,
                        ),
                    ],
                ],
                vec![0, 0, tick],
                true,
            );
            let rec = sess
                .save_or_append_delta_checkpoint(&base_path, &delta_path, 3, false)
                .expect("append delta checkpoint");
            assert_eq!(rec.mode, "append_delta_jmdl");
            assert_eq!(rec.delta_frames_in_log, tick);
            assert!(
                rec.write_amplification_reduction_x > 25.0,
                "expected >25x write amplification reduction, got {}x",
                rec.write_amplification_reduction_x
            );
        }

        // 3. Cold replay from JMJD\x01 + 3 JMDL\x01 frames matches SHA-256 & groups bit-for-bit!
        let (replayed, rep_rec) =
            DbspMultiWayJoinSession::load_jmjd_with_delta_log(&base_path, &delta_path)
                .expect("cold replay");
        assert_eq!(rep_rec.delta_frames_in_log, 3);
        assert_eq!(rep_rec.rows_scanned_from_sql, 0);
        assert_eq!(replayed.state_sha256_hex(), sess.state_sha256_hex());
        assert_eq!(replayed.snapshot_groups(), sess.snapshot_groups());

        // 4. Tampering a byte in `.jmdl` fails CRC-32 / SHA-256 verification cleanly
        let mut raw_jmdl = std::fs::read(&delta_path).expect("read jmdl");
        let last = raw_jmdl.len() - 6;
        raw_jmdl[last] ^= 0x3C;
        let bad_jmdl = tmp_dir.join("corrupt.jmdl");
        std::fs::write(&bad_jmdl, &raw_jmdl).expect("write corrupt");
        assert!(
            DbspMultiWayJoinSession::load_jmjd_with_delta_log(&base_path, &bad_jmdl).is_err()
        );

        // 5. Next tick exceeds `max_delta_frames_before_compact = 3`, triggering auto-compaction!
        sess.apply_cdc_transitions(
            &[
                Vec::new(),
                Vec::new(),
                vec![(
                    None,
                    Some(DbspMultiZTuple {
                        row_id: "l_new_4".into(),
                        in_key: "o1".into(),
                        out_key: String::new(),
                        group_key: String::new(),
                        measure: 400.0,
                        weight: 1,
                    }),
                )],
            ],
            vec![0, 0, 4],
            true,
        );
        let c_compact = sess
            .save_or_append_delta_checkpoint(&base_path, &delta_path, 3, false)
            .expect("auto compact");
        assert_eq!(c_compact.mode, "auto_compacted_jmjd");
        assert_eq!(c_compact.delta_frames_in_log, 0);
        assert_eq!(c_compact.delta_log_total_bytes, 0);

        let (replayed2, _) =
            DbspMultiWayJoinSession::load_jmjd_with_delta_log(&base_path, &delta_path)
                .expect("post-compact cold replay");
        assert_eq!(replayed2.state_sha256_hex(), sess.state_sha256_hex());
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
