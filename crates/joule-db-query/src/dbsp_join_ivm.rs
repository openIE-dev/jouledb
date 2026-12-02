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
use std::collections::BTreeMap;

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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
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

/// Receipt produced when synchronizing live base-table snapshots (`INSERT`/`UPDATE`/`DELETE`)
/// automatically into signed Z-set deltas without manual delta construction.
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
        }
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
            delta_receipt,
        }
    }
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
}
