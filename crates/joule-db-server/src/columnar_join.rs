//! Vectorized Out-of-Core Multi-Table Columnar Hash Join & Subquery Engine.
//!
//! Executes star/snowflake multi-table equi-joins, derived subqueries (`FROM (SELECT ...)`),
//! CTEs (`WITH ...`), `LEFT OUTER JOIN` grouped aggregations, correlated `EXISTS` /
//! `NOT EXISTS` semi/anti-joins (including self-inequality `inner.c <> outer.c`),
//! uncorrelated `IN` / `NOT IN` sets, and correlated scalar `MIN`/`MAX`/`SUM`/`AVG`
//! subqueries directly over `.jcol` disk segments (`DiskColumnTable`) and in-memory
//! `TableColumns` snapshots — without materializing `Vec<serde_json::Value>` table scans.

#![deny(clippy::unwrap_used)]

use crate::amorphic_adapter::AmorphicTableStorage;
use crate::columnar_exec::{Col, Ints, TableColumns};
use crate::disk_col_segments::{DiskColKind, DiskColumnTable};
use crate::query::QueryResponse;
use joule_db_query::ast::{
    Expression, JoinType, Operator, OrderBy, Query as AstQuery, UnaryOperator, Value as AstValue,
};
use joule_db_query::like::LikePattern;
use joule_db_query::sql::{FromSource, SqlColumn, SqlFrom, SqlJoin, SqlQuery};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;
use std::time::Instant;

/// Fast non-cryptographic FxHasher for integer join keys & group keys.
#[derive(Default)]
struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ (b as u64)).wrapping_mul(0x517cc1b727220a95);
        }
    }
    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.0 = (self.0 ^ (i as u64)).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0 ^ i).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0 ^ (i as u64)).wrapping_mul(0x517cc1b727220a95);
    }
}

type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;
type FxSet<K> = HashSet<K, BuildHasherDefault<FxHasher>>;

const NULL_TEXT_CODE: u32 = u32::MAX;

pub struct PreFilteredRel {
    total_rows: usize,
    col_order: Vec<String>,
    int_cols: HashSet<String>,
    segs: Vec<TableColumns>,
}

#[derive(Clone)]
pub enum ColRel {
    Disk(Arc<DiskColumnTable>),
    Mem(Arc<TableColumns>),
    PreFilteredSegs(Arc<PreFilteredRel>),
}

enum SegData<'a> {
    Owned(TableColumns),
    Borrowed(&'a TableColumns),
}

impl<'a> SegData<'a> {
    #[inline]
    fn tc(&self) -> &TableColumns {
        match self {
            SegData::Owned(t) => t,
            SegData::Borrowed(t) => t,
        }
    }
}

impl ColRel {
    fn total_rows(&self) -> usize {
        match self {
            ColRel::Disk(dt) => dt.total_rows,
            ColRel::Mem(tc) => tc.len,
            ColRel::PreFilteredSegs(pf) => pf.total_rows,
        }
    }

    fn num_segments(&self) -> usize {
        match self {
            ColRel::Disk(dt) => dt.segments.len(),
            ColRel::Mem(tc) => usize::from(tc.len > 0),
            ColRel::PreFilteredSegs(pf) => pf.segs.len(),
        }
    }

    fn col_order(&self) -> &[String] {
        match self {
            ColRel::Disk(dt) => &dt.col_order,
            ColRel::Mem(tc) => &tc.col_order,
            ColRel::PreFilteredSegs(pf) => &pf.col_order,
        }
    }

    fn resolve_col_name(&self, name: &str) -> Option<String> {
        self.col_order()
            .iter()
            .find(|c| c.eq_ignore_ascii_case(name))
            .cloned()
    }

    fn col_is_int(&self, col_name: &str) -> bool {
        match self {
            ColRel::Disk(dt) => dt.col_index.get(col_name).is_some_and(|&ci| {
                matches!(
                    dt.inferred_col_kind(ci),
                    DiskColKind::I8 | DiskColKind::I16 | DiskColKind::I32 | DiskColKind::I64
                )
            }),
            ColRel::Mem(tc) => matches!(tc.cols.get(col_name), Some(Col::Int(..))),
            ColRel::PreFilteredSegs(pf) => pf.int_cols.contains(col_name),
        }
    }

    /// Prove that `col_name` is a non-null, globally unique integer key across the entire relation.
    /// Uses `O(num_segments)` zero-I/O ZoneMap interval verification first (covering dense PKs like
    /// `c_custkey`, `s_suppkey`, `p_partkey`, `n_nationkey`), falling back to a parallel key scan
    /// when `total_rows <= 2_000_000`.
    fn col_is_unique_nonnull_int(&self, col_name: &str) -> bool {
        let Some(rc) = self.resolve_col_name(col_name) else {
            return false;
        };
        if !self.col_is_int(&rc) {
            return false;
        }
        let total = self.total_rows();
        if total == 0 {
            return true;
        }
        if let ColRel::Disk(dt) = self
            && let Some(&ci) = dt.col_index.get(&rc)
        {
            if let Some(cached) = dt.cached_col_unique_int(ci) {
                return cached;
            }
            let mut ranges: Vec<(i64, i64)> = Vec::with_capacity(dt.segments.len());
            let mut zm_dense_ok = true;
            let mut global_lo = i64::MAX;
            let mut global_hi = i64::MIN;
            let mut zm_bounds_ok = true;
            for seg in &dt.segments {
                if seg.len == 0 {
                    continue;
                }
                let cm = &seg.cols[ci];
                if cm.null_count != 0 {
                    dt.set_cached_col_unique_int(ci, false);
                    return false;
                }
                if let (Some(lo), Some(hi)) = (cm.min_int(seg.len), cm.max_int(seg.len)) {
                    let seg_span = (hi as i128) - (lo as i128) + 1;
                    // Pigeonhole Principle: `seg.len` integers in `[lo..=hi]` cannot be unique if `seg_span < seg.len`!
                    if seg_span < (seg.len as i128) {
                        dt.set_cached_col_unique_int(ci, false);
                        return false;
                    }
                    global_lo = global_lo.min(lo);
                    global_hi = global_hi.max(hi);
                    if seg_span == (seg.len as i128) {
                        ranges.push((lo, hi));
                    } else {
                        zm_dense_ok = false;
                    }
                } else {
                    zm_dense_ok = false;
                    zm_bounds_ok = false;
                    break;
                }
            }
            if zm_bounds_ok
                && global_lo <= global_hi
                && ((global_hi as i128) - (global_lo as i128) + 1) < (total as i128)
            {
                dt.set_cached_col_unique_int(ci, false);
                return false;
            }
            if zm_dense_ok {
                ranges.sort_unstable_by_key(|r| r.0);
                if ranges.windows(2).all(|w| w[0].1 < w[1].0) {
                    dt.set_cached_col_unique_int(ci, true);
                    return true;
                }
            }
            if total > 2_000_000 {
                return false;
            }
            if zm_bounds_ok
                && global_lo <= global_hi
                && (0..=64_000_000).contains(&((global_hi as i128) - (global_lo as i128)))
            {
                let span = ((global_hi as i128) - (global_lo as i128)) as usize;
                let nwords = (span + 64) / 64;
                let atomic_words: Vec<std::sync::atomic::AtomicU64> = (0..nwords)
                    .map(|_| std::sync::atomic::AtomicU64::new(0))
                    .collect();
                let dup_or_err = std::sync::atomic::AtomicBool::new(false);
                let col_refs = [rc.as_str()];
                (0..dt.segments.len()).into_par_iter().for_each(|si| {
                    if dup_or_err.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    let Some(seg) = self.load_segment(si, &col_refs) else {
                        dup_or_err.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    };
                    let Some(Col::Int(ints, nulls)) = seg.tc().cols.get(&rc) else {
                        dup_or_err.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    };
                    if !nulls.is_empty() && nulls.iter().any(|&b| b) {
                        dup_or_err.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    }
                    for i in 0..ints.len() {
                        let bit = (ints.at(i) - global_lo) as usize;
                        let mask = 1u64 << (bit & 63);
                        let prev = atomic_words[bit >> 6]
                            .fetch_or(mask, std::sync::atomic::Ordering::Relaxed);
                        if (prev & mask) != 0 {
                            dup_or_err.store(true, std::sync::atomic::Ordering::Relaxed);
                            return;
                        }
                    }
                });
                let is_uniq = !dup_or_err.load(std::sync::atomic::Ordering::Relaxed);
                dt.set_cached_col_unique_int(ci, is_uniq);
                return is_uniq;
            }
        }
        if total > 2_000_000 {
            return false;
        }
        let col_refs = [rc.as_str()];
        let n_segs = self.num_segments();
        let Some(parts): Option<Vec<Vec<i64>>> = (0..n_segs)
            .into_par_iter()
            .map(|si| {
                let seg = self.load_segment(si, &col_refs)?;
                let Col::Int(ref ints, ref nulls) = *seg.tc().cols.get(&rc)? else {
                    return None;
                };
                if (0..ints.len()).any(|i| nl(nulls, i)) {
                    return None;
                }
                Some((0..ints.len()).map(|i| ints.at(i)).collect())
            })
            .collect()
        else {
            return false;
        };
        let mut all = Vec::with_capacity(total);
        for p in parts {
            all.extend(p);
        }
        IntKeySet::from_vec(all).estimated_len() == total
    }

    fn col_has_no_nulls(&self, col_name: &str) -> bool {
        let Some(rc) = self.resolve_col_name(col_name) else {
            return false;
        };
        match self {
            ColRel::Disk(dt) => dt.col_has_no_nulls(&rc),
            ColRel::Mem(tc) => match tc.cols.get(&rc) {
                Some(Col::Int(_, nulls)) | Some(Col::Float(_, nulls)) => {
                    nulls.is_empty() || nulls.iter().all(|&b| !b)
                }
                Some(Col::Text(codes, _)) => codes.iter().all(|&c| c != NULL_TEXT_CODE),
                _ => false,
            },
            ColRel::PreFilteredSegs(pf) => pf.segs.iter().all(|tc| match tc.cols.get(&rc) {
                Some(Col::Int(_, nulls)) | Some(Col::Float(_, nulls)) => {
                    nulls.is_empty() || nulls.iter().all(|&b| !b)
                }
                Some(Col::Text(codes, _)) => codes.iter().all(|&c| c != NULL_TEXT_CODE),
                _ => false,
            }),
        }
    }

    fn col_nonnull_int_bounds(&self, col_name: &str) -> Option<(i64, i64)> {
        let rc = self.resolve_col_name(col_name)?;
        match self {
            ColRel::Disk(dt) => dt.global_nonnull_int_bounds(&rc),
            ColRel::Mem(tc) => {
                let Col::Int(ints, nulls) = tc.cols.get(&rc)? else {
                    return None;
                };
                if tc.len == 0 || (!nulls.is_empty() && nulls.iter().any(|&b| b)) {
                    return None;
                }
                let mut lo = i64::MAX;
                let mut hi = i64::MIN;
                for i in 0..ints.len() {
                    let v = ints.at(i);
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
                Some((lo, hi))
            }
            ColRel::PreFilteredSegs(_) => None,
        }
    }

    fn col_int_bounds_any(&self, col_name: &str) -> Option<(i64, i64)> {
        let rc = self.resolve_col_name(col_name)?;
        match self {
            ColRel::Disk(dt) => dt.global_int_bounds_any(&rc),
            ColRel::Mem(tc) => {
                if tc.len == 0 || tc.len > 2_000_000 {
                    return None;
                }
                let Col::Int(ints, nulls) = tc.cols.get(&rc)? else {
                    return None;
                };
                let mut lo = i64::MAX;
                let mut hi = i64::MIN;
                let mut any = false;
                for i in 0..ints.len() {
                    if !nl(nulls, i) {
                        let v = ints.at(i);
                        lo = lo.min(v);
                        hi = hi.max(v);
                        any = true;
                    }
                }
                any.then_some((lo, hi))
            }
            ColRel::PreFilteredSegs(pf) => {
                if pf.total_rows == 0 || pf.total_rows > 2_000_000 {
                    return None;
                }
                let mut lo = i64::MAX;
                let mut hi = i64::MIN;
                let mut any = false;
                for tc in &pf.segs {
                    let Col::Int(ints, nulls) = tc.cols.get(&rc)? else {
                        return None;
                    };
                    for i in 0..ints.len() {
                        if !nl(nulls, i) {
                            let v = ints.at(i);
                            lo = lo.min(v);
                            hi = hi.max(v);
                            any = true;
                        }
                    }
                }
                any.then_some((lo, hi))
            }
        }
    }

    /// Return `Some(per_seg_bounds)` when `col_name` is a non-null integer column on a `.jcol`
    /// `DiskColumnTable` whose segment ZoneMap intervals `[lo, hi]` are mutually disjoint or
    /// overlap only at segment boundaries (`Q18`: `lineitem.l_orderkey` across 230 segments where
    /// `seg[s].hi == seg[s+1].lo` when a multi-line order straddles a `262,144`-row boundary!).
    /// Each entry is `(lo, hi, inner_lo, inner_hi)` where any key `k` in `[inner_lo, inner_hi]` is
    /// guaranteed NOT to appear in any other segment (`zero` cross-segment state!).
    fn col_disjoint_segment_bounds(
        &self,
        col_name: &str,
    ) -> Option<Vec<Option<(i64, i64, i64, i64)>>> {
        let rc = self.resolve_col_name(col_name)?;
        let ColRel::Disk(dt) = self else {
            return None;
        };
        if dt.segments.len() > 4096 {
            return None;
        }
        let &ci = dt.col_index.get(&rc)?;
        if !matches!(
            dt.inferred_col_kind(ci),
            DiskColKind::I8 | DiskColKind::I16 | DiskColKind::I32 | DiskColKind::I64
        ) {
            return None;
        }
        let mut raw: Vec<Option<(i64, i64)>> = Vec::with_capacity(dt.segments.len());
        for seg in &dt.segments {
            if seg.len == 0 {
                raw.push(None);
                continue;
            }
            let cm = &seg.cols[ci];
            if cm.null_count != 0 {
                return None;
            }
            let (Some(lo), Some(hi)) = (cm.min_int(seg.len), cm.max_int(seg.len)) else {
                return None;
            };
            if lo > hi {
                return None;
            }
            raw.push(Some((lo, hi)));
        }
        let mut out: Vec<Option<(i64, i64, i64, i64)>> = Vec::with_capacity(raw.len());
        let mut total_span: u128 = 0;
        let mut interior_span: u128 = 0;
        for (i, cur) in raw.iter().enumerate() {
            let Some((lo_i, hi_i)) = *cur else {
                out.push(None);
                continue;
            };
            let mut inner_lo = lo_i;
            let mut inner_hi = hi_i;
            for (j, other) in raw.iter().enumerate() {
                if i == j {
                    continue;
                }
                let Some((lo_j, hi_j)) = *other else {
                    continue;
                };
                if lo_j > hi_i || hi_j < lo_i {
                    continue;
                }
                if lo_j <= lo_i && hi_j >= hi_i {
                    inner_lo = 1;
                    inner_hi = 0;
                    break;
                } else if lo_j <= lo_i && hi_j < hi_i {
                    inner_lo = inner_lo.max(hi_j.saturating_add(1));
                } else if lo_j > lo_i && hi_j >= hi_i {
                    inner_hi = inner_hi.min(lo_j.saturating_sub(1));
                } else {
                    return None;
                }
            }
            total_span += ((hi_i as i128) - (lo_i as i128) + 1) as u128;
            if inner_lo <= inner_hi {
                interior_span += ((inner_hi as i128) - (inner_lo as i128) + 1) as u128;
            }
            out.push(Some((lo_i, hi_i, inner_lo, inner_hi)));
        }
        if total_span == 0 || interior_span.saturating_mul(4) < total_span.saturating_mul(3) {
            return None;
        }
        Some(out)
    }

    fn load_segment<'a>(&'a self, seg_idx: usize, cols: &[&str]) -> Option<SegData<'a>> {
        match self {
            ColRel::Disk(dt) => dt
                .load_segment_columns_no_zones(seg_idx, cols)
                .ok()
                .map(SegData::Owned),
            ColRel::Mem(tc) => {
                if seg_idx == 0 {
                    // Verify none of the requested columns are Col::Other
                    for &cn in cols {
                        if matches!(tc.cols.get(cn), Some(Col::Other)) {
                            return None;
                        }
                    }
                    Some(SegData::Borrowed(tc))
                } else {
                    None
                }
            }
            ColRel::PreFilteredSegs(pf) => pf.segs.get(seg_idx).map(SegData::Borrowed),
        }
    }

    /// ZoneMap-pruned + two-stage late-materializing segment loader:
    /// - Returns `Some(None)` when ZoneMaps or segment-local `filters` eliminate all rows
    ///   (skipping payload column `pread`s and string dictionary allocations completely!).
    /// - Returns `Some(Some((seg, sel)))` with non-empty `sel` and sparsely decoded dictionaries.
    /// - Returns `None` only on schema/expression errors so the caller can fall back cleanly.
    fn load_filtered_segment<'a>(
        &'a self,
        seg_idx: usize,
        payload_cols: &[&str],
        filters: &[LocalFilter],
    ) -> Option<Option<(SegData<'a>, Vec<u32>)>> {
        if let ColRel::PreFilteredSegs(pf) = self {
            let tc = pf.segs.get(seg_idx)?;
            if tc.len == 0 {
                return Some(None);
            }
            if filters.is_empty() {
                return Some(Some((SegData::Borrowed(tc), (0..tc.len as u32).collect())));
            }
            let sel = filter_segment_rows(tc, filters)?;
            return if sel.is_empty() {
                Some(None)
            } else {
                Some(Some((SegData::Borrowed(tc), sel)))
            };
        }
        if filters.is_empty() {
            let seg = self.load_segment(seg_idx, payload_cols)?;
            let n = seg.tc().len;
            if n == 0 {
                return Some(None);
            }
            return Some(Some((seg, (0..n as u32).collect())));
        }
        match self {
            ColRel::Disk(dt) => {
                let seg_meta = dt.segments.get(seg_idx)?;
                if seg_meta.len == 0 {
                    return Some(None);
                }
                // 1. Zero-I/O ZoneMap prune against positive `KeyIn` bitsets/sets!
                for lf in filters {
                    if let LocalFilter::KeyIn {
                        col,
                        set,
                        negated: false,
                    } = lf
                    {
                        let ci_opt = dt.col_index.get(col).copied().or_else(|| {
                            dt.col_order
                                .iter()
                                .position(|x| x.eq_ignore_ascii_case(col))
                        });
                        if let Some(ci) = ci_opt {
                            let cm = &seg_meta.cols[ci];
                            if cm.null_count >= seg_meta.len {
                                return Some(None);
                            }
                            if let (Some(lo), Some(hi)) =
                                (cm.min_int(seg_meta.len), cm.max_int(seg_meta.len))
                                && !set.overlaps_range(lo, hi)
                            {
                                return Some(None);
                            }
                        }
                    }
                }
                // 2. Stage 1a: if `filters` mixes pure-integer semi-joins (`KeyIn` / `NeqExists`) with
                // string/float `Expr`/`CorrScalar` predicates (`Q21`, `Q09`, `Q05`, `Q07`, `Q08`, `Q03`, `Q12`),
                // evaluate the integer semi-joins FIRST so eliminated segments/rows never `pread` or decode
                // full `.jcol` `Text` dictionaries!
                let has_int_lf = filters.iter().any(|f| {
                    matches!(f, LocalFilter::KeyIn { .. } | LocalFilter::NeqExists { .. })
                });
                let has_rest_lf = filters.iter().any(|f| {
                    !matches!(f, LocalFilter::KeyIn { .. } | LocalFilter::NeqExists { .. })
                });
                let key_in_selectivity_key = |lf: &LocalFilter| -> (usize, u64, usize) {
                    match lf {
                        LocalFilter::KeyIn {
                            col,
                            set,
                            negated: false,
                        } => {
                            let est = set.estimated_len();
                            let domain = dt
                                .global_nonnull_int_bounds(col)
                                .map(|(lo, hi)| (hi as i128 - lo as i128 + 1).max(1) as u128)
                                .unwrap_or(dt.total_rows.max(1) as u128);
                            let ppm =
                                ((est as u128).saturating_mul(1_000_000) / domain.max(1)) as u64;
                            (0usize, ppm, est)
                        }
                        LocalFilter::KeyIn { negated: true, .. } => {
                            (1usize, u64::MAX / 2, usize::MAX / 2)
                        }
                        _ => (2usize, u64::MAX, usize::MAX),
                    }
                };
                let (mut tc, sel) = if has_int_lf && has_rest_lf {
                    let mut int_lfs: Vec<LocalFilter> = Vec::new();
                    let mut raw_txt_lfs: Vec<(String, Expression)> = Vec::new();
                    let mut rest_lfs: Vec<LocalFilter> = Vec::new();
                    for lf in filters {
                        if matches!(
                            lf,
                            LocalFilter::KeyIn { .. } | LocalFilter::NeqExists { .. }
                        ) {
                            int_lfs.push(lf.clone());
                        } else if let LocalFilter::Expr(e) = lf
                            && let Some(tcol) = extract_raw_text_filter_col(self, dt, e)
                        {
                            raw_txt_lfs.push((tcol, e.clone()));
                        } else {
                            rest_lfs.push(lf.clone());
                        }
                    }
                    int_lfs.sort_by_key(&key_in_selectivity_key);
                    let mut first_cols = HashSet::new();
                    int_lfs[0].collect_cols(self, &mut first_cols);
                    let first_vec: Vec<String> = first_cols.into_iter().collect();
                    let first_refs: Vec<&str> = first_vec.iter().map(String::as_str).collect();
                    let mut tc = dt.load_segment_columns_no_zones(seg_idx, &first_refs).ok()?;
                    let mut sel_1a = filter_segment_rows(&tc, &int_lfs[..1])?;
                    if sel_1a.is_empty() {
                        return Some(None);
                    }
                    if int_lfs.len() > 1 {
                        let mut rem_int_cols = HashSet::new();
                        for lf in &int_lfs[1..] {
                            lf.collect_cols(self, &mut rem_int_cols);
                        }
                        rem_int_cols.retain(|c| !tc.cols.contains_key(c));
                        if !rem_int_cols.is_empty() {
                            let rem_vec: Vec<String> = rem_int_cols.into_iter().collect();
                            let rem_refs: Vec<&str> = rem_vec.iter().map(String::as_str).collect();
                            dt.load_columns_into_selected_no_zones(
                                seg_idx,
                                &rem_refs,
                                Some(&sel_1a),
                                &mut tc,
                            )
                            .ok()?;
                        }
                        sel_1a = filter_segment_rows_subset(&tc, &int_lfs[1..], Some(&sel_1a))?;
                        if sel_1a.is_empty() {
                            return Some(None);
                        }
                    }
                    // Zero-`Arc<str>` raw `.jcol` dictionary-code filter pushdown (`o_orderdate`, `l_shipdate`, `p_type`, `c_mktsegment`)!
                    if !raw_txt_lfs.is_empty() {
                        match apply_raw_text_dict_filters(dt, seg_idx, &raw_txt_lfs, Some(sel_1a)) {
                            Ok((Some(next_sel), fallback_lfs)) => {
                                if next_sel.is_empty() {
                                    return Some(None);
                                }
                                sel_1a = next_sel;
                                for flf in fallback_lfs {
                                    rest_lfs.push(flf);
                                }
                            }
                            Ok((None, _)) => return Some(None),
                            Err(_) => {
                                return None;
                            }
                        }
                    }
                    if !rest_lfs.is_empty() {
                        match apply_raw_text_iso_col_cmp_filters(
                            self,
                            dt,
                            seg_idx,
                            &rest_lfs,
                            Some(sel_1a),
                        ) {
                            Ok((Some(next_sel), rem_lfs)) => {
                                if next_sel.is_empty() {
                                    return Some(None);
                                }
                                sel_1a = next_sel;
                                rest_lfs = rem_lfs;
                            }
                            Ok((None, _)) => return Some(None),
                            Err(()) => return None,
                        }
                    }
                    let mut rest_cols = HashSet::new();
                    for lf in &rest_lfs {
                        lf.collect_cols(self, &mut rest_cols);
                    }
                    rest_cols.retain(|c| !tc.cols.contains_key(c));
                    if !rest_cols.is_empty() {
                        let rest_vec: Vec<String> = rest_cols.into_iter().collect();
                        let rest_refs: Vec<&str> = rest_vec.iter().map(String::as_str).collect();
                        dt.load_columns_into_selected_no_zones(
                            seg_idx,
                            &rest_refs,
                            Some(&sel_1a),
                            &mut tc,
                        )
                        .ok()?;
                    }
                    let sel_1b = if rest_lfs.is_empty() {
                        sel_1a
                    } else {
                        let s = filter_segment_rows_subset(&tc, &rest_lfs, Some(&sel_1a))?;
                        if s.is_empty() {
                            return Some(None);
                        }
                        s
                    };
                    (tc, sel_1b)
                } else if has_int_lf && filters.len() >= 2 {
                    let mut int_lfs: Vec<LocalFilter> = filters.to_vec();
                    int_lfs.sort_by_key(&key_in_selectivity_key);
                    let mut first_cols = HashSet::new();
                    int_lfs[0].collect_cols(self, &mut first_cols);
                    let first_vec: Vec<String> = first_cols.into_iter().collect();
                    let first_refs: Vec<&str> = first_vec.iter().map(String::as_str).collect();
                    let mut tc = dt.load_segment_columns_no_zones(seg_idx, &first_refs).ok()?;
                    let mut sel = filter_segment_rows(&tc, &int_lfs[..1])?;
                    if sel.is_empty() {
                        return Some(None);
                    }
                    let mut rem_cols = HashSet::new();
                    for lf in &int_lfs[1..] {
                        lf.collect_cols(self, &mut rem_cols);
                    }
                    rem_cols.retain(|c| !tc.cols.contains_key(c));
                    if !rem_cols.is_empty() {
                        let rem_vec: Vec<String> = rem_cols.into_iter().collect();
                        let rem_refs: Vec<&str> = rem_vec.iter().map(String::as_str).collect();
                        dt.load_columns_into_selected_no_zones(
                            seg_idx,
                            &rem_refs,
                            Some(&sel),
                            &mut tc,
                        )
                        .ok()?;
                    }
                    sel = filter_segment_rows_subset(&tc, &int_lfs[1..], Some(&sel))?;
                    if sel.is_empty() {
                        return Some(None);
                    }
                    (tc, sel)
                } else {
                    // Separate zero-`Arc<str>` raw dictionary text predicates (`l_shipmode IN (...)`, `l_receiptdate >= ...`,
                    // `o_orderdate < ...`, `p_type LIKE ...`) from numeric single-column & multi-column predicates!
                    let mut raw_txt_lfs: Vec<(String, Expression)> = Vec::new();
                    let mut single_lfs: Vec<LocalFilter> = Vec::new();
                    let mut multi_lfs: Vec<LocalFilter> = Vec::new();
                    let mut single_cols = HashSet::new();
                    for lf in filters {
                        if let LocalFilter::Expr(e) = lf
                            && let Some(tcol) = extract_raw_text_filter_col(self, dt, e)
                        {
                            raw_txt_lfs.push((tcol, e.clone()));
                            continue;
                        }
                        let mut cset = HashSet::new();
                        lf.collect_cols(self, &mut cset);
                        if cset.len() == 1 {
                            single_cols.extend(cset);
                            single_lfs.push(lf.clone());
                        } else {
                            multi_lfs.push(lf.clone());
                        }
                    }

                    let mut cur_sel: Option<Vec<u32>> = None;
                    if !raw_txt_lfs.is_empty() {
                        match apply_raw_text_dict_filters(dt, seg_idx, &raw_txt_lfs, None) {
                            Ok((Some(s), fallback_lfs)) => {
                                if s.is_empty() {
                                    return Some(None);
                                }
                                cur_sel = Some(s);
                                for flf in fallback_lfs {
                                    flf.collect_cols(self, &mut single_cols);
                                    single_lfs.push(flf);
                                }
                            }
                            Ok((None, _)) => return Some(None),
                            Err(_) => return None,
                        }
                    }

                    let mut tc = TableColumns::empty_with_len(seg_meta.len as usize, Vec::new());

                    if !single_lfs.is_empty() {
                        let s_vec: Vec<String> = single_cols.iter().cloned().collect();
                        let s_refs: Vec<&str> = s_vec.iter().map(String::as_str).collect();
                        dt.load_columns_into_selected_no_zones(
                            seg_idx,
                            &s_refs,
                            cur_sel.as_deref(),
                            &mut tc,
                        )
                        .ok()?;
                        let sel_s =
                            filter_segment_rows_subset(&tc, &single_lfs, cur_sel.as_deref())?;
                        if sel_s.is_empty() {
                            return Some(None);
                        }
                        cur_sel = Some(sel_s);
                    }

                    if !multi_lfs.is_empty() {
                        match apply_raw_text_iso_col_cmp_filters(
                            self,
                            dt,
                            seg_idx,
                            &multi_lfs,
                            cur_sel,
                        ) {
                            Ok((Some(next_sel), rem_multi)) => {
                                if next_sel.is_empty() {
                                    return Some(None);
                                }
                                cur_sel = Some(next_sel);
                                multi_lfs = rem_multi;
                            }
                            Ok((None, _)) => return Some(None),
                            Err(()) => return None,
                        }
                    }

                    if !multi_lfs.is_empty() {
                        let mut multi_cols = HashSet::new();
                        for lf in &multi_lfs {
                            lf.collect_cols(self, &mut multi_cols);
                        }
                        multi_cols.retain(|c| !tc.cols.contains_key(c));
                        if !multi_cols.is_empty() {
                            let m_vec: Vec<String> = multi_cols.into_iter().collect();
                            let m_refs: Vec<&str> = m_vec.iter().map(String::as_str).collect();
                            dt.load_columns_into_selected_no_zones(
                                seg_idx,
                                &m_refs,
                                cur_sel.as_deref(),
                                &mut tc,
                            )
                            .ok()?;
                        }
                        let sel_m =
                            filter_segment_rows_subset(&tc, &multi_lfs, cur_sel.as_deref())?;
                        if sel_m.is_empty() {
                            return Some(None);
                        }
                        cur_sel = Some(sel_m);
                    }

                    let final_sel = cur_sel.unwrap_or_else(|| (0..seg_meta.len).collect());
                    if final_sel.is_empty() {
                        return Some(None);
                    }
                    (tc, final_sel)
                };
                // 3. Stage 2: sparsely load remaining payload columns only for surviving `sel` rows!
                let missing_payload: Vec<&str> = payload_cols
                    .iter()
                    .copied()
                    .filter(|&c| !tc.cols.contains_key(c))
                    .collect();
                if !missing_payload.is_empty() {
                    dt.load_columns_into_selected_no_zones(
                        seg_idx,
                        &missing_payload,
                        Some(&sel),
                        &mut tc,
                    )
                    .ok()?;
                }
                Some(Some((SegData::Owned(tc), sel)))
            }
            ColRel::Mem(_) => {
                let mut fcols = HashSet::new();
                for lf in filters {
                    lf.collect_cols(self, &mut fcols);
                }
                for fc in &fcols {
                    if self.load_segment(seg_idx, &[fc.as_str()]).is_none() {
                        return None;
                    }
                }
                let seg = self.load_segment(seg_idx, payload_cols)?;
                let sel = filter_segment_rows(seg.tc(), filters)?;
                if sel.is_empty() {
                    Some(None)
                } else {
                    Some(Some((seg, sel)))
                }
            }
            ColRel::PreFilteredSegs(_) => unreachable!(),
        }
    }
}

#[inline]
fn find_subslice_fast(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let nlen = needle.len();
    if nlen == 0 {
        return Some(0);
    }
    if haystack.len() < nlen {
        return None;
    }
    let first = needle[0];
    if nlen == 1 {
        let splat = 0x0101_0101_0101_0101u64.wrapping_mul(u64::from(first));
        let mut i = 0usize;
        while i + 8 <= haystack.len() {
            let w = u64::from_le_bytes([
                haystack[i],
                haystack[i + 1],
                haystack[i + 2],
                haystack[i + 3],
                haystack[i + 4],
                haystack[i + 5],
                haystack[i + 6],
                haystack[i + 7],
            ]);
            let x = w ^ splat;
            let eq_mask = x.wrapping_sub(0x0101_0101_0101_0101u64)
                & !x
                & 0x8080_8080_8080_8080u64;
            if eq_mask != 0 {
                return Some(i + ((eq_mask.trailing_zeros() >> 3) as usize));
            }
            i += 8;
        }
        while i < haystack.len() {
            if haystack[i] == first {
                return Some(i);
            }
            i += 1;
        }
        return None;
    }
    let last = needle[nlen - 1];
    let limit = haystack.len() - nlen;
    let splat = 0x0101_0101_0101_0101u64.wrapping_mul(u64::from(first));
    let mut i = 0usize;
    while i + 8 <= limit + 1 {
        let w = u64::from_le_bytes([
            haystack[i],
            haystack[i + 1],
            haystack[i + 2],
            haystack[i + 3],
            haystack[i + 4],
            haystack[i + 5],
            haystack[i + 6],
            haystack[i + 7],
        ]);
        let x = w ^ splat;
        let mut eq_mask =
            x.wrapping_sub(0x0101_0101_0101_0101u64) & !x & 0x8080_8080_8080_8080u64;
        while eq_mask != 0 {
            let off = (eq_mask.trailing_zeros() >> 3) as usize;
            let pos = i + off;
            if haystack[pos + nlen - 1] == last
                && (nlen <= 2 || haystack[pos + 1..pos + nlen - 1] == needle[1..nlen - 1])
            {
                return Some(pos);
            }
            eq_mask &= eq_mask - 1;
        }
        i += 8;
    }
    while i <= limit {
        if haystack[i] == first
            && haystack[i + nlen - 1] == last
            && (nlen <= 2 || haystack[i + 1..i + nlen - 1] == needle[1..nlen - 1])
        {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// ASCII `%` / `_` SQL `LIKE` byte glob matcher (`0` allocations, fast `%`-substring chain for `Q13`/`Q09`).
fn raw_bytes_like_match(s: &[u8], pat: &[u8]) -> bool {
    if !pat.contains(&b'_') {
        if pat.is_empty() {
            return s.is_empty();
        }
        if !pat.contains(&b'%') {
            return s == pat;
        }
        let anchored_start = pat[0] != b'%';
        let anchored_end = pat[pat.len() - 1] != b'%';
        let mut p_cur = 0usize;
        let mut s_cur = 0usize;
        let mut s_end = s.len();

        if anchored_start {
            let mut p_tok_end = 0usize;
            while p_tok_end < pat.len() && pat[p_tok_end] != b'%' {
                p_tok_end += 1;
            }
            let prefix = &pat[..p_tok_end];
            if s.len() < prefix.len() || &s[..prefix.len()] != prefix {
                return false;
            }
            s_cur = prefix.len();
            p_cur = p_tok_end;
        }

        let mut pat_limit = pat.len();
        if anchored_end {
            let mut p_suf_start = pat.len();
            while p_suf_start > p_cur && pat[p_suf_start - 1] != b'%' {
                p_suf_start -= 1;
            }
            let suffix = &pat[p_suf_start..];
            if s_end - s_cur < suffix.len() || &s[s_end - suffix.len()..] != suffix {
                return false;
            }
            s_end -= suffix.len();
            pat_limit = p_suf_start;
        }

        while p_cur < pat_limit {
            while p_cur < pat_limit && pat[p_cur] == b'%' {
                p_cur += 1;
            }
            if p_cur >= pat_limit {
                break;
            }
            let mut tok_end = p_cur;
            while tok_end < pat_limit && pat[tok_end] != b'%' {
                tok_end += 1;
            }
            let needle = &pat[p_cur..tok_end];
            let Some(rel_pos) = find_subslice_fast(&s[s_cur..s_end], needle) else {
                return false;
            };
            s_cur += rel_pos + needle.len();
            p_cur = tok_end;
        }
        return true;
    }

    let (mut si, mut pi) = (0usize, 0usize);
    let (mut star_pi, mut star_si) = (usize::MAX, 0usize);
    while si < s.len() {
        if pi < pat.len() && (pat[pi] == b'_' || pat[pi] == s[si]) {
            si += 1;
            pi += 1;
        } else if pi < pat.len() && pat[pi] == b'%' {
            star_pi = pi;
            pi += 1;
            star_si = si;
        } else if star_pi != usize::MAX {
            pi = star_pi + 1;
            star_si += 1;
            si = star_si;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == b'%' {
        pi += 1;
    }
    pi == pat.len()
}

fn extract_const_text_lit(expr: &Expression) -> Option<std::borrow::Cow<'_, str>> {
    match expr {
        Expression::Literal(AstValue::String(s)) => Some(std::borrow::Cow::Borrowed(s.as_str())),
        Expression::Literal(AstValue::Timestamp(ts)) => {
            Some(std::borrow::Cow::Owned(epoch_secs_to_iso10(*ts)))
        }
        Expression::Cast {
            expr: inner,
            target_type,
        } => {
            let tt = target_type.to_ascii_uppercase();
            if tt == "DATE" {
                let base = extract_const_text_lit(inner)?;
                if base.len() >= 10 {
                    Some(std::borrow::Cow::Owned(base[..10].to_string()))
                } else {
                    Some(base)
                }
            } else if tt.contains("CHAR") || tt == "TEXT" || tt == "STRING" {
                extract_const_text_lit(inner)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn extract_raw_text_col_or_substr(
    expr: &Expression,
    target_col: &str,
) -> Option<Option<(i64, Option<i64>)>> {
    match expr {
        Expression::Column(c) | Expression::QualifiedColumn { column: c, .. }
            if c.eq_ignore_ascii_case(target_col) =>
        {
            Some(None)
        }
        Expression::Function { name, args }
            if (name.eq_ignore_ascii_case("SUBSTR") || name.eq_ignore_ascii_case("SUBSTRING"))
                && (2..=3).contains(&args.len()) =>
        {
            let is_col = match &args[0] {
                Expression::Column(c) | Expression::QualifiedColumn { column: c, .. } => {
                    c.eq_ignore_ascii_case(target_col)
                }
                _ => false,
            };
            if !is_col {
                return None;
            }
            let Expression::Literal(AstValue::Int(start_1)) = args[1] else {
                return None;
            };
            let opt_len = if args.len() == 3 {
                let Expression::Literal(AstValue::Int(ln)) = args[2] else {
                    return None;
                };
                if ln < 0 {
                    return None;
                }
                Some(ln)
            } else {
                None
            };
            Some(Some((start_1, opt_len)))
        }
        _ => None,
    }
}

#[inline]
fn slice_raw_text_bytes<'a>(db: &'a [u8], sub: Option<(i64, Option<i64>)>) -> Option<&'a [u8]> {
    let Some((start_1, opt_len)) = sub else {
        return Some(db);
    };
    let mut start_0 = start_1 - 1;
    let mut take_len = opt_len;
    if start_0 < 0 {
        if let Some(ln) = take_len {
            let adj = ln + start_0;
            if adj <= 0 {
                return Some(&[]);
            }
            take_len = Some(adj);
        }
        start_0 = 0;
    }
    let st = start_0 as usize;
    if db.is_ascii() {
        if st >= db.len() {
            return Some(&[]);
        }
        let end = match take_len {
            Some(ln) => st.saturating_add(ln as usize).min(db.len()),
            None => db.len(),
        };
        Some(&db[st..end])
    } else {
        let s = std::str::from_utf8(db).ok()?;
        let mut chars = s.char_indices();
        let byte_start = match chars.nth(st) {
            Some((bi, _)) => bi,
            None => return Some(&[]),
        };
        let byte_end = match take_len {
            None => s.len(),
            Some(0) => byte_start,
            Some(ln) => match chars.nth((ln as usize) - 1) {
                Some((bi, _)) => bi,
                None => s.len(),
            },
        };
        Some(&s.as_bytes()[byte_start..byte_end])
    }
}

fn raw_text_expr_supported(expr: &Expression, target_col: &str) -> bool {
    match expr {
        Expression::Binary { left, op, right } => match op {
            Operator::And | Operator::Or => {
                raw_text_expr_supported(left, target_col)
                    && raw_text_expr_supported(right, target_col)
            }
            Operator::Eq
            | Operator::Ne
            | Operator::Lt
            | Operator::Le
            | Operator::Gt
            | Operator::Ge => {
                let col_lhs = extract_raw_text_col_or_substr(left, target_col).is_some();
                let col_rhs = extract_raw_text_col_or_substr(right, target_col).is_some();
                let lit_rhs = extract_const_text_lit(right).is_some();
                let lit_lhs = extract_const_text_lit(left).is_some();
                (col_lhs && lit_rhs) || (lit_lhs && col_rhs)
            }
            _ => false,
        },
        Expression::Unary {
            op: UnaryOperator::Not,
            expr: inner,
        } => raw_text_expr_supported(inner, target_col),
        Expression::In {
            expr: inner, list, ..
        } => {
            extract_raw_text_col_or_substr(inner, target_col).is_some()
                && !list.is_empty()
                && list.iter().all(|e| extract_const_text_lit(e).is_some())
        }
        Expression::Like {
            expr: inner,
            pattern,
            case_insensitive,
            ..
        } => {
            extract_raw_text_col_or_substr(inner, target_col).is_some()
                && !*case_insensitive
                && pattern.is_ascii()
        }
        Expression::Between {
            expr: inner,
            low,
            high,
            ..
        } => {
            extract_raw_text_col_or_substr(inner, target_col).is_some()
                && extract_const_text_lit(low).is_some()
                && extract_const_text_lit(high).is_some()
        }
        _ => false,
    }
}

fn eval_raw_text_expr_on_bytes(expr: &Expression, db: &[u8]) -> bool {
    match expr {
        Expression::Binary { left, op, right } => match op {
            Operator::And => {
                eval_raw_text_expr_on_bytes(left, db) && eval_raw_text_expr_on_bytes(right, db)
            }
            Operator::Or => {
                eval_raw_text_expr_on_bytes(left, db) || eval_raw_text_expr_on_bytes(right, db)
            }
            Operator::Eq
            | Operator::Ne
            | Operator::Lt
            | Operator::Le
            | Operator::Gt
            | Operator::Ge => {
                if let (Some(sub), Some(s)) = (
                    extract_raw_text_col_or_substr(left, ""),
                    extract_const_text_lit(right),
                ) {
                    let _ = (sub, s);
                }
                // Match whichever side is the column/substring expression
                let eval_cmp = |lhs_b: &[u8], rhs_b: &[u8]| -> bool {
                    match op {
                        Operator::Eq => lhs_b == rhs_b,
                        Operator::Ne => lhs_b != rhs_b,
                        Operator::Lt => lhs_b < rhs_b,
                        Operator::Le => lhs_b <= rhs_b,
                        Operator::Gt => lhs_b > rhs_b,
                        Operator::Ge => lhs_b >= rhs_b,
                        _ => false,
                    }
                };
                if let Some(s) = extract_const_text_lit(right) {
                    let sub = match left.as_ref() {
                        Expression::Function { args, .. } if (2..=3).contains(&args.len()) => {
                            let Expression::Literal(AstValue::Int(st)) = args[1] else {
                                return false;
                            };
                            let ln = if args.len() == 3 {
                                let Expression::Literal(AstValue::Int(l)) = args[2] else {
                                    return false;
                                };
                                Some(l)
                            } else {
                                None
                            };
                            Some((st, ln))
                        }
                        _ => None,
                    };
                    let Some(sb) = slice_raw_text_bytes(db, sub) else {
                        return false;
                    };
                    eval_cmp(sb, s.as_bytes())
                } else if let Some(s) = extract_const_text_lit(left) {
                    let sub = match right.as_ref() {
                        Expression::Function { args, .. } if (2..=3).contains(&args.len()) => {
                            let Expression::Literal(AstValue::Int(st)) = args[1] else {
                                return false;
                            };
                            let ln = if args.len() == 3 {
                                let Expression::Literal(AstValue::Int(l)) = args[2] else {
                                    return false;
                                };
                                Some(l)
                            } else {
                                None
                            };
                            Some((st, ln))
                        }
                        _ => None,
                    };
                    let Some(sb) = slice_raw_text_bytes(db, sub) else {
                        return false;
                    };
                    eval_cmp(s.as_bytes(), sb)
                } else {
                    false
                }
            }
            _ => false,
        },
        Expression::Unary {
            op: UnaryOperator::Not,
            expr: inner,
        } => !eval_raw_text_expr_on_bytes(inner, db),
        Expression::In {
            expr: inner,
            list,
            negated,
        } => {
            let sub = match inner.as_ref() {
                Expression::Function { args, .. } if (2..=3).contains(&args.len()) => {
                    let Expression::Literal(AstValue::Int(st)) = args[1] else {
                        return false;
                    };
                    let ln = if args.len() == 3 {
                        let Expression::Literal(AstValue::Int(l)) = args[2] else {
                            return false;
                        };
                        Some(l)
                    } else {
                        None
                    };
                    Some((st, ln))
                }
                _ => None,
            };
            let Some(sb) = slice_raw_text_bytes(db, sub) else {
                return false;
            };
            let hit = list
                .iter()
                .any(|e| extract_const_text_lit(e).is_some_and(|s| sb == s.as_bytes()));
            if *negated { !hit } else { hit }
        }
        Expression::Like {
            expr: inner,
            pattern,
            negated,
            ..
        } => {
            let sub = match inner.as_ref() {
                Expression::Function { args, .. } if (2..=3).contains(&args.len()) => {
                    let Expression::Literal(AstValue::Int(st)) = args[1] else {
                        return false;
                    };
                    let ln = if args.len() == 3 {
                        let Expression::Literal(AstValue::Int(l)) = args[2] else {
                            return false;
                        };
                        Some(l)
                    } else {
                        None
                    };
                    Some((st, ln))
                }
                _ => None,
            };
            let Some(sb) = slice_raw_text_bytes(db, sub) else {
                return false;
            };
            let hit = raw_bytes_like_match(sb, pattern.as_bytes());
            if *negated { !hit } else { hit }
        }
        Expression::Between {
            expr: inner,
            low,
            high,
            negated,
        } => {
            let (Some(lo), Some(hi)) = (extract_const_text_lit(low), extract_const_text_lit(high))
            else {
                return false;
            };
            let sub = match inner.as_ref() {
                Expression::Function { args, .. } if (2..=3).contains(&args.len()) => {
                    let Expression::Literal(AstValue::Int(st)) = args[1] else {
                        return false;
                    };
                    let ln = if args.len() == 3 {
                        let Expression::Literal(AstValue::Int(l)) = args[2] else {
                            return false;
                        };
                        Some(l)
                    } else {
                        None
                    };
                    Some((st, ln))
                }
                _ => None,
            };
            let Some(sb) = slice_raw_text_bytes(db, sub) else {
                return false;
            };
            let hit = sb >= lo.as_bytes() && sb <= hi.as_bytes();
            if *negated { !hit } else { hit }
        }
        _ => false,
    }
}

fn extract_raw_text_filter_col(
    rel: &ColRel,
    dt: &DiskColumnTable,
    expr: &Expression,
) -> Option<String> {
    let mut cset = HashSet::new();
    LocalFilter::Expr(expr.clone()).collect_cols(rel, &mut cset);
    if cset.len() != 1 {
        return None;
    }
    let col = cset.into_iter().next()?;
    let &ci = dt.col_index.get(&col)?;
    if !matches!(
        dt.inferred_col_kind(ci),
        DiskColKind::Text | DiskColKind::AllNull
    ) {
        return None;
    }
    raw_text_expr_supported(expr, &col).then_some(col)
}

enum CompiledRawTextPred<'a> {
    /// Pre-split `%tok0%tok1%...%` (`anchored_start`, `anchored_end`, `negated`, `tokens`)
    /// eliminating `15,000,000` per-row AST walks and `%` tokenizations in `Q13` / `Q09`!
    PercentChain {
        anchored_start: bool,
        anchored_end: bool,
        negated: bool,
        tokens: Vec<&'a [u8]>,
    },
    Generic(&'a Expression),
}

impl<'a> CompiledRawTextPred<'a> {
    fn compile(expr: &'a Expression) -> Self {
        let mut cur = expr;
        let mut outer_neg = false;
        while let Expression::Unary {
            op: UnaryOperator::Not,
            expr: inner,
        } = cur
        {
            outer_neg = !outer_neg;
            cur = inner;
        }
        if let Expression::Like {
            expr: inner,
            pattern,
            negated,
            case_insensitive: false,
        } = cur
            && matches!(
                inner.as_ref(),
                Expression::Column(_) | Expression::QualifiedColumn { .. }
            )
            && pattern.is_ascii()
            && !pattern.is_empty()
            && !pattern.as_bytes().contains(&b'_')
            && pattern.as_bytes().contains(&b'%')
        {
            let pb = pattern.as_bytes();
            let anchored_start = pb[0] != b'%';
            let anchored_end = pb[pb.len() - 1] != b'%';
            let tokens: Vec<&'a [u8]> = pb.split(|&b| b == b'%').filter(|t| !t.is_empty()).collect();
            return Self::PercentChain {
                anchored_start,
                anchored_end,
                negated: outer_neg ^ (*negated),
                tokens,
            };
        }
        Self::Generic(expr)
    }

    #[inline]
    fn eval(&self, db: &[u8]) -> bool {
        match self {
            Self::PercentChain {
                anchored_start,
                anchored_end,
                negated,
                tokens,
            } => {
                let hit = 'chain: {
                    if tokens.is_empty() {
                        break 'chain true;
                    }
                    let mut s_cur = 0usize;
                    let mut s_end = db.len();
                    let mut t_lo = 0usize;
                    let mut t_hi = tokens.len();
                    if *anchored_start {
                        let first_tok = tokens[0];
                        if s_end < first_tok.len() || &db[..first_tok.len()] != first_tok {
                            break 'chain false;
                        }
                        s_cur = first_tok.len();
                        t_lo = 1;
                    }
                    if *anchored_end && t_lo < t_hi {
                        let last_tok = tokens[t_hi - 1];
                        if s_end - s_cur < last_tok.len()
                            || &db[s_end - last_tok.len()..] != last_tok
                        {
                            break 'chain false;
                        }
                        s_end -= last_tok.len();
                        t_hi -= 1;
                    }
                    for &needle in &tokens[t_lo..t_hi] {
                        let Some(rel) = find_subslice_fast(&db[s_cur..s_end], needle) else {
                            break 'chain false;
                        };
                        s_cur += rel + needle.len();
                    }
                    true
                };
                if *negated { !hit } else { hit }
            }
            Self::Generic(ex) => eval_raw_text_expr_on_bytes(ex, db),
        }
    }
}

/// Evaluate single-column `.jcol` `Text` predicates directly over `RawTextSlice` dictionary bytes +
/// 1/2/4-byte codes (`0` `Arc<str>` heap allocations, `0` `FSST` full-dictionary decoding!).
fn apply_raw_text_dict_filters(
    dt: &DiskColumnTable,
    seg_idx: usize,
    raw_txt_lfs: &[(String, Expression)],
    initial_sel: Option<Vec<u32>>,
) -> Result<(Option<Vec<u32>>, Vec<LocalFilter>), ()> {
    let mut grouped: Vec<(String, Vec<&Expression>)> = Vec::new();
    for (col, ex) in raw_txt_lfs {
        if let Some((_, list)) = grouped.iter_mut().find(|(c, _)| c == col) {
            list.push(ex);
        } else {
            grouped.push((col.clone(), vec![ex]));
        }
    }
    // Evaluate columns with smaller dictionary / fewer expressions stably
    let mut cur_sel = initial_sel;
    let mut fallback_lfs: Vec<LocalFilter> = Vec::new();
    let seg_len = dt.segments.get(seg_idx).ok_or(())?.len as usize;

    for (col, exprs) in grouped {
        let compiled: Vec<CompiledRawTextPred<'_>> =
            exprs.iter().map(|ex| CompiledRawTextPred::compile(ex)).collect();
        let fsst_hint: Option<(&[u8], bool)> = if compiled.len() == 1 {
            if let CompiledRawTextPred::PercentChain {
                anchored_start: false,
                negated,
                ref tokens,
                ..
            } = compiled[0]
            {
                tokens.first().filter(|t| t.len() >= 2).map(|&t| (t, negated))
            } else {
                None
            }
        } else {
            None
        };
        let eval_res = dt
            .filter_raw_text_codes_with_fsst_hint(seg_idx, &col, cur_sel.take(), fsst_hint, |db| {
                compiled.iter().all(|cp| cp.eval(db))
            })
            .map_err(|_| ())?;
        match eval_res {
            None => {
                for ex in exprs {
                    fallback_lfs.push(LocalFilter::Expr(ex.clone()));
                }
            }
            Some(None) => return Ok((None, Vec::new())),
            Some(Some(next_sel)) => {
                cur_sel = Some(next_sel);
            }
        }
    }
    let out_sel = cur_sel.unwrap_or_else(|| (0..seg_len as u32).collect());
    Ok((Some(out_sel), fallback_lfs))
}

#[inline]
fn parse_iso_ymd_bytes_to_i32(b: &[u8]) -> Option<i32> {
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let d = |c: u8| -> Option<i32> { c.is_ascii_digit().then(|| i32::from(c - b'0')) };
    let y = d(b[0])? * 1000 + d(b[1])? * 100 + d(b[2])? * 10 + d(b[3])?;
    let m = d(b[5])? * 10 + d(b[6])?;
    let day = d(b[8])? * 10 + d(b[9])?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&day) {
        return None;
    }
    Some((y << 9) | (m << 5) | day)
}

/// Evaluate 2-column `.jcol` ISO-date comparisons (`l_commitdate < l_receiptdate`,
/// `l_shipdate < l_commitdate` in `TPC-H Q04`, `Q12`, `Q21`) directly over `RawTextSlice`
/// without allocating `256 KB` `Vec<u32>` or `Arc<str>` dictionaries!
fn apply_raw_text_iso_col_cmp_filters(
    rel: &ColRel,
    dt: &DiskColumnTable,
    seg_idx: usize,
    lfs: &[LocalFilter],
    initial_sel: Option<Vec<u32>>,
) -> Result<(Option<Vec<u32>>, Vec<LocalFilter>), ()> {
    let resolve_plain_text_col = |ex: &Expression| -> Option<String> {
        let raw_c = match ex {
            Expression::Column(c) => c.as_str(),
            Expression::QualifiedColumn { column, .. } => column.as_str(),
            _ => return None,
        };
        let canon = rel.resolve_col_name(raw_c)?;
        let &ci = dt.col_index.get(&canon)?;
        matches!(dt.inferred_col_kind(ci), DiskColKind::Text).then_some(canon)
    };

    let mut cand_cmps: Vec<(String, Operator, String, LocalFilter)> = Vec::new();
    let mut rem_lfs: Vec<LocalFilter> = Vec::new();
    for lf in lfs {
        if let LocalFilter::Expr(Expression::Binary { left, op, right }) = lf
            && matches!(
                op,
                Operator::Eq
                    | Operator::Ne
                    | Operator::Lt
                    | Operator::Le
                    | Operator::Gt
                    | Operator::Ge
            )
            && let (Some(ca), Some(cb)) =
                (resolve_plain_text_col(left), resolve_plain_text_col(right))
            && ca != cb
        {
            cand_cmps.push((ca, *op, cb, lf.clone()));
        } else {
            rem_lfs.push(lf.clone());
        }
    }
    let seg_len = dt.segments.get(seg_idx).ok_or(())?.len as usize;
    if cand_cmps.is_empty() {
        let out = initial_sel.unwrap_or_else(|| (0..seg_len as u32).collect());
        return Ok((Some(out), rem_lfs));
    }

    let mut loaded: Vec<(String, crate::disk_col_segments::RawTextSlice, Vec<i32>)> = Vec::new();
    let mut ensure_iso_col = |cname: &str| -> Option<usize> {
        if let Some(idx) = loaded.iter().position(|(n, _, _)| n == cname) {
            return Some(idx);
        }
        let ts = dt.read_raw_text_slice(seg_idx, cname).ok()??;
        let mut keys = Vec::with_capacity(ts.dict_len);
        for di in 0..ts.dict_len {
            keys.push(parse_iso_ymd_bytes_to_i32(ts.dict_bytes(di))?);
        }
        let idx = loaded.len();
        loaded.push((cname.to_string(), ts, keys));
        Some(idx)
    };

    let mut active_cmps: Vec<(usize, Operator, usize)> = Vec::with_capacity(cand_cmps.len());
    for (ca, op, cb, orig_lf) in cand_cmps {
        if let (Some(ia), Some(ib)) = (ensure_iso_col(&ca), ensure_iso_col(&cb)) {
            active_cmps.push((ia, op, ib));
        } else {
            rem_lfs.push(orig_lf);
        }
    }
    if active_cmps.is_empty() {
        let out = initial_sel.unwrap_or_else(|| (0..seg_len as u32).collect());
        return Ok((Some(out), rem_lfs));
    }

    let row_ok = |ri: usize| -> bool {
        for &(ia, op, ib) in &active_cmps {
            let (_, ref tsa, ref ka) = loaded[ia];
            let (_, ref tsb, ref kb) = loaded[ib];
            let (Some(ca), Some(cb)) = (tsa.code_at(ri), tsb.code_at(ri)) else {
                return false;
            };
            let (Some(&va), Some(&vb)) = (ka.get(ca as usize), kb.get(cb as usize)) else {
                return false;
            };
            let pass = match op {
                Operator::Eq => va == vb,
                Operator::Ne => va != vb,
                Operator::Lt => va < vb,
                Operator::Le => va <= vb,
                Operator::Gt => va > vb,
                Operator::Ge => va >= vb,
                _ => false,
            };
            if !pass {
                return false;
            }
        }
        true
    };

    let next_sel: Vec<u32> = match initial_sel {
        Some(prev) => {
            let mut out = Vec::with_capacity(prev.len());
            for r in prev {
                if row_ok(r as usize) {
                    out.push(r);
                }
            }
            out
        }
        None => {
            let mut out = Vec::new();
            for ri in 0..seg_len {
                if row_ok(ri) {
                    out.push(ri as u32);
                }
            }
            out
        }
    };
    if next_sel.is_empty() {
        Ok((None, Vec::new()))
    } else {
        Ok((Some(next_sel), rem_lfs))
    }
}

/// Owned scalar value for compact build rows, group keys, and output assembly.
#[derive(Debug, Clone)]
enum OwnedVal {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Arc<str>),
}

impl OwnedVal {
    fn to_json(&self) -> serde_json::Value {
        match self {
            OwnedVal::Null => serde_json::Value::Null,
            OwnedVal::Bool(b) => serde_json::Value::Bool(*b),
            OwnedVal::Int(i) => serde_json::Value::Number(serde_json::Number::from(*i)),
            OwnedVal::Float(f) => serde_json::Number::from_f64(*f)
                .map(serde_json::Value::Number)
                .unwrap_or(serde_json::Value::Null),
            OwnedVal::Str(s) => serde_json::Value::String(s.to_string()),
        }
    }
}

/// Borrowed scalar value during per-row segment evaluation (zero heap allocations!).
#[derive(Debug, Clone, Copy)]
enum BVal<'a> {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(&'a str),
}

impl<'a> BVal<'a> {
    #[inline]
    fn as_f64(self) -> Option<f64> {
        match self {
            BVal::Int(i) => Some(i as f64),
            BVal::Float(f) => Some(f),
            _ => None,
        }
    }

    #[inline]
    fn as_i64(self) -> Option<i64> {
        match self {
            BVal::Int(i) => Some(i),
            _ => None,
        }
    }

    fn to_owned_val(self) -> OwnedVal {
        match self {
            BVal::Null => OwnedVal::Null,
            BVal::Bool(b) => OwnedVal::Bool(b),
            BVal::Int(i) => OwnedVal::Int(i),
            BVal::Float(f) => OwnedVal::Float(f),
            BVal::Str(s) => OwnedVal::Str(Arc::from(s)),
        }
    }
}

#[inline]
fn nl(nulls: &[bool], row: usize) -> bool {
    !nulls.is_empty() && nulls[row]
}

#[inline]
fn read_col_bval(col: &Col, row: usize) -> BVal<'_> {
    match col {
        Col::Int(ints, nulls) => {
            if nl(nulls, row) {
                BVal::Null
            } else {
                BVal::Int(ints.at(row))
            }
        }
        Col::Float(vals, nulls) => {
            if nl(nulls, row) {
                BVal::Null
            } else {
                BVal::Float(vals[row])
            }
        }
        Col::Text(codes, dict) => {
            let c = codes[row];
            if c == NULL_TEXT_CODE {
                BVal::Null
            } else {
                dict.get(c as usize)
                    .map_or(BVal::Null, |s| BVal::Str(s.as_ref()))
            }
        }
        Col::Other => BVal::Null,
    }
}

/// Summary for correlated `EXISTS (... WHERE inner.k = outer.k AND inner.c <> outer.c)`.
#[derive(Debug, Clone, Copy)]
enum NeqSummary {
    One(i64),
    Many,
}

/// Dense integer bitset for `[min_key ..= max_key]` semi/anti-joins (`<= 8 MB`).
#[derive(Debug, Clone)]
struct DenseKeyBits {
    min_key: i64,
    max_key: i64,
    popcnt: usize,
    words: Vec<u64>,
}

impl DenseKeyBits {
    fn from_keys(keys: &[i64]) -> Option<Self> {
        if keys.is_empty() {
            return Some(Self {
                min_key: 1,
                max_key: 0,
                popcnt: 0,
                words: Vec::new(),
            });
        }
        let mut lo = i64::MAX;
        let mut hi = i64::MIN;
        for &k in keys {
            lo = lo.min(k);
            hi = hi.max(k);
        }
        let span = (hi as i128) - (lo as i128);
        if !(0..=64_000_000).contains(&span) {
            return None;
        }
        let nwords = ((span as usize) + 64) / 64;
        let mut words = vec![0u64; nwords];
        let mut popcnt = 0usize;
        for &k in keys {
            let bit = (k - lo) as usize;
            let mask = 1u64 << (bit & 63);
            let w = &mut words[bit >> 6];
            if (*w & mask) == 0 {
                *w |= mask;
                popcnt += 1;
            }
        }
        Some(Self {
            min_key: lo,
            max_key: hi,
            popcnt,
            words,
        })
    }

    fn from_atomic_words(base_lo: i64, atomic_words: Vec<std::sync::atomic::AtomicU64>) -> Self {
        let mut words: Vec<u64> = atomic_words
            .into_iter()
            .map(std::sync::atomic::AtomicU64::into_inner)
            .collect();
        let Some(first_w) = words.iter().position(|&w| w != 0) else {
            return Self {
                min_key: 1,
                max_key: 0,
                popcnt: 0,
                words: Vec::new(),
            };
        };
        let last_w = words.iter().rposition(|&w| w != 0).unwrap_or(first_w);
        let popcnt: usize = words[first_w..=last_w]
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum();
        let min_key = base_lo + (first_w as i64) * 64;
        let max_key = base_lo
            + (last_w as i64) * 64
            + (63 - (words[last_w].leading_zeros() as i64));
        words.truncate(last_w + 1);
        if first_w > 0 {
            words.drain(..first_w);
        }
        Self {
            min_key,
            max_key,
            popcnt,
            words,
        }
    }

    #[inline]
    fn contains(&self, k: i64) -> bool {
        if k < self.min_key || k > self.max_key {
            return false;
        }
        let bit = (k - self.min_key) as usize;
        (self.words[bit >> 6] >> (bit & 63)) & 1 != 0
    }

    #[inline]
    fn overlaps_range(&self, lo: i64, hi: i64) -> bool {
        if self.words.is_empty() || hi < self.min_key || lo > self.max_key {
            return false;
        }
        let c_lo = lo.max(self.min_key);
        let c_hi = hi.min(self.max_key);
        let b0 = (c_lo - self.min_key) as usize;
        let b1 = (c_hi - self.min_key) as usize;
        let w0 = b0 >> 6;
        let w1 = b1 >> 6;
        let start_mask = !0u64 << (b0 & 63);
        let end_mask = if (b1 & 63) == 63 {
            !0u64
        } else {
            (1u64 << ((b1 & 63) + 1)) - 1
        };
        if w0 == w1 {
            return (self.words[w0] & start_mask & end_mask) != 0;
        }
        if (self.words[w0] & start_mask) != 0 || (self.words[w1] & end_mask) != 0 {
            return true;
        }
        self.words[(w0 + 1)..w1].iter().any(|&w| w != 0)
    }

    #[inline]
    fn read_word64_at(&self, start_key: i64) -> u64 {
        if self.words.is_empty() || start_key > self.max_key {
            return 0;
        }
        let mut mask_lo = 0u64;
        let k_base = if start_key < self.min_key {
            let gap = (self.min_key - start_key) as u64;
            if gap >= 64 {
                return 0;
            }
            mask_lo = gap;
            self.min_key
        } else {
            start_key
        };
        let bit = (k_base - self.min_key) as usize;
        let w = bit >> 6;
        if w >= self.words.len() {
            return 0;
        }
        let sh = bit & 63;
        let raw = if sh == 0 {
            self.words[w]
        } else {
            let lo_part = self.words[w] >> sh;
            let hi_part = self
                .words
                .get(w + 1)
                .map_or(0u64, |&nw| nw << (64 - sh));
            lo_part | hi_part
        };
        if mask_lo == 0 {
            raw
        } else {
            raw << mask_lo
        }
    }

    fn intersect(&self, other: &Self) -> Self {
        let c_lo = self.min_key.max(other.min_key);
        let c_hi = self.max_key.min(other.max_key);
        if self.words.is_empty() || other.words.is_empty() || c_lo > c_hi {
            return Self {
                min_key: 1,
                max_key: 0,
                popcnt: 0,
                words: Vec::new(),
            };
        }
        let span_bits = (c_hi as i128 - c_lo as i128 + 1) as usize;
        let n_words = span_bits.div_ceil(64);
        let mut out_words = Vec::with_capacity(n_words);
        for wi in 0..n_words {
            let k = c_lo + (wi as i64) * 64;
            let mut w = self.read_word64_at(k) & other.read_word64_at(k);
            if wi + 1 == n_words {
                let rem = span_bits & 63;
                if rem != 0 {
                    w &= (1u64 << rem) - 1;
                }
            }
            out_words.push(w);
        }
        let Some(first_w) = out_words.iter().position(|&w| w != 0) else {
            return Self {
                min_key: 1,
                max_key: 0,
                popcnt: 0,
                words: Vec::new(),
            };
        };
        let last_w = out_words.iter().rposition(|&w| w != 0).unwrap_or(first_w);
        let popcnt: usize = out_words[first_w..=last_w]
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum();
        let min_key = c_lo + (first_w as i64) * 64;
        let max_key =
            c_lo + (last_w as i64) * 64 + (63 - (out_words[last_w].leading_zeros() as i64));
        out_words.truncate(last_w + 1);
        if first_w > 0 {
            out_words.drain(..first_w);
        }
        Self {
            min_key,
            max_key,
            popcnt,
            words: out_words,
        }
    }
}

#[derive(Clone)]
enum IntKeySet {
    Dense(Arc<DenseKeyBits>),
    Hash(Arc<FxSet<i64>>),
}

impl IntKeySet {
    fn intersect(&self, other: &Self) -> Self {
        match (self, other) {
            (IntKeySet::Dense(a), IntKeySet::Dense(b)) => {
                if Arc::ptr_eq(a, b) {
                    return IntKeySet::Dense(Arc::clone(a));
                }
                IntKeySet::Dense(Arc::new(a.intersect(b)))
            }
            (IntKeySet::Hash(a), IntKeySet::Hash(b)) => {
                if Arc::ptr_eq(a, b) {
                    return IntKeySet::Hash(Arc::clone(a));
                }
                let (sm, lg) = if a.len() <= b.len() { (a, b) } else { (b, a) };
                let mut out = FxSet::default();
                out.reserve(sm.len());
                for &k in sm.iter() {
                    if lg.contains(&k) {
                        out.insert(k);
                    }
                }
                IntKeySet::Hash(Arc::new(out))
            }
            (IntKeySet::Hash(h), IntKeySet::Dense(d))
            | (IntKeySet::Dense(d), IntKeySet::Hash(h)) => {
                let mut out = FxSet::default();
                out.reserve(h.len().min(d.popcnt));
                for &k in h.iter() {
                    if d.contains(k) {
                        out.insert(k);
                    }
                }
                IntKeySet::Hash(Arc::new(out))
            }
        }
    }
}

/// Merge a positive `KeyIn` into `filters`: if a positive `KeyIn` on `col` already exists,
/// intersect in-place so zero duplicate `KeyIn` passes ever execute and `estimated_len()`
/// reflects exact joint selectivity! Returns `true` if `filters` became strictly tighter or new.
fn push_intersect_key_in(filters: &mut Vec<LocalFilter>, col: String, set: IntKeySet) -> bool {
    for lf in filters.iter_mut() {
        if let LocalFilter::KeyIn {
            col: ex_col,
            set: ex_set,
            negated: false,
        } = lf
            && ex_col.eq_ignore_ascii_case(&col)
        {
            let prev_len = ex_set.estimated_len();
            let merged = ex_set.intersect(&set);
            let new_len = merged.estimated_len();
            *ex_set = merged;
            return new_len < prev_len;
        }
    }
    filters.push(LocalFilter::KeyIn {
        col,
        set,
        negated: false,
    });
    true
}

impl IntKeySet {
    fn from_vec(keys: Vec<i64>) -> Self {
        if let Some(d) = DenseKeyBits::from_keys(&keys) {
            IntKeySet::Dense(Arc::new(d))
        } else {
            let mut s = FxSet::default();
            s.reserve(keys.len());
            for k in keys {
                s.insert(k);
            }
            IntKeySet::Hash(Arc::new(s))
        }
    }

    #[inline]
    fn contains(&self, k: i64) -> bool {
        match self {
            IntKeySet::Dense(d) => d.contains(k),
            IntKeySet::Hash(s) => s.contains(&k),
        }
    }

    #[inline]
    fn overlaps_range(&self, lo: i64, hi: i64) -> bool {
        if lo > hi {
            return false;
        }
        match self {
            IntKeySet::Dense(d) => d.overlaps_range(lo, hi),
            IntKeySet::Hash(s) => {
                if s.is_empty() {
                    false
                } else if (hi as i128) - (lo as i128) <= (s.len() as i128).min(256) {
                    (lo..=hi).any(|k| s.contains(&k))
                } else {
                    s.iter().any(|&k| k >= lo && k <= hi)
                }
            }
        }
    }

    fn estimated_len(&self) -> usize {
        match self {
            IntKeySet::Dense(d) => d.popcnt,
            IntKeySet::Hash(s) => s.len(),
        }
    }
}

/// Segment-local predicate over a single relation (evaluated before probing joins).
#[derive(Clone)]
enum LocalFilter {
    Expr(Expression),
    KeyIn {
        col: String,
        set: IntKeySet,
        negated: bool,
    },
    NeqExists {
        key_col: String,
        neq_col: String,
        shards: Arc<Vec<FxMap<i64, NeqSummary>>>,
        negated: bool,
    },
    CorrScalar1 {
        key_col: String,
        lhs_expr: Expression,
        op: Operator,
        map: Arc<FxMap<i64, f64>>,
    },
    CorrScalar2 {
        key_col1: String,
        key_col2: String,
        lhs_expr: Expression,
        op: Operator,
        map: Arc<FxMap<(i64, i64), f64>>,
    },
}

impl LocalFilter {
    fn collect_cols(&self, rel: &ColRel, out: &mut HashSet<String>) {
        match self {
            LocalFilter::Expr(e) => collect_single_rel_cols(e, rel, out),
            LocalFilter::KeyIn { col, .. } => {
                if let Some(c) = rel.resolve_col_name(col) {
                    out.insert(c);
                }
            }
            LocalFilter::NeqExists {
                key_col, neq_col, ..
            } => {
                if let Some(c) = rel.resolve_col_name(key_col) {
                    out.insert(c);
                }
                if let Some(c) = rel.resolve_col_name(neq_col) {
                    out.insert(c);
                }
            }
            LocalFilter::CorrScalar1 {
                key_col, lhs_expr, ..
            } => {
                if let Some(c) = rel.resolve_col_name(key_col) {
                    out.insert(c);
                }
                collect_single_rel_cols(lhs_expr, rel, out);
            }
            LocalFilter::CorrScalar2 {
                key_col1,
                key_col2,
                lhs_expr,
                ..
            } => {
                if let Some(c) = rel.resolve_col_name(key_col1) {
                    out.insert(c);
                }
                if let Some(c) = rel.resolve_col_name(key_col2) {
                    out.insert(c);
                }
                collect_single_rel_cols(lhs_expr, rel, out);
            }
        }
    }
}

/// Public entrypoint called by `SimpleQueryExecutor::execute_statement`.
pub fn try_execute_columnar_join(
    query: &SqlQuery,
    amorphic: &AmorphicTableStorage,
    request_limit: Option<usize>,
    start: Instant,
) -> Option<QueryResponse> {
    if query.set_op.is_some() || query.as_of_timestamp.is_some() || query.distinct {
        return None;
    }
    if query.from.as_ref().is_some_and(|f| f.lateral)
        || query
            .joins
            .iter()
            .any(|j| j.lateral || j.source_subquery.is_some())
    {
        return None;
    }
    if !query_benefits_from_columnar_join(query, amorphic) {
        return None;
    }

    let mut cte_rels: HashMap<String, ColRel> = HashMap::new();
    for cte in &query.ctes {
        if cte.recursive || cte.query.set_op.is_some() || cte.query.distinct {
            return None;
        }
        let tc = exec_query_to_table_columns(&cte.query, Some(&cte.columns), amorphic, &cte_rels)?;
        cte_rels.insert(cte.name.to_ascii_lowercase(), ColRel::Mem(Arc::new(tc)));
    }

    let mut q_no_ctes = query.clone();
    q_no_ctes.ctes.clear();
    let res = exec_core_query(&q_no_ctes, amorphic, &cte_rels);
    drop(cte_rels);
    if start.elapsed().as_millis() >= 25 {
        crate::disk_col_segments::trim_unused_heap_if_rss_exceeds_mb(900);
    }
    let (columns, mut rows) = res?;

    let mut truncated = false;
    if query.limit.is_none()
        && let Some(rlim) = request_limit
        && rows.len() > rlim
    {
        rows.truncate(rlim);
        truncated = true;
    }

    Some(QueryResponse {
        columns,
        rows,
        affected_rows: None,
        execution_time_ms: start.elapsed().as_millis() as u64,
        truncated,
        warnings: Vec::new(),
        energy_joules: None,
        power_watts: None,
        device_target: None,
        algorithm_type: None,
        session_id: None,
        viz_hint: None,
        energy_receipt: None,
    })
}

thread_local! {
    static COL_VIEW_STACK: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

struct ColViewStackGuard;
impl Drop for ColViewStackGuard {
    fn drop(&mut self) {
        COL_VIEW_STACK.with(|s| {
            let _ = s.borrow_mut().pop();
        });
    }
}

fn push_col_view_stack(lower_name: String) -> Option<ColViewStackGuard> {
    let ok = COL_VIEW_STACK.with(|s| {
        let mut guard = s.borrow_mut();
        if guard.len() >= 16 || guard.contains(&lower_name) {
            false
        } else {
            guard.push(lower_name);
            true
        }
    });
    ok.then_some(ColViewStackGuard)
}

fn table_is_columnar_scale(name: &str, amorphic: &AmorphicTableStorage) -> bool {
    if amorphic.disk_column_table(name).is_some() {
        return true;
    }
    if let Some((vsql, _)) = amorphic.get_view(name) {
        if amorphic.get_cached_view_columns(name, &vsql).is_some() {
            return true;
        }
        let Some(_g) = push_col_view_stack(name.to_ascii_lowercase()) else {
            return false;
        };
        let mut vp = joule_db_query::sql::SqlParser::new();
        if let Ok(joule_db_query::sql::SqlStatement::Select(vq)) = vp.parse(&vsql) {
            return query_benefits_from_columnar_join(&vq, amorphic);
        }
        return false;
    }
    amorphic.table_columns(name).is_some_and(|tc| tc.len >= 256)
}

fn expr_has_columnar_scale_subquery(expr: &Expression, amorphic: &AmorphicTableStorage) -> bool {
    match expr {
        Expression::Exists(subquery) | Expression::Subquery(subquery) => {
            ast_query_has_columnar_scale(subquery, amorphic)
        }
        Expression::In {
            expr: inner, list, ..
        } => {
            expr_has_columnar_scale_subquery(inner, amorphic)
                || list
                    .iter()
                    .any(|e| expr_has_columnar_scale_subquery(e, amorphic))
        }
        Expression::Binary { left, right, .. } => {
            expr_has_columnar_scale_subquery(left, amorphic)
                || expr_has_columnar_scale_subquery(right, amorphic)
        }
        Expression::Unary { expr: inner, .. }
        | Expression::IsNull { expr: inner, .. }
        | Expression::Like { expr: inner, .. }
        | Expression::Cast { expr: inner, .. } => expr_has_columnar_scale_subquery(inner, amorphic),
        Expression::Between {
            expr: e, low, high, ..
        } => {
            expr_has_columnar_scale_subquery(e, amorphic)
                || expr_has_columnar_scale_subquery(low, amorphic)
                || expr_has_columnar_scale_subquery(high, amorphic)
        }
        _ => false,
    }
}

fn ast_query_has_columnar_scale(q: &AstQuery, amorphic: &AmorphicTableStorage) -> bool {
    if let Some(ref src) = q.source
        && table_is_columnar_scale(src, amorphic)
    {
        return true;
    }
    if q.joins
        .iter()
        .any(|j| table_is_columnar_scale(&j.table, amorphic))
    {
        return true;
    }
    q.filter
        .as_ref()
        .is_some_and(|w| expr_has_columnar_scale_subquery(w, amorphic))
}

fn query_benefits_from_columnar_join(query: &SqlQuery, amorphic: &AmorphicTableStorage) -> bool {
    for cte in &query.ctes {
        if query_benefits_from_columnar_join(&cte.query, amorphic) {
            return true;
        }
    }
    if let Some(ref f) = query.from {
        match &f.source {
            FromSource::Table(name) if table_is_columnar_scale(name, amorphic) => return true,
            FromSource::Subquery(sub) if query_benefits_from_columnar_join(sub, amorphic) => {
                return true;
            }
            _ => {}
        }
    }
    for j in &query.joins {
        if table_is_columnar_scale(&j.table, amorphic) {
            return true;
        }
    }
    // Cyclic 3-way equi-join (`a ⋈ b ⋈ c` triangle/mule-ring pattern) benefits from CSR-Leapfrog WCOJ
    // even at moderate scale (`>= 32` edges) where binary hash joins suffer `O(|E|^2)` hub blowup!
    if query.joins.len() == 2
        && let Some(FromSource::Table(t0)) = query.from.as_ref().map(|f| &f.source)
        && query
            .joins
            .iter()
            .all(|j| matches!(j.join_type, JoinType::Inner | JoinType::Cross))
        && [
            t0.as_str(),
            query.joins[0].table.as_str(),
            query.joins[1].table.as_str(),
        ]
        .iter()
        .all(|&n| {
            amorphic.disk_column_table(n).is_some()
                || amorphic.table_columns(n).is_some_and(|tc| tc.len >= 32)
        })
    {
        return true;
    }
    query
        .where_clause
        .as_ref()
        .is_some_and(|w| expr_has_columnar_scale_subquery(w, amorphic))
}

fn load_rel(
    name: &str,
    amorphic: &AmorphicTableStorage,
    cte_rels: &HashMap<String, ColRel>,
) -> Option<ColRel> {
    if let Some(r) = cte_rels.get(&name.to_ascii_lowercase()) {
        return Some(r.clone());
    }
    if amorphic.has_computed_columns(name) {
        return None;
    }
    if let Some((vsql, vcols)) = amorphic.get_view(name) {
        if let Some(tc) = amorphic.get_cached_view_columns(name, &vsql) {
            return Some(ColRel::Mem(tc));
        }
        let _guard = push_col_view_stack(name.to_ascii_lowercase())?;
        let mut vp = joule_db_query::sql::SqlParser::new();
        let Ok(joule_db_query::sql::SqlStatement::Select(mut vq)) = vp.parse(&vsql) else {
            return None;
        };
        if vq.set_op.is_some() || vq.as_of_timestamp.is_some() || vq.distinct {
            return None;
        }
        let mut view_ctes: HashMap<String, ColRel> = HashMap::new();
        for cte in &vq.ctes {
            if cte.recursive || cte.query.set_op.is_some() || cte.query.distinct {
                return None;
            }
            let c_tc =
                exec_query_to_table_columns(&cte.query, Some(&cte.columns), amorphic, &view_ctes)?;
            view_ctes.insert(cte.name.to_ascii_lowercase(), ColRel::Mem(Arc::new(c_tc)));
        }
        vq.ctes.clear();
        let rename = vcols.as_deref().filter(|c| !c.is_empty());
        let tc = Arc::new(exec_query_to_table_columns(
            &vq, rename, amorphic, &view_ctes,
        )?);
        amorphic.put_cached_view_columns(name, vsql, tc.clone());
        return Some(ColRel::Mem(tc));
    }
    if let Ok(defs) = amorphic.get_column_defs(name)
        && defs.iter().any(|d| {
            let u = d.data_type.to_ascii_uppercase();
            u.starts_with("NUMERIC") || u.starts_with("DECIMAL")
        })
    {
        return None;
    }
    if let Some(dt) = amorphic.disk_column_table(name) {
        return Some(ColRel::Disk(dt));
    }
    amorphic.table_columns(name).map(ColRel::Mem)
}

fn rows_to_table_columns(
    col_names: &[String],
    rows: &[Vec<serde_json::Value>],
) -> Option<TableColumns> {
    let n = rows.len();
    let ncols = col_names.len();
    let mut decoded: Vec<(String, Col)> = Vec::with_capacity(ncols);
    for (ci, cname) in col_names.iter().enumerate() {
        let mut saw_int = false;
        let mut saw_float = false;
        let mut saw_str = false;
        for r in rows {
            match r.get(ci) {
                None | Some(serde_json::Value::Null) => {}
                Some(serde_json::Value::Number(num)) => {
                    if num.is_i64() {
                        saw_int = true;
                    } else {
                        saw_float = true;
                    }
                }
                Some(serde_json::Value::String(_)) => saw_str = true,
                _ => return None,
            }
        }
        if saw_str && (saw_int || saw_float) {
            return None;
        }
        let col = if saw_str {
            let mut dict: Vec<Arc<str>> = Vec::new();
            let mut map: HashMap<String, u32> = HashMap::new();
            let mut codes = Vec::with_capacity(n);
            for r in rows {
                match r.get(ci) {
                    Some(serde_json::Value::String(s)) => {
                        if let Some(&c) = map.get(s) {
                            codes.push(c);
                        } else {
                            let c = dict.len() as u32;
                            dict.push(Arc::from(s.as_str()));
                            map.insert(s.clone(), c);
                            codes.push(c);
                        }
                    }
                    _ => codes.push(NULL_TEXT_CODE),
                }
            }
            Col::Text(codes, dict)
        } else if saw_float {
            let mut vals = Vec::with_capacity(n);
            let mut nulls = Vec::with_capacity(n);
            let mut any_null = false;
            for r in rows {
                match r.get(ci).and_then(|v| v.as_f64()) {
                    Some(f) => {
                        vals.push(f);
                        nulls.push(false);
                    }
                    None => {
                        vals.push(0.0);
                        nulls.push(true);
                        any_null = true;
                    }
                }
            }
            if !any_null {
                nulls.clear();
            }
            Col::Float(vals, nulls)
        } else {
            let mut vals = Vec::with_capacity(n);
            let mut nulls = Vec::with_capacity(n);
            let mut any_null = false;
            for r in rows {
                match r.get(ci).and_then(|v| v.as_i64()) {
                    Some(v) => {
                        vals.push(v);
                        nulls.push(false);
                    }
                    None => {
                        vals.push(0);
                        nulls.push(true);
                        any_null = true;
                    }
                }
            }
            if !any_null {
                nulls.clear();
            }
            Col::Int(Ints::I64(vals), nulls)
        };
        decoded.push((cname.clone(), col));
    }
    let mut tc = TableColumns::empty_with_len(n, col_names.to_vec());
    tc.insert_decoded_columns(n, decoded);
    Some(tc)
}

fn exec_query_to_table_columns(
    query: &SqlQuery,
    rename_cols: Option<&[String]>,
    amorphic: &AmorphicTableStorage,
    cte_rels: &HashMap<String, ColRel>,
) -> Option<TableColumns> {
    // Fast single-table path via `columnar_exec` if applicable
    if query.ctes.is_empty()
        && query.joins.is_empty()
        && query.set_op.is_some() == false
        && !query.distinct
        && query.as_of_timestamp.is_none()
        && let Some(tbl) = query.from.as_ref().and_then(|f| f.table_name())
        && !cte_rels.contains_key(&tbl.to_ascii_lowercase())
        && !expr_opt_has_subquery(query.where_clause.as_ref())
        && !expr_opt_has_subquery(query.having.as_ref())
    {
        if let Some(rel) = load_rel(tbl, amorphic, cte_rels) {
            if let ColRel::Disk(dt) = &rel
                && let Some(tc) =
                    crate::columnar_exec::execute_segmented_to_table_columns(query, rename_cols, dt)
            {
                return Some(tc);
            }
            let res_opt = match &rel {
                ColRel::Disk(dt) => crate::columnar_exec::execute_segmented(query, dt),
                ColRel::Mem(tc) => crate::columnar_exec::execute(query, tc),
                ColRel::PreFilteredSegs(_) => None,
            };
            if let Some(res) = res_opt {
                let cols = match rename_cols {
                    Some(rc) if rc.len() == res.columns.len() => rc.to_vec(),
                    _ => res.columns,
                };
                return rows_to_table_columns(&cols, &res.rows);
            }
        }
    }

    // Fast zero-JSON `LEFT OUTER JOIN` grouped count -> `TableColumns` (`Q13` derived subquery)
    if query.ctes.is_empty()
        && query.joins.len() == 1
        && query.joins[0].join_type == JoinType::Left
        && query.set_op.is_none()
        && !query.distinct
    {
        if let Some(tc) = exec_left_outer_grouped_to_tc(query, rename_cols, amorphic, cte_rels) {
            return Some(tc);
        }
    }

    let (cols, rows) = exec_core_query(query, amorphic, cte_rels)?;
    let final_cols = match rename_cols {
        Some(rc) if rc.len() == cols.len() => rc.to_vec(),
        _ => cols,
    };
    rows_to_table_columns(&final_cols, &rows)
}

fn expr_opt_has_subquery(e: Option<&Expression>) -> bool {
    e.is_some_and(expr_has_subquery)
}

fn expr_has_subquery(e: &Expression) -> bool {
    match e {
        Expression::Subquery(_) | Expression::Exists(_) => true,
        Expression::Binary { left, right, .. } => {
            expr_has_subquery(left) || expr_has_subquery(right)
        }
        Expression::Unary { expr: x, .. }
        | Expression::IsNull { expr: x, .. }
        | Expression::Like { expr: x, .. }
        | Expression::Cast { expr: x, .. } => expr_has_subquery(x),
        Expression::Function { args, .. } => args.iter().any(expr_has_subquery),
        Expression::Case {
            operand,
            when_clauses,
            else_clause,
        } => {
            operand.as_deref().is_some_and(expr_has_subquery)
                || when_clauses
                    .iter()
                    .any(|(w, t)| expr_has_subquery(w) || expr_has_subquery(t))
                || else_clause.as_deref().is_some_and(expr_has_subquery)
        }
        Expression::In { expr: x, list, .. } => {
            expr_has_subquery(x) || list.iter().any(expr_has_subquery)
        }
        Expression::Between {
            expr: x, low, high, ..
        } => expr_has_subquery(x) || expr_has_subquery(low) || expr_has_subquery(high),
        _ => false,
    }
}

fn ast_query_to_sql_query(q: &AstQuery) -> Option<SqlQuery> {
    let src = q.source.as_ref()?;
    let columns: Vec<SqlColumn> = q
        .columns
        .iter()
        .map(|cn| {
            if cn == "*" {
                SqlColumn {
                    expr: Expression::Wildcard,
                    alias: None,
                }
            } else if let Some(dexpr) = q.derived_columns.get(cn) {
                SqlColumn {
                    expr: dexpr.clone(),
                    alias: Some(cn.clone()),
                }
            } else {
                SqlColumn {
                    expr: Expression::Column(cn.clone()),
                    alias: None,
                }
            }
        })
        .collect();
    let mut ctes = Vec::with_capacity(q.ctes.len());
    for c in &q.ctes {
        ctes.push(joule_db_query::sql::SqlCTE {
            name: c.name.clone(),
            columns: c.columns.clone(),
            query: Box::new(ast_query_to_sql_query(&c.query)?),
            recursive: c.recursive,
        });
    }
    let joins: Vec<SqlJoin> = q
        .joins
        .iter()
        .map(|j| SqlJoin {
            join_type: j.join_type,
            table: j.table.clone(),
            alias: j.alias.clone(),
            condition: j.condition.clone(),
            using_columns: j.using_columns.clone(),
            source_subquery: None,
            lateral: false,
        })
        .collect();
    Some(SqlQuery {
        ctes,
        distinct: q.distinct,
        columns,
        from: Some(SqlFrom {
            source: FromSource::Table(src.clone()),
            alias: q.source_alias.clone(),
            lateral: false,
        }),
        joins,
        where_clause: q.filter.clone(),
        group_by: q.group_by.clone(),
        having: q.having.clone(),
        order_by: q.order_by.clone(),
        limit: q.limit,
        offset: q.offset,
        set_op: None,
        as_of_timestamp: None,
    })
}

fn expr_has_any_agg(e: &Expression) -> bool {
    match e {
        Expression::Function { name, args } => {
            let up = name.to_ascii_uppercase();
            if matches!(
                up.as_str(),
                "COUNT" | "SUM" | "AVG" | "MIN" | "MAX" | "COUNT_DISTINCT"
            ) {
                return true;
            }
            args.iter().any(expr_has_any_agg)
        }
        Expression::Binary { left, right, .. } => expr_has_any_agg(left) || expr_has_any_agg(right),
        Expression::Unary { expr: x, .. } | Expression::Cast { expr: x, .. } => expr_has_any_agg(x),
        Expression::Case {
            operand,
            when_clauses,
            else_clause,
        } => {
            operand.as_deref().is_some_and(expr_has_any_agg)
                || when_clauses
                    .iter()
                    .any(|(w, t)| expr_has_any_agg(w) || expr_has_any_agg(t))
                || else_clause.as_deref().is_some_and(expr_has_any_agg)
        }
        _ => false,
    }
}

fn subst_derived_expr(
    e: &Expression,
    sub_alias: Option<&str>,
    map: &HashMap<String, Expression>,
) -> Expression {
    match e {
        Expression::Column(c) => {
            if let Some((t, bare)) = c.rsplit_once('.') {
                if sub_alias.is_some_and(|a| a.eq_ignore_ascii_case(t))
                    && let Some(rep) = map.get(&bare.to_ascii_lowercase())
                {
                    return rep.clone();
                }
            }
            map.get(&c.to_ascii_lowercase())
                .cloned()
                .unwrap_or_else(|| e.clone())
        }
        Expression::QualifiedColumn { table, column } => {
            if sub_alias.is_some_and(|a| a.eq_ignore_ascii_case(table))
                && let Some(rep) = map.get(&column.to_ascii_lowercase())
            {
                return rep.clone();
            }
            e.clone()
        }
        Expression::Binary { left, op, right } => Expression::Binary {
            left: Box::new(subst_derived_expr(left, sub_alias, map)),
            op: *op,
            right: Box::new(subst_derived_expr(right, sub_alias, map)),
        },
        Expression::Unary { op, expr: inner } => Expression::Unary {
            op: *op,
            expr: Box::new(subst_derived_expr(inner, sub_alias, map)),
        },
        Expression::Function { name, args } => Expression::Function {
            name: name.clone(),
            args: args
                .iter()
                .map(|a| subst_derived_expr(a, sub_alias, map))
                .collect(),
        },
        Expression::Case {
            operand,
            when_clauses,
            else_clause,
        } => Expression::Case {
            operand: operand
                .as_ref()
                .map(|o| Box::new(subst_derived_expr(o, sub_alias, map))),
            when_clauses: when_clauses
                .iter()
                .map(|(w, t)| {
                    (
                        subst_derived_expr(w, sub_alias, map),
                        subst_derived_expr(t, sub_alias, map),
                    )
                })
                .collect(),
            else_clause: else_clause
                .as_ref()
                .map(|el| Box::new(subst_derived_expr(el, sub_alias, map))),
        },
        Expression::In {
            expr: inner,
            list,
            negated,
        } => Expression::In {
            expr: Box::new(subst_derived_expr(inner, sub_alias, map)),
            list: list
                .iter()
                .map(|x| subst_derived_expr(x, sub_alias, map))
                .collect(),
            negated: *negated,
        },
        Expression::Between {
            expr: inner,
            low,
            high,
            negated,
        } => Expression::Between {
            expr: Box::new(subst_derived_expr(inner, sub_alias, map)),
            low: Box::new(subst_derived_expr(low, sub_alias, map)),
            high: Box::new(subst_derived_expr(high, sub_alias, map)),
            negated: *negated,
        },
        Expression::IsNull {
            expr: inner,
            negated,
        } => Expression::IsNull {
            expr: Box::new(subst_derived_expr(inner, sub_alias, map)),
            negated: *negated,
        },
        Expression::Like {
            expr: inner,
            pattern,
            negated,
            case_insensitive,
        } => Expression::Like {
            expr: Box::new(subst_derived_expr(inner, sub_alias, map)),
            pattern: pattern.clone(),
            negated: *negated,
            case_insensitive: *case_insensitive,
        },
        Expression::Cast {
            expr: inner,
            target_type,
        } => Expression::Cast {
            expr: Box::new(subst_derived_expr(inner, sub_alias, map)),
            target_type: target_type.clone(),
        },
        other => other.clone(),
    }
}

fn flatten_derived_subquery(query: &SqlQuery) -> Option<SqlQuery> {
    let from = query.from.as_ref()?;
    let FromSource::Subquery(sub) = &from.source else {
        return None;
    };
    if !query.joins.is_empty()
        || !sub.ctes.is_empty()
        || !sub.group_by.is_empty()
        || sub.having.is_some()
        || !sub.order_by.is_empty()
        || sub.limit.is_some()
        || sub.offset.is_some()
        || sub.distinct
        || sub.set_op.is_some()
        || sub.columns.iter().any(|c| {
            expr_has_any_agg(&c.expr)
                || matches!(
                    c.expr,
                    Expression::Wildcard | Expression::QualifiedWildcard(_)
                )
        })
    {
        return None;
    }

    let mut map: HashMap<String, Expression> = HashMap::with_capacity(sub.columns.len());
    for sc in &sub.columns {
        let out_name = sc.alias.clone().or_else(|| match &sc.expr {
            Expression::Column(c) => Some(c.clone()),
            Expression::QualifiedColumn { column, .. } => Some(column.clone()),
            _ => None,
        })?;
        map.insert(out_name.to_ascii_lowercase(), sc.expr.clone());
    }
    let sub_alias = from.alias.as_deref();

    let new_cols: Vec<SqlColumn> = query
        .columns
        .iter()
        .map(|sc| {
            let default_alias = sc.alias.clone().or_else(|| match &sc.expr {
                Expression::Column(c) => Some(c.clone()),
                Expression::QualifiedColumn { column, .. } => Some(column.clone()),
                _ => None,
            });
            SqlColumn {
                expr: subst_derived_expr(&sc.expr, sub_alias, &map),
                alias: default_alias,
            }
        })
        .collect();

    let outer_w = query
        .where_clause
        .as_ref()
        .map(|w| subst_derived_expr(w, sub_alias, &map));
    let merged_where = match (sub.where_clause.clone(), outer_w) {
        (Some(a), Some(b)) => Some(Expression::and(a, b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };

    let new_group_by: Vec<Expression> = query
        .group_by
        .iter()
        .map(|g| subst_derived_expr(g, sub_alias, &map))
        .collect();
    let new_having = query
        .having
        .as_ref()
        .map(|h| subst_derived_expr(h, sub_alias, &map));
    let new_order_by: Vec<OrderBy> = query
        .order_by
        .iter()
        .map(|ob| OrderBy {
            expr: subst_derived_expr(&ob.expr, sub_alias, &map),
            descending: ob.descending,
            nulls_first: ob.nulls_first,
        })
        .collect();

    Some(SqlQuery {
        ctes: Vec::new(),
        distinct: query.distinct,
        columns: new_cols,
        from: sub.from.clone(),
        joins: sub.joins.clone(),
        where_clause: merged_where,
        group_by: new_group_by,
        having: new_having,
        order_by: new_order_by,
        limit: query.limit,
        offset: query.offset,
        set_op: None,
        as_of_timestamp: None,
    })
}

#[derive(Clone)]
struct RelEntry {
    alias: String,
    table: String,
    rel: ColRel,
}

impl RelEntry {
    fn matches_qualifier(&self, q: &str) -> bool {
        self.alias.eq_ignore_ascii_case(q)
            || (self.alias.eq_ignore_ascii_case(&self.table) && self.table.eq_ignore_ascii_case(q))
    }
}

fn resolve_rel_col(rels: &[RelEntry], expr: &Expression) -> Option<(usize, String)> {
    match expr {
        Expression::QualifiedColumn { table, column } => {
            let mut found = None;
            for (ri, r) in rels.iter().enumerate() {
                if r.matches_qualifier(table)
                    && let Some(real_c) = r.rel.resolve_col_name(column)
                {
                    if found.is_some() {
                        return None;
                    }
                    found = Some((ri, real_c));
                }
            }
            found
        }
        Expression::Column(name) => {
            if let Some((t, c)) = name.rsplit_once('.') {
                return resolve_rel_col(
                    rels,
                    &Expression::QualifiedColumn {
                        table: t.to_string(),
                        column: c.to_string(),
                    },
                );
            }
            let mut found = None;
            for (ri, r) in rels.iter().enumerate() {
                if let Some(real_c) = r.rel.resolve_col_name(name) {
                    if found.is_some() {
                        return None;
                    }
                    found = Some((ri, real_c));
                }
            }
            found
        }
        _ => None,
    }
}

fn expr_referenced_rels(expr: &Expression, rels: &[RelEntry], out: &mut HashSet<usize>) -> bool {
    match expr {
        Expression::Literal(_) => true,
        Expression::Column(_) | Expression::QualifiedColumn { .. } => {
            if let Some((ri, _)) = resolve_rel_col(rels, expr) {
                out.insert(ri);
                true
            } else {
                false
            }
        }
        Expression::Binary { left, right, .. } => {
            expr_referenced_rels(left, rels, out) && expr_referenced_rels(right, rels, out)
        }
        Expression::Unary { expr: x, .. }
        | Expression::IsNull { expr: x, .. }
        | Expression::Like { expr: x, .. }
        | Expression::Cast { expr: x, .. } => expr_referenced_rels(x, rels, out),
        Expression::Function { args, .. } => {
            args.iter().all(|a| expr_referenced_rels(a, rels, out))
        }
        Expression::Case {
            operand,
            when_clauses,
            else_clause,
        } => {
            operand
                .as_deref()
                .is_none_or(|o| expr_referenced_rels(o, rels, out))
                && when_clauses.iter().all(|(w, t)| {
                    expr_referenced_rels(w, rels, out) && expr_referenced_rels(t, rels, out)
                })
                && else_clause
                    .as_deref()
                    .is_none_or(|el| expr_referenced_rels(el, rels, out))
        }
        Expression::In { expr: x, list, .. } => {
            expr_referenced_rels(x, rels, out)
                && list.iter().all(|i| expr_referenced_rels(i, rels, out))
        }
        Expression::Between {
            expr: x, low, high, ..
        } => {
            expr_referenced_rels(x, rels, out)
                && expr_referenced_rels(low, rels, out)
                && expr_referenced_rels(high, rels, out)
        }
        _ => false,
    }
}

fn split_and_owned(e: &Expression, out: &mut Vec<Expression>) {
    if let Expression::Binary {
        left,
        op: Operator::And,
        right,
    } = e
    {
        split_and_owned(left, out);
        split_and_owned(right, out);
    } else {
        out.push(e.clone());
    }
}

fn split_or_ref<'a>(e: &'a Expression, out: &mut Vec<&'a Expression>) {
    if let Expression::Binary {
        left,
        op: Operator::Or,
        right,
    } = e
    {
        split_or_ref(left, out);
        split_or_ref(right, out);
    } else {
        out.push(e);
    }
}

fn combine_and(preds: Vec<Expression>) -> Option<Expression> {
    preds.into_iter().reduce(Expression::and)
}

fn combine_or(preds: Vec<Expression>) -> Option<Expression> {
    preds.into_iter().reduce(Expression::or)
}

/// Factor common conjuncts out of top-level `OR` branches AND extract per-relation
/// bounding union filters (`(A1 AND B1) OR (A2 AND B2)` => `A1 OR A2` on rel A, `B1 OR B2` on rel B).
fn extract_or_bounding_filters(
    or_expr: &Expression,
    rels: &[RelEntry],
) -> Vec<(usize, Expression)> {
    let mut branches = Vec::new();
    split_or_ref(or_expr, &mut branches);
    if branches.len() < 2 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for ri in 0..rels.len() {
        let mut rel_branch_exprs = Vec::with_capacity(branches.len());
        let mut all_branches_constrain_ri = true;
        for b in &branches {
            let mut conjs = Vec::new();
            split_and_owned(b, &mut conjs);
            let mut ri_conjs = Vec::new();
            for c in conjs {
                let mut touched = HashSet::new();
                if expr_referenced_rels(&c, rels, &mut touched)
                    && touched.len() == 1
                    && touched.contains(&ri)
                {
                    ri_conjs.push(c);
                }
            }
            if let Some(combined) = combine_and(ri_conjs) {
                rel_branch_exprs.push(combined);
            } else {
                all_branches_constrain_ri = false;
                break;
            }
        }
        if all_branches_constrain_ri && let Some(or_bound) = combine_or(rel_branch_exprs) {
            out.push((ri, or_bound));
        }
    }
    out
}

fn collect_single_rel_cols(e: &Expression, rel: &ColRel, out: &mut HashSet<String>) {
    match e {
        Expression::Column(c) => {
            let bare = c.rsplit_once('.').map_or(c.as_str(), |(_, b)| b);
            if let Some(rc) = rel.resolve_col_name(bare) {
                out.insert(rc);
            }
        }
        Expression::QualifiedColumn { column, .. } => {
            if let Some(rc) = rel.resolve_col_name(column) {
                out.insert(rc);
            }
        }
        Expression::Binary { left, right, .. } => {
            collect_single_rel_cols(left, rel, out);
            collect_single_rel_cols(right, rel, out);
        }
        Expression::Unary { expr: x, .. }
        | Expression::IsNull { expr: x, .. }
        | Expression::Like { expr: x, .. }
        | Expression::Cast { expr: x, .. } => collect_single_rel_cols(x, rel, out),
        Expression::Function { args, .. } => {
            for a in args {
                collect_single_rel_cols(a, rel, out);
            }
        }
        Expression::Case {
            operand,
            when_clauses,
            else_clause,
        } => {
            if let Some(o) = operand {
                collect_single_rel_cols(o, rel, out);
            }
            for (w, t) in when_clauses {
                collect_single_rel_cols(w, rel, out);
                collect_single_rel_cols(t, rel, out);
            }
            if let Some(el) = else_clause {
                collect_single_rel_cols(el, rel, out);
            }
        }
        Expression::In { expr: x, list, .. } => {
            collect_single_rel_cols(x, rel, out);
            for i in list {
                collect_single_rel_cols(i, rel, out);
            }
        }
        Expression::Between {
            expr: x, low, high, ..
        } => {
            collect_single_rel_cols(x, rel, out);
            collect_single_rel_cols(low, rel, out);
            collect_single_rel_cols(high, rel, out);
        }
        _ => {}
    }
}

/// Precompiled per-segment expression over a single `TableColumns` segment (fast dictionary bitsets!).
enum SegExpr {
    LitNull,
    LitBool(bool),
    LitInt(i64),
    LitFloat(f64),
    LitStr(String),
    Col(usize),
    Neg(Box<SegExpr>),
    Not(Box<SegExpr>),
    IsNull(Box<SegExpr>, bool),
    Arith(Box<SegExpr>, Operator, Box<SegExpr>),
    Cmp(Box<SegExpr>, Operator, Box<SegExpr>),
    And(Box<SegExpr>, Box<SegExpr>),
    Or(Box<SegExpr>, Box<SegExpr>),
    Between {
        expr: Box<SegExpr>,
        low: Box<SegExpr>,
        high: Box<SegExpr>,
        negated: bool,
    },
    InList {
        expr: Box<SegExpr>,
        list: Vec<SegExpr>,
        negated: bool,
    },
    Like {
        expr: Box<SegExpr>,
        pat: LikePattern,
        negated: bool,
    },
    /// O(1) per-row dictionary bitset for any single-column `Text` predicate (`=`, `<`, `IN`, `LIKE`, `SUBSTRING IN`)!
    DictBitset {
        col_idx: usize,
        mask: Vec<bool>,
    },
    /// Pre-indexed `i32` ISO-date dictionary comparison (`l_receiptdate > l_commitdate` in `Q04`, `Q12`, `Q21`),
    /// turning per-row string `memcmp` into two `i32` array loads!
    ColTextIsoCmp {
        left_col: usize,
        op: Operator,
        right_col: usize,
        left_keys: Vec<i32>,
        right_keys: Vec<i32>,
    },
    Substr {
        expr: Box<SegExpr>,
        start_1based: usize,
        len: Option<usize>,
    },
    ExtractYear(Box<SegExpr>),
    ExtractMonth(Box<SegExpr>),
    ExtractDay(Box<SegExpr>),
}

fn parse_iso_ymd_fast(s: &str) -> Option<(i32, u32, u32)> {
    let b = s.as_bytes();
    if b.len() < 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let d = |c: u8| -> Option<i32> {
        if c.is_ascii_digit() {
            Some((c - b'0') as i32)
        } else {
            None
        }
    };
    let y = d(b[0])? * 1000 + d(b[1])? * 100 + d(b[2])? * 10 + d(b[3])?;
    let m = (d(b[5])? * 10 + d(b[6])?) as u32;
    let day = (d(b[8])? * 10 + d(b[9])?) as u32;
    Some((y, m, day))
}

fn epoch_secs_to_ymd(secs: i64) -> (i32, u32, u32) {
    let days = secs.div_euclid(86_400);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year as i32, m as u32, d as u32)
}

fn epoch_secs_to_iso10(secs: i64) -> String {
    let (y, m, d) = epoch_secs_to_ymd(secs);
    format!("{y:04}-{m:02}-{d:02}")
}

#[inline]
fn cmp_bvals(a: BVal<'_>, b: BVal<'_>) -> Option<Ordering> {
    match (a, b) {
        (BVal::Null, _) | (_, BVal::Null) => None,
        (BVal::Int(x), BVal::Int(y)) => Some(x.cmp(&y)),
        (BVal::Float(x), BVal::Float(y)) => x.partial_cmp(&y),
        (BVal::Int(x), BVal::Float(y)) => (x as f64).partial_cmp(&y),
        (BVal::Float(x), BVal::Int(y)) => x.partial_cmp(&(y as f64)),
        (BVal::Int(x), BVal::Str(y)) => {
            y.trim()
                .parse::<i64>()
                .ok()
                .map(|yi| x.cmp(&yi))
                .or_else(|| {
                    y.trim()
                        .parse::<f64>()
                        .ok()
                        .and_then(|yf| (x as f64).partial_cmp(&yf))
                })
        }
        (BVal::Str(x), BVal::Int(y)) => {
            x.trim()
                .parse::<i64>()
                .ok()
                .map(|xi| xi.cmp(&y))
                .or_else(|| {
                    x.trim()
                        .parse::<f64>()
                        .ok()
                        .and_then(|xf| xf.partial_cmp(&(y as f64)))
                })
        }
        (BVal::Float(x), BVal::Str(y)) => y
            .trim()
            .parse::<f64>()
            .ok()
            .and_then(|yf| x.partial_cmp(&yf)),
        (BVal::Str(x), BVal::Float(y)) => x
            .trim()
            .parse::<f64>()
            .ok()
            .and_then(|xf| xf.partial_cmp(&y)),
        (BVal::Str(x), BVal::Str(y)) => {
            if x.len() >= 10
                && y.len() == 10
                && x.as_bytes().get(4) == Some(&b'-')
                && y.as_bytes().get(4) == Some(&b'-')
            {
                Some(x[..10].cmp(y))
            } else if y.len() >= 10
                && x.len() == 10
                && x.as_bytes().get(4) == Some(&b'-')
                && y.as_bytes().get(4) == Some(&b'-')
            {
                Some(x.cmp(&y[..10]))
            } else {
                Some(x.cmp(y))
            }
        }
        (BVal::Bool(x), BVal::Bool(y)) => Some(x.cmp(&y)),
        _ => None,
    }
}

#[inline]
fn ord_matches(ord: Ordering, op: Operator) -> bool {
    match op {
        Operator::Eq => ord == Ordering::Equal,
        Operator::Ne => ord != Ordering::Equal,
        Operator::Lt => ord == Ordering::Less,
        Operator::Le => ord != Ordering::Greater,
        Operator::Gt => ord == Ordering::Greater,
        Operator::Ge => ord != Ordering::Less,
        _ => false,
    }
}

#[inline]
fn eval_float_cmp(lhs: f64, op: Operator, rhs: f64) -> bool {
    if op == Operator::Eq {
        (lhs - rhs).abs() <= 1e-9 * lhs.abs().max(rhs.abs()).max(1.0)
    } else if op == Operator::Ne {
        (lhs - rhs).abs() > 1e-9 * lhs.abs().max(rhs.abs()).max(1.0)
    } else {
        lhs.partial_cmp(&rhs).is_some_and(|o| ord_matches(o, op))
    }
}

fn substr_ascii<'a>(s: &'a str, start_1based: usize, len: Option<usize>) -> &'a str {
    let idx0 = start_1based.saturating_sub(1);
    if s.is_ascii() {
        if idx0 >= s.len() {
            return "";
        }
        let end = match len {
            Some(l) => idx0.saturating_add(l).min(s.len()),
            None => s.len(),
        };
        &s[idx0..end]
    } else {
        let mut chars = s.char_indices();
        let Some((b_start, _)) = chars.nth(idx0) else {
            return "";
        };
        match len {
            None => &s[b_start..],
            Some(0) => "",
            Some(l) => {
                let b_end = chars.nth(l - 1).map_or(s.len(), |(bi, _)| bi);
                &s[b_start..b_end]
            }
        }
    }
}

fn compile_seg_expr(expr: &Expression, cols: &[(&str, &Col)]) -> Option<SegExpr> {
    let find_col = |name: &str| -> Option<usize> {
        let bare = name.rsplit_once('.').map_or(name, |(_, b)| b);
        cols.iter()
            .position(|(cn, _)| cn.eq_ignore_ascii_case(bare))
    };

    // Try compiling single-column `Col::Text` predicates into an `O(1)` dictionary bitset!
    let try_dict_pred = |col_idx: usize, test_fn: &dyn Fn(&str) -> bool| -> Option<SegExpr> {
        if let Col::Text(_, dict) = cols[col_idx].1 {
            let mask: Vec<bool> = dict.iter().map(|s| test_fn(s.as_ref())).collect();
            return Some(SegExpr::DictBitset { col_idx, mask });
        }
        None
    };

    match expr {
        Expression::Literal(v) => match v {
            AstValue::Null => Some(SegExpr::LitNull),
            AstValue::Bool(b) => Some(SegExpr::LitBool(*b)),
            AstValue::Int(i) => Some(SegExpr::LitInt(*i)),
            AstValue::Float(f) => Some(SegExpr::LitFloat(*f)),
            AstValue::String(s) => Some(SegExpr::LitStr(s.clone())),
            AstValue::Timestamp(ts) => Some(SegExpr::LitStr(epoch_secs_to_iso10(*ts))),
            _ => None,
        },
        Expression::Column(c) => Some(SegExpr::Col(find_col(c)?)),
        Expression::QualifiedColumn { column, .. } => Some(SegExpr::Col(find_col(column)?)),
        Expression::Cast {
            expr: inner,
            target_type,
        } => {
            let tt = target_type.to_ascii_uppercase();
            let sub = compile_seg_expr(inner, cols)?;
            if tt == "DATE" {
                match sub {
                    SegExpr::LitStr(s) => {
                        let iso = if s.len() >= 10 {
                            s[..10].to_string()
                        } else {
                            s
                        };
                        Some(SegExpr::LitStr(iso))
                    }
                    _ => None,
                }
            } else if tt.contains("INT") {
                match sub {
                    SegExpr::LitInt(i) => Some(SegExpr::LitInt(i)),
                    SegExpr::LitFloat(f) => Some(SegExpr::LitInt(f as i64)),
                    SegExpr::LitStr(s) => s.trim().parse::<i64>().ok().map(SegExpr::LitInt),
                    _ => None,
                }
            } else if tt.contains("FLOAT")
                || tt.contains("DOUBLE")
                || tt.contains("DECIMAL")
                || tt.contains("NUMERIC")
                || tt.contains("REAL")
            {
                match sub {
                    SegExpr::LitFloat(f) => Some(SegExpr::LitFloat(f)),
                    SegExpr::LitInt(i) => Some(SegExpr::LitFloat(i as f64)),
                    SegExpr::LitStr(s) => s.trim().parse::<f64>().ok().map(SegExpr::LitFloat),
                    _ => None,
                }
            } else {
                None
            }
        }
        Expression::Unary { op, expr: inner } => {
            let sub = compile_seg_expr(inner, cols)?;
            match op {
                UnaryOperator::Neg => match sub {
                    SegExpr::LitInt(i) => Some(SegExpr::LitInt(-i)),
                    SegExpr::LitFloat(f) => Some(SegExpr::LitFloat(-f)),
                    other => Some(SegExpr::Neg(Box::new(other))),
                },
                UnaryOperator::Not => Some(SegExpr::Not(Box::new(sub))),
                _ => None,
            }
        }
        Expression::IsNull {
            expr: inner,
            negated,
        } => Some(SegExpr::IsNull(
            Box::new(compile_seg_expr(inner, cols)?),
            *negated,
        )),
        Expression::Like {
            expr: inner,
            pattern,
            negated,
            case_insensitive,
        } => {
            let pat = LikePattern::new(pattern, *case_insensitive);
            let sub = compile_seg_expr(inner, cols)?;
            if let SegExpr::Col(ci) = &sub
                && let Some(db) = try_dict_pred(*ci, &|s| pat.matches(s) != *negated)
            {
                return Some(db);
            }
            Some(SegExpr::Like {
                expr: Box::new(sub),
                pat,
                negated: *negated,
            })
        }
        Expression::Between {
            expr: inner,
            low,
            high,
            negated,
        } => {
            let sub = compile_seg_expr(inner, cols)?;
            let lo = compile_seg_expr(low, cols)?;
            let hi = compile_seg_expr(high, cols)?;
            if let (SegExpr::Col(ci), SegExpr::LitStr(ls), SegExpr::LitStr(hs)) = (&sub, &lo, &hi)
                && let Some(db) = try_dict_pred(*ci, &|s| {
                    let sc = if s.len() >= 10 && ls.len() == 10 {
                        &s[..10]
                    } else {
                        s
                    };
                    let inside = sc >= ls.as_str() && sc <= hs.as_str();
                    inside != *negated
                })
            {
                return Some(db);
            }
            Some(SegExpr::Between {
                expr: Box::new(sub),
                low: Box::new(lo),
                high: Box::new(hi),
                negated: *negated,
            })
        }
        Expression::In {
            expr: inner,
            list,
            negated,
        } => {
            let sub = compile_seg_expr(inner, cols)?;
            let mut clist = Vec::with_capacity(list.len());
            let mut str_set: Option<HashSet<String>> = Some(HashSet::new());
            for item in list {
                let ci = compile_seg_expr(item, cols)?;
                if let SegExpr::LitStr(s) = &ci {
                    if let Some(ss) = &mut str_set {
                        ss.insert(s.clone());
                    }
                } else {
                    str_set = None;
                }
                clist.push(ci);
            }
            if let Some(ss) = str_set {
                match &sub {
                    SegExpr::Col(ci) => {
                        if let Some(db) = try_dict_pred(*ci, &|s| ss.contains(s) != *negated) {
                            return Some(db);
                        }
                    }
                    SegExpr::Substr {
                        expr: inner_col,
                        start_1based,
                        len,
                    } => {
                        if let SegExpr::Col(ci) = inner_col.as_ref() {
                            let st = *start_1based;
                            let ln = *len;
                            if let Some(db) = try_dict_pred(*ci, &|s| {
                                ss.contains(substr_ascii(s, st, ln)) != *negated
                            }) {
                                return Some(db);
                            }
                        }
                    }
                    _ => {}
                }
            }
            Some(SegExpr::InList {
                expr: Box::new(sub),
                list: clist,
                negated: *negated,
            })
        }
        Expression::Function { name, args } => {
            let up = name.to_ascii_uppercase();
            match up.as_str() {
                "SUBSTRING" | "SUBSTR" if args.len() == 2 || args.len() == 3 => {
                    let inner = compile_seg_expr(&args[0], cols)?;
                    let SegExpr::LitInt(st) = compile_seg_expr(&args[1], cols)? else {
                        return None;
                    };
                    let len = if args.len() == 3 {
                        let SegExpr::LitInt(l) = compile_seg_expr(&args[2], cols)? else {
                            return None;
                        };
                        Some(l.max(0) as usize)
                    } else {
                        None
                    };
                    Some(SegExpr::Substr {
                        expr: Box::new(inner),
                        start_1based: st.max(1) as usize,
                        len,
                    })
                }
                "EXTRACT" | "DATE_PART" if args.len() == 2 => {
                    let SegExpr::LitStr(part) = compile_seg_expr(&args[0], cols)? else {
                        return None;
                    };
                    let inner = compile_seg_expr(&args[1], cols)?;
                    match part.to_ascii_uppercase().as_str() {
                        "YEAR" => Some(SegExpr::ExtractYear(Box::new(inner))),
                        "MONTH" => Some(SegExpr::ExtractMonth(Box::new(inner))),
                        "DAY" => Some(SegExpr::ExtractDay(Box::new(inner))),
                        _ => None,
                    }
                }
                _ => None,
            }
        }
        Expression::Binary { left, op, right } => {
            let l = compile_seg_expr(left, cols)?;
            let r = compile_seg_expr(right, cols)?;
            match op {
                Operator::And => Some(SegExpr::And(Box::new(l), Box::new(r))),
                Operator::Or => Some(SegExpr::Or(Box::new(l), Box::new(r))),
                Operator::Add | Operator::Sub | Operator::Mul | Operator::Div => {
                    // Constant folding
                    match (&l, op, &r) {
                        (SegExpr::LitInt(a), Operator::Add, SegExpr::LitInt(b)) => {
                            Some(SegExpr::LitInt(a.saturating_add(*b)))
                        }
                        (SegExpr::LitInt(a), Operator::Sub, SegExpr::LitInt(b)) => {
                            Some(SegExpr::LitInt(a.saturating_sub(*b)))
                        }
                        (SegExpr::LitInt(a), Operator::Mul, SegExpr::LitInt(b)) => {
                            Some(SegExpr::LitInt(a.saturating_mul(*b)))
                        }
                        (SegExpr::LitFloat(a), Operator::Add, SegExpr::LitFloat(b)) => {
                            Some(SegExpr::LitFloat(a + b))
                        }
                        (SegExpr::LitFloat(a), Operator::Sub, SegExpr::LitFloat(b)) => {
                            Some(SegExpr::LitFloat(a - b))
                        }
                        (SegExpr::LitFloat(a), Operator::Mul, SegExpr::LitFloat(b)) => {
                            Some(SegExpr::LitFloat(a * b))
                        }
                        _ => Some(SegExpr::Arith(Box::new(l), *op, Box::new(r))),
                    }
                }
                Operator::Eq
                | Operator::Ne
                | Operator::Lt
                | Operator::Le
                | Operator::Gt
                | Operator::Ge => {
                    if let (SegExpr::Col(ci), SegExpr::LitStr(rs)) = (&l, &r)
                        && let Some(db) = try_dict_pred(*ci, &|s| {
                            cmp_bvals(BVal::Str(s), BVal::Str(rs.as_str()))
                                .is_some_and(|o| ord_matches(o, *op))
                        })
                    {
                        return Some(db);
                    }
                    if let (SegExpr::LitStr(ls), SegExpr::Col(ci)) = (&l, &r)
                        && let Some(db) = try_dict_pred(*ci, &|s| {
                            cmp_bvals(BVal::Str(ls.as_str()), BVal::Str(s))
                                .is_some_and(|o| ord_matches(o, *op))
                        })
                    {
                        return Some(db);
                    }
                    if let (SegExpr::Col(la), SegExpr::Col(rb)) = (&l, &r)
                        && let (Col::Text(_, da), Col::Text(_, db)) = (cols[*la].1, cols[*rb].1)
                    {
                        let pack_iso = |s: &str| -> Option<i32> {
                            if s.len() != 10 {
                                return None;
                            }
                            let (y, m, d) = parse_iso_ymd_fast(s)?;
                            Some((y << 9) | ((m as i32) << 5) | (d as i32))
                        };
                        if let (Some(ka), Some(kb)) = (
                            da.iter()
                                .map(|s| pack_iso(s.as_ref()))
                                .collect::<Option<Vec<i32>>>(),
                            db.iter()
                                .map(|s| pack_iso(s.as_ref()))
                                .collect::<Option<Vec<i32>>>(),
                        ) {
                            return Some(SegExpr::ColTextIsoCmp {
                                left_col: *la,
                                op: *op,
                                right_col: *rb,
                                left_keys: ka,
                                right_keys: kb,
                            });
                        }
                    }
                    Some(SegExpr::Cmp(Box::new(l), *op, Box::new(r)))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

impl SegExpr {
    #[inline]
    fn eval<'a>(&'a self, cols: &[(&str, &'a Col)], row: usize) -> BVal<'a> {
        match self {
            SegExpr::LitNull => BVal::Null,
            SegExpr::LitBool(b) => BVal::Bool(*b),
            SegExpr::LitInt(i) => BVal::Int(*i),
            SegExpr::LitFloat(f) => BVal::Float(*f),
            SegExpr::LitStr(s) => BVal::Str(s.as_str()),
            SegExpr::Col(ci) => read_col_bval(cols[*ci].1, row),
            SegExpr::DictBitset { col_idx, mask } => {
                if let Col::Text(codes, _) = cols[*col_idx].1 {
                    let c = codes[row];
                    if c == NULL_TEXT_CODE {
                        BVal::Bool(false)
                    } else {
                        BVal::Bool(*mask.get(c as usize).unwrap_or(&false))
                    }
                } else {
                    BVal::Bool(false)
                }
            }
            SegExpr::ColTextIsoCmp {
                left_col,
                op,
                right_col,
                left_keys,
                right_keys,
            } => {
                if let (Col::Text(ca_vec, _), Col::Text(cb_vec, _)) =
                    (cols[*left_col].1, cols[*right_col].1)
                {
                    let ca = ca_vec[row];
                    let cb = cb_vec[row];
                    if ca == NULL_TEXT_CODE || cb == NULL_TEXT_CODE {
                        BVal::Null
                    } else if let (Some(&ka), Some(&kb)) =
                        (left_keys.get(ca as usize), right_keys.get(cb as usize))
                    {
                        BVal::Bool(ord_matches(ka.cmp(&kb), *op))
                    } else {
                        BVal::Null
                    }
                } else {
                    BVal::Null
                }
            }
            SegExpr::Neg(x) => match x.eval(cols, row) {
                BVal::Int(i) => BVal::Int(i.wrapping_neg()),
                BVal::Float(f) => BVal::Float(-f),
                _ => BVal::Null,
            },
            SegExpr::Not(x) => match x.eval(cols, row) {
                BVal::Bool(b) => BVal::Bool(!b),
                _ => BVal::Null,
            },
            SegExpr::IsNull(x, neg) => {
                let is_n = matches!(x.eval(cols, row), BVal::Null);
                BVal::Bool(if *neg { !is_n } else { is_n })
            }
            SegExpr::And(a, b) => {
                let av = a.eval(cols, row);
                if matches!(av, BVal::Bool(false)) {
                    return BVal::Bool(false);
                }
                let bv = b.eval(cols, row);
                match (av, bv) {
                    (BVal::Bool(true), BVal::Bool(true)) => BVal::Bool(true),
                    (_, BVal::Bool(false)) => BVal::Bool(false),
                    _ => BVal::Null,
                }
            }
            SegExpr::Or(a, b) => {
                let av = a.eval(cols, row);
                if matches!(av, BVal::Bool(true)) {
                    return BVal::Bool(true);
                }
                let bv = b.eval(cols, row);
                match (av, bv) {
                    (_, BVal::Bool(true)) => BVal::Bool(true),
                    (BVal::Bool(false), BVal::Bool(false)) => BVal::Bool(false),
                    _ => BVal::Null,
                }
            }
            SegExpr::Arith(l, op, r) => {
                let lv = l.eval(cols, row);
                let rv = r.eval(cols, row);
                match (lv, rv) {
                    (BVal::Null, _) | (_, BVal::Null) => BVal::Null,
                    (BVal::Int(a), BVal::Int(b)) => match op {
                        Operator::Add => BVal::Int(a.wrapping_add(b)),
                        Operator::Sub => BVal::Int(a.wrapping_sub(b)),
                        Operator::Mul => BVal::Int(a.wrapping_mul(b)),
                        Operator::Div => {
                            if b == 0 {
                                BVal::Null
                            } else {
                                BVal::Float((a as f64) / (b as f64))
                            }
                        }
                        _ => BVal::Null,
                    },
                    (a, b) => {
                        let (Some(fa), Some(fb)) = (a.as_f64(), b.as_f64()) else {
                            return BVal::Null;
                        };
                        match op {
                            Operator::Add => BVal::Float(fa + fb),
                            Operator::Sub => BVal::Float(fa - fb),
                            Operator::Mul => BVal::Float(fa * fb),
                            Operator::Div => {
                                if fb == 0.0 {
                                    BVal::Null
                                } else {
                                    BVal::Float(fa / fb)
                                }
                            }
                            _ => BVal::Null,
                        }
                    }
                }
            }
            SegExpr::Cmp(l, op, r) => {
                let lv = l.eval(cols, row);
                let rv = r.eval(cols, row);
                match (lv, rv) {
                    (BVal::Float(fa), BVal::Float(fb)) => BVal::Bool(eval_float_cmp(fa, *op, fb)),
                    (BVal::Int(ia), BVal::Float(fb)) => {
                        BVal::Bool(eval_float_cmp(ia as f64, *op, fb))
                    }
                    (BVal::Float(fa), BVal::Int(ib)) => {
                        BVal::Bool(eval_float_cmp(fa, *op, ib as f64))
                    }
                    _ => match cmp_bvals(lv, rv) {
                        Some(ord) => BVal::Bool(ord_matches(ord, *op)),
                        None => BVal::Null,
                    },
                }
            }
            SegExpr::Between {
                expr,
                low,
                high,
                negated,
            } => {
                let v = expr.eval(cols, row);
                let lv = low.eval(cols, row);
                let hv = high.eval(cols, row);
                let (Some(c1), Some(c2)) = (cmp_bvals(v, lv), cmp_bvals(v, hv)) else {
                    return BVal::Null;
                };
                let inside = c1 != Ordering::Less && c2 != Ordering::Greater;
                BVal::Bool(if *negated { !inside } else { inside })
            }
            SegExpr::InList {
                expr,
                list,
                negated,
            } => {
                let v = expr.eval(cols, row);
                if matches!(v, BVal::Null) {
                    return BVal::Null;
                }
                let mut found = false;
                for item in list {
                    if cmp_bvals(v, item.eval(cols, row)) == Some(Ordering::Equal) {
                        found = true;
                        break;
                    }
                }
                BVal::Bool(if *negated { !found } else { found })
            }
            SegExpr::Like { expr, pat, negated } => match expr.eval(cols, row) {
                BVal::Str(s) => BVal::Bool(pat.matches(s) != *negated),
                _ => BVal::Null,
            },
            SegExpr::Substr {
                expr,
                start_1based,
                len,
            } => match expr.eval(cols, row) {
                BVal::Str(s) => BVal::Str(substr_ascii(s, *start_1based, *len)),
                _ => BVal::Null,
            },
            SegExpr::ExtractYear(x) => match x.eval(cols, row) {
                BVal::Str(s) => {
                    parse_iso_ymd_fast(s).map_or(BVal::Null, |(y, _, _)| BVal::Int(y as i64))
                }
                BVal::Int(ts) => BVal::Int(epoch_secs_to_ymd(ts).0 as i64),
                _ => BVal::Null,
            },
            SegExpr::ExtractMonth(x) => match x.eval(cols, row) {
                BVal::Str(s) => {
                    parse_iso_ymd_fast(s).map_or(BVal::Null, |(_, m, _)| BVal::Int(m as i64))
                }
                BVal::Int(ts) => BVal::Int(epoch_secs_to_ymd(ts).1 as i64),
                _ => BVal::Null,
            },
            SegExpr::ExtractDay(x) => match x.eval(cols, row) {
                BVal::Str(s) => {
                    parse_iso_ymd_fast(s).map_or(BVal::Null, |(_, _, d)| BVal::Int(d as i64))
                }
                BVal::Int(ts) => BVal::Int(epoch_secs_to_ymd(ts).2 as i64),
                _ => BVal::Null,
            },
        }
    }
}

/// Evaluate a list of `LocalFilter`s over a single loaded `TableColumns` segment, returning
/// matching row indices `0..tc.len` (evaluating cheap `KeyIn` / `DictBitset` filters first!).
fn filter_segment_rows(tc: &TableColumns, filters: &[LocalFilter]) -> Option<Vec<u32>> {
    filter_segment_rows_subset(tc, filters, None)
}

fn filter_segment_rows_subset(
    tc: &TableColumns,
    filters: &[LocalFilter],
    subset: Option<&[u32]>,
) -> Option<Vec<u32>> {
    let n = tc.len;
    if filters.is_empty() {
        return Some(match subset {
            Some(s) => s.to_vec(),
            None => (0..n as u32).collect(),
        });
    }
    // Zero-dispatch tight loop for single `KeyIn(DenseKeyBits)` over non-null integer slices (`60M` rows in `Q03, Q05, Q07, Q08, Q09, Q10`)!
    if filters.len() == 1
        && let LocalFilter::KeyIn {
            col,
            set: IntKeySet::Dense(dbits),
            negated,
        } = &filters[0]
        && let Some(cval) = tc
            .cols
            .get(col.as_str())
            .or_else(|| {
                tc.cols
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(col))
                    .map(|(_, v)| v)
            })
        && let Col::Int(ints, nls) = cval
        && nls.is_empty()
    {
        let lo = dbits.min_key;
        let hi = dbits.max_key;
        let words = dbits.words.as_slice();
        let neg = *negated;
        #[inline(always)]
        fn bit_ok(k: i64, lo: i64, hi: i64, words: &[u64], neg: bool) -> bool {
            let hit = if k >= lo && k <= hi {
                let b = (k - lo) as usize;
                ((words[b >> 6] >> (b & 63)) & 1) != 0
            } else {
                false
            };
            hit != neg
        }
        if let Some(sub) = subset {
            let mut out = Vec::with_capacity(sub.len());
            match ints {
                Ints::I32(sl) => {
                    for &r_u32 in sub {
                        let i = r_u32 as usize;
                        if i < n && bit_ok(sl[i] as i64, lo, hi, words, neg) {
                            out.push(r_u32);
                        }
                    }
                }
                Ints::I64(sl) => {
                    for &r_u32 in sub {
                        let i = r_u32 as usize;
                        if i < n && bit_ok(sl[i], lo, hi, words, neg) {
                            out.push(r_u32);
                        }
                    }
                }
                Ints::I16(sl) => {
                    for &r_u32 in sub {
                        let i = r_u32 as usize;
                        if i < n && bit_ok(sl[i] as i64, lo, hi, words, neg) {
                            out.push(r_u32);
                        }
                    }
                }
                Ints::I8(sl) => {
                    for &r_u32 in sub {
                        let i = r_u32 as usize;
                        if i < n && bit_ok(sl[i] as i64, lo, hi, words, neg) {
                            out.push(r_u32);
                        }
                    }
                }
            }
            return Some(out);
        } else {
            let mut out = Vec::new();
            match ints {
                Ints::I32(sl) => {
                    for (i, &v) in sl.iter().take(n).enumerate() {
                        if bit_ok(v as i64, lo, hi, words, neg) {
                            out.push(i as u32);
                        }
                    }
                }
                Ints::I64(sl) => {
                    for (i, &v) in sl.iter().take(n).enumerate() {
                        if bit_ok(v, lo, hi, words, neg) {
                            out.push(i as u32);
                        }
                    }
                }
                Ints::I16(sl) => {
                    for (i, &v) in sl.iter().take(n).enumerate() {
                        if bit_ok(v as i64, lo, hi, words, neg) {
                            out.push(i as u32);
                        }
                    }
                }
                Ints::I8(sl) => {
                    for (i, &v) in sl.iter().take(n).enumerate() {
                        if bit_ok(v as i64, lo, hi, words, neg) {
                            out.push(i as u32);
                        }
                    }
                }
            }
            return Some(out);
        }
    }
    let col_slice: Vec<(&str, &Col)> = tc.cols.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let find_ci = |cn: &str| -> Option<usize> {
        col_slice
            .iter()
            .position(|(k, _)| k.eq_ignore_ascii_case(cn))
    };

    enum CompiledLF<'a> {
        KeyIn {
            ci: usize,
            set: &'a IntKeySet,
            negated: bool,
        },
        NeqExists {
            k_ci: usize,
            n_ci: usize,
            shards: &'a [FxMap<i64, NeqSummary>],
            negated: bool,
        },
        Corr1 {
            k_ci: usize,
            lhs: SegExpr,
            op: Operator,
            map: &'a FxMap<i64, f64>,
        },
        Corr2 {
            k1_ci: usize,
            k2_ci: usize,
            lhs: SegExpr,
            op: Operator,
            map: &'a FxMap<(i64, i64), f64>,
        },
        Expr(SegExpr),
    }

    let mut compiled = Vec::with_capacity(filters.len());
    // Put `KeyIn` semi-joins FIRST so 99% of rows skip string/arithmetic filters!
    for pass in 0..2 {
        for f in filters {
            let is_key_in = matches!(f, LocalFilter::KeyIn { .. });
            if (pass == 0) != is_key_in {
                continue;
            }
            match f {
                LocalFilter::KeyIn { col, set, negated } => {
                    compiled.push(CompiledLF::KeyIn {
                        ci: find_ci(col)?,
                        set,
                        negated: *negated,
                    });
                }
                LocalFilter::NeqExists {
                    key_col,
                    neq_col,
                    shards,
                    negated,
                } => {
                    compiled.push(CompiledLF::NeqExists {
                        k_ci: find_ci(key_col)?,
                        n_ci: find_ci(neq_col)?,
                        shards: shards.as_slice(),
                        negated: *negated,
                    });
                }
                LocalFilter::CorrScalar1 {
                    key_col,
                    lhs_expr,
                    op,
                    map,
                } => {
                    compiled.push(CompiledLF::Corr1 {
                        k_ci: find_ci(key_col)?,
                        lhs: compile_seg_expr(lhs_expr, &col_slice)?,
                        op: *op,
                        map,
                    });
                }
                LocalFilter::CorrScalar2 {
                    key_col1,
                    key_col2,
                    lhs_expr,
                    op,
                    map,
                } => {
                    compiled.push(CompiledLF::Corr2 {
                        k1_ci: find_ci(key_col1)?,
                        k2_ci: find_ci(key_col2)?,
                        lhs: compile_seg_expr(lhs_expr, &col_slice)?,
                        op: *op,
                        map,
                    });
                }
                LocalFilter::Expr(e) => {
                    compiled.push(CompiledLF::Expr(compile_seg_expr(e, &col_slice)?));
                }
            }
        }
    }

    let mut eval_row_ok = |i: usize| -> bool {
        for cf in &compiled {
            let ok = match cf {
                CompiledLF::KeyIn { ci, set, negated } => {
                    match read_col_bval(col_slice[*ci].1, i) {
                        BVal::Int(k) => set.contains(k) != *negated,
                        _ => false,
                    }
                }
                CompiledLF::NeqExists {
                    k_ci,
                    n_ci,
                    shards,
                    negated,
                } => match (
                    read_col_bval(col_slice[*k_ci].1, i),
                    read_col_bval(col_slice[*n_ci].1, i),
                ) {
                    (BVal::Int(k), BVal::Int(nv)) => {
                        let sh = (((k as u64).wrapping_mul(0x517cc1b727220a95)) >> 58) as usize;
                        let exists = match shards[sh].get(&k) {
                            None => false,
                            Some(NeqSummary::Many) => true,
                            Some(NeqSummary::One(only)) => *only != nv,
                        };
                        exists != *negated
                    }
                    _ => *negated,
                },
                CompiledLF::Corr1 { k_ci, lhs, op, map } => {
                    let Some(lv) = lhs.eval(&col_slice, i).as_f64() else {
                        return false;
                    };
                    let BVal::Int(k) = read_col_bval(col_slice[*k_ci].1, i) else {
                        return false;
                    };
                    let Some(&rv) = map.get(&k) else {
                        return false;
                    };
                    eval_float_cmp(lv, *op, rv)
                }
                CompiledLF::Corr2 {
                    k1_ci,
                    k2_ci,
                    lhs,
                    op,
                    map,
                } => {
                    let Some(lv) = lhs.eval(&col_slice, i).as_f64() else {
                        return false;
                    };
                    let (BVal::Int(k1), BVal::Int(k2)) = (
                        read_col_bval(col_slice[*k1_ci].1, i),
                        read_col_bval(col_slice[*k2_ci].1, i),
                    ) else {
                        return false;
                    };
                    let Some(&rv) = map.get(&(k1, k2)) else {
                        return false;
                    };
                    eval_float_cmp(lv, *op, rv)
                }
                CompiledLF::Expr(se) => matches!(se.eval(&col_slice, i), BVal::Bool(true)),
            };
            if !ok {
                return false;
            }
        }
        true
    };

    if let Some(sub) = subset {
        let mut out = Vec::with_capacity(sub.len());
        for &r_u32 in sub {
            let i = r_u32 as usize;
            if i < n && eval_row_ok(i) {
                out.push(r_u32);
            }
        }
        Some(out)
    } else {
        let mut out = Vec::new();
        for i in 0..n {
            if eval_row_ok(i) {
                out.push(i as u32);
            }
        }
        Some(out)
    }
}

/// Compact columnar storage for a materialized/folded dimension branch (`0` `serde_json::Value`!).
struct CompactCol {
    /// `(rel_idx, canonical_col_name)`
    id: (usize, String),
    data: Col,
}

enum BranchLookup {
    /// Dense array `slots[key - min_key] = row_idx` (`u32::MAX` = absent) for unique PKs!
    DenseUnique1 {
        min_key: i64,
        max_key: i64,
        slots: Vec<u32>,
    },
    /// L3-resident single-`u64` flat linear-probing table `(key_u32) | (row_u32 << 32)` (`8 B/slot`, `u64::MAX` empty)
    /// for sparse non-negative `u32` keys (e.g. filtered `orders.o_orderkey` spanning `1..60M`).
    PackedU32Unique1 {
        mask: usize,
        shift: u32,
        slots: Vec<u64>,
    },
    /// Hash map for unique `1:1` integer keys (`row_idx`).
    HashUnique1(FxMap<i64, u32>),
    /// Hash map for `1:N` integer keys (`(start_idx, len)` into `multi_rows`).
    HashMulti1 {
        map: FxMap<i64, (u32, u32)>,
        row_ids: Vec<u32>,
    },
    /// Compact flat linear-probing composite 2-key `(u32, u32) -> row_idx` (`12 B/slot`, `u64::MAX` empty, e.g. `partsupp`).
    PackedU32Unique2 {
        mask: usize,
        shift: u32,
        keys: Vec<u64>,
        rows: Vec<u32>,
    },
    /// Composite 2-key unique hash map (`(k1, k2) -> row_idx`, fallback for wide/signed 64-bit keys).
    HashUnique2(FxMap<(i64, i64), u32>),
    /// Composite 2-key `1:N` hash map.
    HashMulti2 {
        map: FxMap<(i64, i64), (u32, u32)>,
        row_ids: Vec<u32>,
    },
}

struct BuiltBranch {
    /// Probe-table join key column name(s) (`1` or `2` integer columns on `probe_rel`).
    probe_key_cols: Vec<String>,
    num_rows: usize,
    cols: Vec<CompactCol>,
    lookup: BranchLookup,
}

impl BuiltBranch {
    fn from_rows_1key(probe_key_col: String, keys: &[i64], cols: Vec<CompactCol>) -> Self {
        let n = keys.len();
        let (lo, hi) = if n >= 200_000 {
            keys.par_chunks(65_536)
                .map(|ch| {
                    let mut c_lo = i64::MAX;
                    let mut c_hi = i64::MIN;
                    for &k in ch {
                        c_lo = c_lo.min(k);
                        c_hi = c_hi.max(k);
                    }
                    (c_lo, c_hi)
                })
                .reduce(
                    || (i64::MAX, i64::MIN),
                    |(a_lo, a_hi), (b_lo, b_hi)| (a_lo.min(b_lo), a_hi.max(b_hi)),
                )
        } else {
            let mut lo = i64::MAX;
            let mut hi = i64::MIN;
            for &k in keys {
                lo = lo.min(k);
                hi = hi.max(k);
            }
            (lo, hi)
        };
        let span = if n > 0 {
            (hi as i128) - (lo as i128)
        } else {
            -1
        };
        let mut proved_duplicate = false;
        if n > 0
            && (0..=128_000_000).contains(&span)
            && (span as usize) <= n.saturating_mul(6).max(65_536)
        {
            let span_len = (span as usize) + 1;
            if n >= 200_000 && span_len >= 500_000 {
                // Parallel 32-way atomic page initialization + scatter (`~12 ms` vs `~240 ms` single-core on `15M` `orders`!)
                let atomic_slots: Vec<std::sync::atomic::AtomicU32> = (0..span_len)
                    .into_par_iter()
                    .map(|_| std::sync::atomic::AtomicU32::new(u32::MAX))
                    .collect();
                let dup_flag = std::sync::atomic::AtomicBool::new(false);
                const KEY_CHUNK: usize = 65_536;
                keys.par_chunks(KEY_CHUNK)
                    .enumerate()
                    .for_each(|(ci, kchunk)| {
                        if dup_flag.load(std::sync::atomic::Ordering::Relaxed) {
                            return;
                        }
                        let base_ri = ci * KEY_CHUNK;
                        for (off, &k) in kchunk.iter().enumerate() {
                            let prev = atomic_slots[(k - lo) as usize].swap(
                                (base_ri + off) as u32,
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            if prev != u32::MAX {
                                dup_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                                return;
                            }
                        }
                    });
                if !dup_flag.load(std::sync::atomic::Ordering::Relaxed) {
                    let slots: Vec<u32> = atomic_slots
                        .into_iter()
                        .map(std::sync::atomic::AtomicU32::into_inner)
                        .collect();
                    return Self {
                        probe_key_cols: vec![probe_key_col],
                        num_rows: n,
                        cols,
                        lookup: BranchLookup::DenseUnique1 {
                            min_key: lo,
                            max_key: hi,
                            slots,
                        },
                    };
                }
                proved_duplicate = true;
            } else {
                let mut slots = vec![u32::MAX; span_len];
                let mut all_unique = true;
                for (ri, &k) in keys.iter().enumerate() {
                    let slot = &mut slots[(k - lo) as usize];
                    if *slot != u32::MAX {
                        all_unique = false;
                        proved_duplicate = true;
                        break;
                    }
                    *slot = ri as u32;
                }
                if all_unique {
                    return Self {
                        probe_key_cols: vec![probe_key_col],
                        num_rows: n,
                        cols,
                        lookup: BranchLookup::DenseUnique1 {
                            min_key: lo,
                            max_key: hi,
                            slots,
                        },
                    };
                }
            }
        }

        if !proved_duplicate && n > 0 && n <= 16_000_000 && lo >= 0 && hi < (u32::MAX as i64) {
            let cap = (n.saturating_mul(5) / 3 + 1).max(16).next_power_of_two();
            let shift = 64 - cap.trailing_zeros();
            let mask = cap - 1;
            if n >= 131_072 {
                // Parallel 32-way lock-free CAS build for cache-resident `PackedU32Unique1` (`8 MB..32 MB` vs `240 MB` sparse `DenseUnique1`!)
                let atomic_slots: Vec<std::sync::atomic::AtomicU64> = (0..cap)
                    .into_par_iter()
                    .map(|_| std::sync::atomic::AtomicU64::new(u64::MAX))
                    .collect();
                let dup_flag = std::sync::atomic::AtomicBool::new(false);
                const P_CHUNK: usize = 32_768;
                keys.par_chunks(P_CHUNK)
                    .enumerate()
                    .for_each(|(ci, kchunk)| {
                        if dup_flag.load(std::sync::atomic::Ordering::Relaxed) {
                            return;
                        }
                        let base_ri = ci * P_CHUNK;
                        for (off, &k) in kchunk.iter().enumerate() {
                            let ku = k as u32;
                            let entry = (ku as u64) | (((base_ri + off) as u64) << 32);
                            let mut idx =
                                (((ku as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> shift)
                                    as usize;
                            loop {
                                let cur = atomic_slots[idx]
                                    .load(std::sync::atomic::Ordering::Relaxed);
                                if cur == u64::MAX {
                                    match atomic_slots[idx].compare_exchange_weak(
                                        u64::MAX,
                                        entry,
                                        std::sync::atomic::Ordering::Relaxed,
                                        std::sync::atomic::Ordering::Relaxed,
                                    ) {
                                        Ok(_) => break,
                                        Err(actual) => {
                                            if actual != u64::MAX && (actual as u32) == ku {
                                                dup_flag.store(
                                                    true,
                                                    std::sync::atomic::Ordering::Relaxed,
                                                );
                                                return;
                                            }
                                        }
                                    }
                                } else if (cur as u32) == ku {
                                    dup_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                                    return;
                                }
                                idx = (idx + 1) & mask;
                            }
                        }
                    });
                if !dup_flag.load(std::sync::atomic::Ordering::Relaxed) {
                    let slots: Vec<u64> = atomic_slots
                        .into_iter()
                        .map(std::sync::atomic::AtomicU64::into_inner)
                        .collect();
                    return Self {
                        probe_key_cols: vec![probe_key_col],
                        num_rows: n,
                        cols,
                        lookup: BranchLookup::PackedU32Unique1 { mask, shift, slots },
                    };
                }
                proved_duplicate = true;
            } else {
                let mut slots = vec![u64::MAX; cap];
                let mut all_unique = true;
                for (ri, &k) in keys.iter().enumerate() {
                    let ku = k as u32;
                    let mut idx =
                        (((ku as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> shift) as usize;
                    loop {
                        let cur = slots[idx];
                        if cur == u64::MAX {
                            slots[idx] = (ku as u64) | ((ri as u64) << 32);
                            break;
                        }
                        if (cur as u32) == ku {
                            all_unique = false;
                            proved_duplicate = true;
                            break;
                        }
                        idx = (idx + 1) & mask;
                    }
                    if !all_unique {
                        break;
                    }
                }
                if all_unique {
                    return Self {
                        probe_key_cols: vec![probe_key_col],
                        num_rows: n,
                        cols,
                        lookup: BranchLookup::PackedU32Unique1 { mask, shift, slots },
                    };
                }
            }
        }

        if !proved_duplicate {
            let mut umap: FxMap<i64, u32> = FxMap::default();
            umap.reserve(n);
            let mut all_unique = true;
            for (ri, &k) in keys.iter().enumerate() {
                if umap.insert(k, ri as u32).is_some() {
                    all_unique = false;
                    break;
                }
            }
            if all_unique {
                return Self {
                    probe_key_cols: vec![probe_key_col],
                    num_rows: n,
                    cols,
                    lookup: BranchLookup::HashUnique1(umap),
                };
            }
        }

        let mut groups: FxMap<i64, Vec<u32>> = FxMap::default();
        for (ri, &k) in keys.iter().enumerate() {
            groups.entry(k).or_default().push(ri as u32);
        }
        let mut map: FxMap<i64, (u32, u32)> = FxMap::default();
        map.reserve(groups.len());
        let mut row_ids = Vec::with_capacity(n);
        for (k, list) in groups {
            let start = row_ids.len() as u32;
            let len = list.len() as u32;
            row_ids.extend_from_slice(&list);
            map.insert(k, (start, len));
        }
        Self {
            probe_key_cols: vec![probe_key_col],
            num_rows: n,
            cols,
            lookup: BranchLookup::HashMulti1 { map, row_ids },
        }
    }

    fn from_rows_2key(
        probe_k1: String,
        probe_k2: String,
        keys: &[(i64, i64)],
        cols: Vec<CompactCol>,
    ) -> Self {
        let n = keys.len();
        let mut proved_duplicate = false;
        let can_pack_u32 = n > 0
            && n <= 16_000_000
            && keys.iter().all(|&(k1, k2)| {
                (0..=(u32::MAX as i64)).contains(&k1) && (0..(u32::MAX as i64)).contains(&k2)
            });
        if can_pack_u32 {
            let cap = (n.saturating_mul(5) / 3 + 1).max(16).next_power_of_two();
            let shift = 64 - cap.trailing_zeros();
            let mask = cap - 1;
            let mut slot_keys = vec![u64::MAX; cap];
            let mut slot_rows = vec![0u32; cap];
            let mut all_unique = true;
            for (ri, &(k1, k2)) in keys.iter().enumerate() {
                let pk = ((k1 as u64) << 32) | (k2 as u32 as u64);
                let mut idx = ((pk.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (pk >> 27))
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9)
                    >> shift) as usize;
                loop {
                    let cur = slot_keys[idx];
                    if cur == u64::MAX {
                        slot_keys[idx] = pk;
                        slot_rows[idx] = ri as u32;
                        break;
                    }
                    if cur == pk {
                        all_unique = false;
                        proved_duplicate = true;
                        break;
                    }
                    idx = (idx + 1) & mask;
                }
                if !all_unique {
                    break;
                }
            }
            if all_unique {
                return Self {
                    probe_key_cols: vec![probe_k1, probe_k2],
                    num_rows: n,
                    cols,
                    lookup: BranchLookup::PackedU32Unique2 {
                        mask,
                        shift,
                        keys: slot_keys,
                        rows: slot_rows,
                    },
                };
            }
        }

        if !proved_duplicate {
            let mut umap: FxMap<(i64, i64), u32> = FxMap::default();
            umap.reserve(n);
            let mut all_unique = true;
            for (ri, &k) in keys.iter().enumerate() {
                if umap.insert(k, ri as u32).is_some() {
                    all_unique = false;
                    break;
                }
            }
            if all_unique {
                return Self {
                    probe_key_cols: vec![probe_k1, probe_k2],
                    num_rows: n,
                    cols,
                    lookup: BranchLookup::HashUnique2(umap),
                };
            }
        }
        let mut groups: FxMap<(i64, i64), Vec<u32>> = FxMap::default();
        for (ri, &k) in keys.iter().enumerate() {
            groups.entry(k).or_default().push(ri as u32);
        }
        let mut map: FxMap<(i64, i64), (u32, u32)> = FxMap::default();
        map.reserve(groups.len());
        let mut row_ids = Vec::with_capacity(n);
        for (k, list) in groups {
            let start = row_ids.len() as u32;
            let len = list.len() as u32;
            row_ids.extend_from_slice(&list);
            map.insert(k, (start, len));
        }
        Self {
            probe_key_cols: vec![probe_k1, probe_k2],
            num_rows: n,
            cols,
            lookup: BranchLookup::HashMulti2 { map, row_ids },
        }
    }

    #[inline]
    fn probe_single_1(&self, k: i64) -> Option<u32> {
        match &self.lookup {
            BranchLookup::DenseUnique1 {
                min_key,
                max_key,
                slots,
            } => {
                if k < *min_key || k > *max_key {
                    None
                } else {
                    let s = slots[(k - *min_key) as usize];
                    (s != u32::MAX).then_some(s)
                }
            }
            BranchLookup::PackedU32Unique1 { mask, shift, slots } => {
                if k < 0 || k >= (u32::MAX as i64) {
                    return None;
                }
                let ku = k as u32;
                let mut idx =
                    (((ku as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> *shift) as usize;
                loop {
                    let cur = slots[idx];
                    if cur == u64::MAX {
                        return None;
                    }
                    if (cur as u32) == ku {
                        return Some((cur >> 32) as u32);
                    }
                    idx = (idx + 1) & *mask;
                }
            }
            BranchLookup::HashUnique1(m) => m.get(&k).copied(),
            _ => None,
        }
    }

    #[inline]
    fn probe_single_2(&self, k1: i64, k2: i64) -> Option<u32> {
        match &self.lookup {
            BranchLookup::PackedU32Unique2 {
                mask,
                shift,
                keys,
                rows,
            } => {
                if !(0..=(u32::MAX as i64)).contains(&k1) || !(0..(u32::MAX as i64)).contains(&k2) {
                    return None;
                }
                let pk = ((k1 as u64) << 32) | (k2 as u32 as u64);
                let mut idx = ((pk.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (pk >> 27))
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9)
                    >> *shift) as usize;
                loop {
                    let cur = keys[idx];
                    if cur == u64::MAX {
                        return None;
                    }
                    if cur == pk {
                        return Some(rows[idx]);
                    }
                    idx = (idx + 1) & *mask;
                }
            }
            BranchLookup::HashUnique2(m) => m.get(&(k1, k2)).copied(),
            _ => None,
        }
    }

    fn key_set_1(&self) -> Option<IntKeySet> {
        match &self.lookup {
            BranchLookup::DenseUnique1 {
                min_key,
                max_key,
                slots,
            } => {
                let span = (*max_key - *min_key) as usize;
                let mut words = vec![0u64; (span + 64) / 64];
                let mut popcnt = 0usize;
                for (i, &s) in slots.iter().enumerate() {
                    if s != u32::MAX {
                        words[i >> 6] |= 1u64 << (i & 63);
                        popcnt += 1;
                    }
                }
                Some(IntKeySet::Dense(Arc::new(DenseKeyBits {
                    min_key: *min_key,
                    max_key: *max_key,
                    words,
                    popcnt,
                })))
            }
            BranchLookup::PackedU32Unique1 { slots, .. } => Some(IntKeySet::from_vec(
                slots
                    .iter()
                    .filter(|&&s| s != u64::MAX)
                    .map(|&s| (s as u32) as i64)
                    .collect(),
            )),
            BranchLookup::HashUnique1(m) => Some(IntKeySet::from_vec(m.keys().copied().collect())),
            BranchLookup::HashMulti1 { map, .. } => {
                Some(IntKeySet::from_vec(map.keys().copied().collect()))
            }
            _ => None,
        }
    }

    fn key_set_first_of_2(&self) -> Option<IntKeySet> {
        match &self.lookup {
            BranchLookup::PackedU32Unique2 { keys, .. } => Some(IntKeySet::from_vec(
                keys.iter()
                    .filter(|&&s| s != u64::MAX)
                    .map(|&s| (s >> 32) as i64)
                    .collect(),
            )),
            BranchLookup::HashUnique2(m) => {
                Some(IntKeySet::from_vec(m.keys().map(|&(k1, _)| k1).collect()))
            }
            BranchLookup::HashMulti2 { map, .. } => {
                Some(IntKeySet::from_vec(map.keys().map(|&(k1, _)| k1).collect()))
            }
            _ => None,
        }
    }
}

/// Column builder accumulating selected rows from segments + joined child branches.
enum ColBuilder {
    Int(Vec<i64>, Vec<bool>, bool),
    Float(Vec<f64>, Vec<bool>, bool),
    Text {
        codes: Vec<u32>,
        dict: Vec<Arc<str>>,
        map: FxMap<Arc<str>, u32>,
    },
}

impl ColBuilder {
    fn new_for_sample(col: &Col) -> Option<Self> {
        match col {
            Col::Int(..) => Some(ColBuilder::Int(Vec::new(), Vec::new(), false)),
            Col::Float(..) => Some(ColBuilder::Float(Vec::new(), Vec::new(), false)),
            Col::Text(..) => Some(ColBuilder::Text {
                codes: Vec::new(),
                dict: Vec::new(),
                map: FxMap::default(),
            }),
            Col::Other => None,
        }
    }

    fn push_from_col(&mut self, src: &Col, row: usize) {
        let bv = read_col_bval(src, row);
        match self {
            ColBuilder::Int(vals, nulls, any_null) => match bv {
                BVal::Int(v) => {
                    vals.push(v);
                    if *any_null {
                        nulls.push(false);
                    }
                }
                _ => {
                    if !*any_null {
                        nulls.resize(vals.len(), false);
                        *any_null = true;
                    }
                    vals.push(0);
                    nulls.push(true);
                }
            },
            ColBuilder::Float(vals, nulls, any_null) => match bv.as_f64() {
                Some(f) => {
                    vals.push(f);
                    if *any_null {
                        nulls.push(false);
                    }
                }
                None => {
                    if !*any_null {
                        nulls.resize(vals.len(), false);
                        *any_null = true;
                    }
                    vals.push(0.0);
                    nulls.push(true);
                }
            },
            ColBuilder::Text { codes, dict, map } => match bv {
                BVal::Str(s) => {
                    if let Some(&c) = map.get(s) {
                        codes.push(c);
                    } else {
                        let c = dict.len() as u32;
                        let arc_s: Arc<str> = Arc::from(s);
                        dict.push(arc_s.clone());
                        map.insert(arc_s, c);
                        codes.push(c);
                    }
                }
                _ => codes.push(NULL_TEXT_CODE),
            },
        }
    }

    /// Bulk-append `sel` row indices from `src` in a tight loop, remapping `Col::Text`'s
    /// segment dictionary ONCE per segment (`~2,400` dates) instead of hashing per row (`15M` rows)!
    fn append_selected_from_col(&mut self, src: &Col, sel: &[u32]) {
        match (self, src) {
            (ColBuilder::Int(vals, nulls, any_null), Col::Int(src_ints, src_nulls)) => {
                vals.reserve(sel.len());
                if src_nulls.is_empty() && !*any_null {
                    match src_ints {
                        Ints::I64(s) if sel.len() == s.len() => vals.extend_from_slice(s),
                        Ints::I64(s) => {
                            for &r in sel {
                                vals.push(s[r as usize]);
                            }
                        }
                        Ints::I32(s) => {
                            for &r in sel {
                                vals.push(s[r as usize] as i64);
                            }
                        }
                        Ints::I16(s) => {
                            for &r in sel {
                                vals.push(s[r as usize] as i64);
                            }
                        }
                        Ints::I8(s) => {
                            for &r in sel {
                                vals.push(s[r as usize] as i64);
                            }
                        }
                    }
                } else {
                    for &r in sel {
                        let ri = r as usize;
                        if nl(src_nulls, ri) {
                            if !*any_null {
                                nulls.resize(vals.len(), false);
                                *any_null = true;
                            }
                            vals.push(0);
                            nulls.push(true);
                        } else {
                            vals.push(src_ints.at(ri));
                            if *any_null {
                                nulls.push(false);
                            }
                        }
                    }
                }
            }
            (ColBuilder::Float(vals, nulls, any_null), Col::Float(src_f, src_nulls)) => {
                vals.reserve(sel.len());
                if src_nulls.is_empty() && !*any_null {
                    if sel.len() == src_f.len() {
                        vals.extend_from_slice(src_f);
                    } else {
                        for &r in sel {
                            vals.push(src_f[r as usize]);
                        }
                    }
                } else {
                    for &r in sel {
                        let ri = r as usize;
                        if nl(src_nulls, ri) {
                            if !*any_null {
                                nulls.resize(vals.len(), false);
                                *any_null = true;
                            }
                            vals.push(0.0);
                            nulls.push(true);
                        } else {
                            vals.push(src_f[ri]);
                            if *any_null {
                                nulls.push(false);
                            }
                        }
                    }
                }
            }
            (ColBuilder::Text { codes, dict, map }, Col::Text(src_codes, src_dict)) => {
                let mut remap: Vec<u32> = Vec::with_capacity(src_dict.len());
                for s_arc in src_dict {
                    if let Some(&gc) = map.get(s_arc.as_ref()) {
                        remap.push(gc);
                    } else {
                        let gc = dict.len() as u32;
                        dict.push(s_arc.clone());
                        map.insert(s_arc.clone(), gc);
                        remap.push(gc);
                    }
                }
                codes.reserve(sel.len());
                for &r in sel {
                    let sc = src_codes[r as usize];
                    if sc == NULL_TEXT_CODE {
                        codes.push(NULL_TEXT_CODE);
                    } else {
                        codes.push(*remap.get(sc as usize).unwrap_or(&NULL_TEXT_CODE));
                    }
                }
            }
            (this, other) => {
                for &r in sel {
                    this.push_from_col(other, r as usize);
                }
            }
        }
    }

    fn finish(self) -> Col {
        match self {
            ColBuilder::Int(vals, mut nulls, any_null) => {
                if !any_null {
                    nulls.clear();
                }
                Col::Int(Ints::I64(vals), nulls)
            }
            ColBuilder::Float(vals, mut nulls, any_null) => {
                if !any_null {
                    nulls.clear();
                }
                Col::Float(vals, nulls)
            }
            ColBuilder::Text { codes, dict, .. } => Col::Text(codes, dict),
        }
    }
}

/// Compact a single segment `Col` down to only the surviving `sel` rows (`0..sel.len()`),
/// preserving narrow integer widths (`I8`/`I16`/`I32`/`I64`) and pruning unreferenced dictionary entries!
fn compact_single_col_selected(src: &Col, sel: &[u32]) -> Option<Col> {
    let out_len = sel.len();
    match src {
        Col::Int(src_ints, src_nulls) => {
            let mut out_nulls = Vec::new();
            if !src_nulls.is_empty() {
                let mut any_nl = false;
                let mut nvec = Vec::with_capacity(out_len);
                for &r in sel {
                    let is_n = nl(src_nulls, r as usize);
                    any_nl |= is_n;
                    nvec.push(is_n);
                }
                if any_nl {
                    out_nulls = nvec;
                }
            }
            let out_ints = match src_ints {
                Ints::I64(s) => {
                    if out_len == s.len() {
                        Ints::I64(s.clone())
                    } else {
                        let mut v = Vec::with_capacity(out_len);
                        for &r in sel {
                            v.push(s[r as usize]);
                        }
                        Ints::I64(v)
                    }
                }
                Ints::I32(s) => {
                    if out_len == s.len() {
                        Ints::I32(s.clone())
                    } else {
                        let mut v = Vec::with_capacity(out_len);
                        for &r in sel {
                            v.push(s[r as usize]);
                        }
                        Ints::I32(v)
                    }
                }
                Ints::I16(s) => {
                    if out_len == s.len() {
                        Ints::I16(s.clone())
                    } else {
                        let mut v = Vec::with_capacity(out_len);
                        for &r in sel {
                            v.push(s[r as usize]);
                        }
                        Ints::I16(v)
                    }
                }
                Ints::I8(s) => {
                    if out_len == s.len() {
                        Ints::I8(s.clone())
                    } else {
                        let mut v = Vec::with_capacity(out_len);
                        for &r in sel {
                            v.push(s[r as usize]);
                        }
                        Ints::I8(v)
                    }
                }
            };
            Some(Col::Int(out_ints, out_nulls))
        }
        Col::Float(src_f, src_nulls) => {
            let mut out_nulls = Vec::new();
            if !src_nulls.is_empty() {
                let mut any_nl = false;
                let mut nvec = Vec::with_capacity(out_len);
                for &r in sel {
                    let is_n = nl(src_nulls, r as usize);
                    any_nl |= is_n;
                    nvec.push(is_n);
                }
                if any_nl {
                    out_nulls = nvec;
                }
            }
            let out_f = if out_len == src_f.len() {
                src_f.clone()
            } else {
                let mut v = Vec::with_capacity(out_len);
                for &r in sel {
                    v.push(src_f[r as usize]);
                }
                v
            };
            Some(Col::Float(out_f, out_nulls))
        }
        Col::Text(src_codes, src_dict) => {
            if out_len == src_codes.len() {
                return Some(Col::Text(src_codes.clone(), src_dict.clone()));
            }
            if src_dict.len() <= 64 {
                let mut codes = Vec::with_capacity(out_len);
                for &r in sel {
                    codes.push(src_codes[r as usize]);
                }
                return Some(Col::Text(codes, src_dict.clone()));
            }
            let mut remap = vec![u32::MAX; src_dict.len()];
            let mut new_dict: Vec<Arc<str>> = Vec::new();
            let mut codes = Vec::with_capacity(out_len);
            for &r in sel {
                let sc = src_codes[r as usize];
                if sc == NULL_TEXT_CODE || (sc as usize) >= src_dict.len() {
                    codes.push(NULL_TEXT_CODE);
                } else {
                    let sci = sc as usize;
                    let mapped = if remap[sci] != u32::MAX {
                        remap[sci]
                    } else {
                        let nc = new_dict.len() as u32;
                        new_dict.push(src_dict[sci].clone());
                        remap[sci] = nc;
                        nc
                    };
                    codes.push(mapped);
                }
            }
            Some(Col::Text(codes, new_dict))
        }
        Col::Other => None,
    }
}

fn compact_table_columns_selected(
    tc: &TableColumns,
    sel: &[u32],
    keep_cols: &[String],
) -> Option<TableColumns> {
    let mut out = TableColumns::empty_with_len(sel.len(), keep_cols.to_vec());
    let mut decoded = Vec::with_capacity(keep_cols.len());
    for kc in keep_cols {
        let src_col = tc.cols.get(kc)?;
        decoded.push((kc.clone(), compact_single_col_selected(src_col, sel)?));
    }
    out.insert_decoded_columns_no_zones(sel.len(), decoded);
    Some(out)
}

/// Core multi-table / subquery execution engine.
fn exec_core_query(
    raw_query: &SqlQuery,
    amorphic: &AmorphicTableStorage,
    cte_rels: &HashMap<String, ColRel>,
) -> Option<(Vec<String>, Vec<Vec<serde_json::Value>>)> {
    exec_core_query_seeded(raw_query, amorphic, cte_rels, None)
}

/// Detect `TPC-H Q11`-style self-threshold `HAVING` subqueries where:
/// - Outer query groups by a single integer column on one of `rels` and computes `SUM(arg)`
/// - `HAVING` compares `SUM(arg) <op> (SELECT SUM(arg) * factor FROM <same tables & WHERE>)`
///   (or `factor * SUM(arg)` / `(SELECT SUM(arg) ...) * factor`)
/// Returning `Some((outer_sum_expr, cmp_op, scale_factor))` eliminates an entire duplicate
/// multi-million-row table + join scan by deriving the global sum directly from the group totals!
fn detect_self_sum_threshold_having(
    query: &SqlQuery,
    rels: &[RelEntry],
) -> Option<(Expression, Operator, f64)> {
    if query.distinct || query.group_by.len() != 1 || query.columns.len() > 3 {
        return None;
    }
    let having = query.having.as_ref()?;
    // Resolve the single GROUP BY expression (ordinal / alias / direct expr) and verify it is an integer column
    let grp_resolved = match &query.group_by[0] {
        Expression::Literal(AstValue::Int(n))
            if *n >= 1 && (*n as usize) <= query.columns.len() =>
        {
            &query.columns[*n as usize - 1].expr
        }
        Expression::Column(alias_c) if resolve_rel_col(rels, &query.group_by[0]).is_none() => query
            .columns
            .iter()
            .find(|sc| {
                sc.alias
                    .as_ref()
                    .is_some_and(|a| a.eq_ignore_ascii_case(alias_c))
            })
            .map(|sc| &sc.expr)?,
        other => other,
    };
    let (grp_ri, grp_col) = resolve_rel_col(rels, grp_resolved)?;
    if !rels[grp_ri].rel.col_is_int(&grp_col) {
        return None;
    }

    fn extract_lit_f64(e: &Expression) -> Option<f64> {
        match e {
            Expression::Literal(AstValue::Float(f)) if f.is_finite() => Some(*f),
            Expression::Literal(AstValue::Int(i)) => Some(*i as f64),
            Expression::Cast { expr: inner, .. } => extract_lit_f64(inner),
            _ => None,
        }
    }

    fn extract_sum_arg(e: &Expression) -> Option<&Expression> {
        match e {
            Expression::Function { name, args }
                if name.eq_ignore_ascii_case("SUM") && args.len() == 1 =>
            {
                Some(&args[0])
            }
            _ => None,
        }
    }

    fn extract_scaled_subquery(e: &Expression) -> Option<(&AstQuery, f64)> {
        match e {
            Expression::Subquery(sq) => Some((sq, 1.0)),
            Expression::Binary {
                left,
                op: Operator::Mul,
                right,
            } => {
                if let (Expression::Subquery(sq), Some(f)) = (left.as_ref(), extract_lit_f64(right))
                {
                    Some((sq, f))
                } else if let (Some(f), Expression::Subquery(sq)) =
                    (extract_lit_f64(left), right.as_ref())
                {
                    Some((sq, f))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn extract_scaled_sum(e: &Expression) -> Option<(&Expression, f64)> {
        if let Some(arg) = extract_sum_arg(e) {
            return Some((arg, 1.0));
        }
        if let Expression::Binary {
            left,
            op: Operator::Mul,
            right,
        } = e
        {
            if let (Some(arg), Some(f)) = (extract_sum_arg(left), extract_lit_f64(right)) {
                return Some((arg, f));
            }
            if let (Some(f), Some(arg)) = (extract_lit_f64(left), extract_sum_arg(right)) {
                return Some((arg, f));
            }
        }
        None
    }

    fn flip_cmp(op: Operator) -> Option<Operator> {
        match op {
            Operator::Gt => Some(Operator::Lt),
            Operator::Ge => Some(Operator::Le),
            Operator::Lt => Some(Operator::Gt),
            Operator::Le => Some(Operator::Ge),
            _ => None,
        }
    }

    let Expression::Binary { left, op, right } = having else {
        return None;
    };
    if !matches!(op, Operator::Gt | Operator::Ge | Operator::Lt | Operator::Le) {
        return None;
    }

    let (outer_sum_expr, cmp_op, sq, outer_scale) = if extract_sum_arg(left).is_some()
        && let Some((sq, sc)) = extract_scaled_subquery(right)
    {
        ((**left).clone(), *op, sq, sc)
    } else if extract_sum_arg(right).is_some()
        && let Some((sq, sc)) = extract_scaled_subquery(left)
    {
        ((**right).clone(), flip_cmp(*op)?, sq, sc)
    } else {
        return None;
    };
    let outer_arg = extract_sum_arg(&outer_sum_expr)?;

    let sub_q = ast_query_to_sql_query(sq)?;
    if !sub_q.ctes.is_empty()
        || sub_q.distinct
        || !sub_q.group_by.is_empty()
        || sub_q.having.is_some()
        || sub_q.limit.is_some()
        || sub_q.offset.is_some()
        || sub_q.set_op.is_some()
        || sub_q.as_of_timestamp.is_some()
        || sub_q.columns.len() != 1
    {
        return None;
    }
    let (sub_arg, inner_scale) = extract_scaled_sum(&sub_q.columns[0].expr)?;
    if sub_arg != outer_arg {
        return None;
    }

    // Verify canonical `(table_lower, alias_lower)` relations and `(WHERE + JOIN ON)` conjuncts match identically!
    let collect_rel_sig = |q: &SqlQuery| -> Option<Vec<(String, String)>> {
        let f = q.from.as_ref()?;
        let t0 = f.table_name()?;
        let mut sig = Vec::with_capacity(1 + q.joins.len());
        sig.push((
            t0.to_ascii_lowercase(),
            f.alias
                .as_deref()
                .unwrap_or(t0)
                .to_ascii_lowercase(),
        ));
        for j in &q.joins {
            if !matches!(j.join_type, JoinType::Inner | JoinType::Cross)
                || !j.using_columns.is_empty()
                || j.lateral
                || j.source_subquery.is_some()
            {
                return None;
            }
            sig.push((
                j.table.to_ascii_lowercase(),
                j.alias
                    .as_deref()
                    .unwrap_or(j.table.as_str())
                    .to_ascii_lowercase(),
            ));
        }
        sig.sort();
        Some(sig)
    };
    if collect_rel_sig(query)? != collect_rel_sig(&sub_q)? {
        return None;
    }

    let collect_conjs = |q: &SqlQuery| -> Vec<String> {
        let mut raw = Vec::new();
        if let Some(ref w) = q.where_clause {
            split_and_owned(w, &mut raw);
        }
        for j in &q.joins {
            if let Some(ref c) = j.condition {
                split_and_owned(c, &mut raw);
            }
        }
        let mut s: Vec<String> = raw.into_iter().map(|e| format!("{e:?}")).collect();
        s.sort();
        s
    };
    if collect_conjs(query) != collect_conjs(&sub_q) {
        return None;
    }

    let combined_scale = outer_scale * inner_scale;
    if !combined_scale.is_finite() {
        return None;
    }
    Some((outer_sum_expr, cmp_op, combined_scale))
}

fn exec_core_query_seeded(
    raw_query: &SqlQuery,
    amorphic: &AmorphicTableStorage,
    cte_rels: &HashMap<String, ColRel>,
    seed_filter: Option<(usize, LocalFilter)>,
) -> Option<(Vec<String>, Vec<Vec<serde_json::Value>>)> {
    // 1. Flatten non-grouped `FROM (SELECT ...)` derived tables (`Q07, Q08, Q09, Q22`)
    let mut query = flatten_derived_subquery(raw_query).unwrap_or_else(|| raw_query.clone());

    // 2. Materialize grouped `FROM (SELECT ... GROUP BY ...)` derived tables (`Q13`) into local `cte_rels`
    let mut local_ctes;
    let active_ctes = if let Some(ref from) = query.from
        && let FromSource::Subquery(ref sub) = from.source
        && query.joins.is_empty()
    {
        if seed_filter.is_none()
            && let Some(fused) =
                try_exec_fused_left_outer_count_histogram(&query, from, sub, amorphic, cte_rels)
        {
            return Some(fused);
        }
        let sub_alias = from.effective_name().to_string();
        let sub_tc = exec_query_to_table_columns(sub, None, amorphic, cte_rels)?;
        local_ctes = cte_rels.clone();
        local_ctes.insert(
            sub_alias.to_ascii_lowercase(),
            ColRel::Mem(Arc::new(sub_tc)),
        );
        query.from = Some(SqlFrom {
            source: FromSource::Table(sub_alias),
            alias: None,
            lateral: false,
        });
        &local_ctes
    } else {
        cte_rels
    };

    // 3. Fast `LEFT OUTER JOIN` grouped count/sum (`Q13`: `customer LEFT OUTER JOIN orders ON c_custkey = o_custkey AND ... GROUP BY c_custkey`)
    if query.joins.len() == 1 && query.joins[0].join_type == JoinType::Left {
        return exec_left_outer_grouped(&query, amorphic, active_ctes);
    }
    if query
        .joins
        .iter()
        .any(|j| !matches!(j.join_type, JoinType::Inner | JoinType::Cross))
    {
        return None;
    }

    // 4. Load all relations in `FROM` + `JOIN`
    let from = query.from.as_ref()?;
    let base_tbl = from.table_name()?;
    let mut rels: Vec<RelEntry> = Vec::with_capacity(1 + query.joins.len());
    rels.push(RelEntry {
        alias: from.alias.clone().unwrap_or_else(|| base_tbl.to_string()),
        table: base_tbl.to_string(),
        rel: load_rel(base_tbl, amorphic, active_ctes)?,
    });
    for j in &query.joins {
        if !j.using_columns.is_empty() {
            return None;
        }
        rels.push(RelEntry {
            alias: j.alias.clone().unwrap_or_else(|| j.table.clone()),
            table: j.table.clone(),
            rel: load_rel(&j.table, amorphic, active_ctes)?,
        });
    }

    // 5. Merge `WHERE` + `INNER JOIN ON` conditions, factor common `OR` conjuncts
    let mut raw_conjs: Vec<Expression> = Vec::new();
    if let Some(ref w) = query.where_clause {
        let factored = crate::query::SimpleQueryExecutor::factor_common_or_conjuncts_pub(w);
        split_and_owned(&factored, &mut raw_conjs);
    }
    for j in &query.joins {
        if let Some(ref cond) = j.condition {
            let factored = crate::query::SimpleQueryExecutor::factor_common_or_conjuncts_pub(cond);
            split_and_owned(&factored, &mut raw_conjs);
        }
    }

    // 6. Resolve uncorrelated scalar subqueries in `HAVING` (`Q11`), eliding duplicate self-`SUM` scans when matched!
    let self_sum_having = detect_self_sum_threshold_having(&query, &rels);
    let resolved_having = if self_sum_having.is_some() {
        None
    } else {
        match &query.having {
            Some(h) => Some(resolve_uncorrelated_subqueries_in_expr(
                h,
                &rels,
                amorphic,
                active_ctes,
            )?),
            None => None,
        }
    };

    // 7. Partition conjuncts: pure single-table filters FIRST (for domain pushdown into correlated subqueries!),
    //    equi-join edges `(ri, col_i) == (rj, col_j)`, subqueries, and cross-table residuals.
    let mut local_filters: Vec<Vec<LocalFilter>> = vec![Vec::new(); rels.len()];
    if let Some((sri, slf)) = seed_filter
        && sri < local_filters.len()
    {
        local_filters[sri].push(slf);
    }
    let mut equi_edges: Vec<((usize, String), (usize, String))> = Vec::new();
    let mut deferred_subq_conjs: Vec<Expression> = Vec::new();
    let mut residual_conjs: Vec<Expression> = Vec::new();

    for conj in raw_conjs {
        if expr_has_subquery(&conj) {
            deferred_subq_conjs.push(conj);
            continue;
        }
        // Check pure `r1.c1 = r2.c2` integer equi-join
        if let Expression::Binary {
            ref left,
            op: Operator::Eq,
            ref right,
        } = conj
            && let (Some((ra, ca)), Some((rb, cb))) =
                (resolve_rel_col(&rels, left), resolve_rel_col(&rels, right))
            && ra != rb
            && rels[ra].rel.col_is_int(&ca)
            && rels[rb].rel.col_is_int(&cb)
        {
            equi_edges.push(((ra, ca), (rb, cb)));
            continue;
        }

        let mut touched = HashSet::new();
        if expr_referenced_rels(&conj, &rels, &mut touched) {
            if touched.len() == 1 {
                let ri = *touched.iter().next()?;
                local_filters[ri].push(LocalFilter::Expr(conj));
                continue;
            }
            if matches!(
                conj,
                Expression::Binary {
                    op: Operator::Or,
                    ..
                }
            ) {
                for (ri, bound) in extract_or_bounding_filters(&conj, &rels) {
                    local_filters[ri].push(LocalFilter::Expr(bound));
                }
            }
        }
        residual_conjs.push(conj);
    }

    // 8a. Propagate selective dimension key sets BEFORE decorrelating subqueries (`Q02`, `Q21`!)
    let is_cyclic_graph_cand = rels.len() >= 3
        && equi_edges.len() >= rels.len()
        && query.group_by.is_empty()
        && resolved_having.is_none();
    let mut prop_scanned: HashSet<(usize, String, usize)> = HashSet::new();
    let mut prop_pushed_edges: HashSet<(usize, String, usize, String)> = HashSet::new();
    if !deferred_subq_conjs.is_empty() {
        propagate_initial_key_sets(
            &rels,
            &equi_edges,
            &mut local_filters,
            &mut prop_scanned,
            &mut prop_pushed_edges,
            true,
            is_cyclic_graph_cand,
        )?;
    }

    // 8b. Decorrelate `IN`, `EXISTS` / `NOT EXISTS` (fusing same-relation `NeqExists` pairs like `Q21` into a single pass!),
    // correlated scalar `< / > / =`, and uncorrelated scalar subqueries!
    let mut consumed_subq = vec![false; deferred_subq_conjs.len()];
    let only_one_subq = deferred_subq_conjs.len() == 1;
    let only_two_subq = deferred_subq_conjs.len() == 2;
    if deferred_subq_conjs.len() >= 2 {
        for i in 0..deferred_subq_conjs.len() {
            if consumed_subq[i] {
                continue;
            }
            for j in (i + 1)..deferred_subq_conjs.len() {
                if consumed_subq[j] {
                    continue;
                }
                if try_decorrelate_fused_neq_exists_pair(
                    &deferred_subq_conjs[i],
                    &deferred_subq_conjs[j],
                    &query,
                    resolved_having.as_ref(),
                    &residual_conjs,
                    only_two_subq,
                    &mut rels,
                    &equi_edges,
                    &mut local_filters,
                    amorphic,
                    active_ctes,
                )
                .is_some()
                {
                    consumed_subq[i] = true;
                    consumed_subq[j] = true;
                    break;
                }
            }
        }
    }
    for (si, sconj) in deferred_subq_conjs.into_iter().enumerate() {
        if consumed_subq[si] {
            continue;
        }
        decorrelate_conjunct(
            &sconj,
            &query,
            resolved_having.as_ref(),
            only_one_subq,
            &mut rels,
            &equi_edges,
            &mut local_filters,
            &mut residual_conjs,
            amorphic,
            active_ctes,
        )?;
    }

    // 9. Propagate newly produced `KeyIn` / small cyclic dimension key sets across equivalence classes!
    propagate_initial_key_sets(
        &rels,
        &equi_edges,
        &mut local_filters,
        &mut prop_scanned,
        &mut prop_pushed_edges,
        false,
        is_cyclic_graph_cand,
    )?;

    // 9b. Worst-Case Optimal / Free Join (`CSR-Leapfrog WCOJ`, Ngo et al. PODS 2012 / Veldhuizen ICDT 2014 /
    //     Wang et al. SIGMOD 2023): intercept closed 3-relation cyclic integer equi-joins (`a ⋈ b ⋈ c ⋈ a`)
    //     to eliminate `O(|E|^2)` intermediate hub blowup with `O(|E|)` memory & galloping sorted intersection!
    if let Some(wcoj_res) = try_execute_cyclic_csr_wcoj(
        &query,
        resolved_having.as_ref(),
        &rels,
        &equi_edges,
        &local_filters,
        &residual_conjs,
    ) {
        return Some(wcoj_res);
    }

    // 9c. Generalized SIGMOD 2023 Free Join (`COLT` Column-Oriented Lazy Tries, Wang et al. SIGMOD 2023):
    //     intercept 4-cycles, diamonds (`K4 - e`), 4-cliques (`K4`), and hybrid cyclic+acyclic integer
    //     pattern joins with `O(|R|)` lazy prefix expansion and exact SQL bag multiplicities!
    if let Some(fj_res) = try_execute_general_cyclic_free_join(
        &query,
        resolved_having.as_ref(),
        &rels,
        &equi_edges,
        &local_filters,
        &residual_conjs,
    ) {
        return Some(fj_res);
    }

    // 10. Execute single-relation or bushy star-join query!
    if let Some(ref ssh) = self_sum_having {
        let mut rels_fast = rels.clone();
        let mut lf_fast = local_filters.clone();
        if let Some(res) = exec_bushy_plan(
            &query,
            None,
            Some(ssh),
            &mut rels_fast,
            &equi_edges,
            &mut lf_fast,
            &residual_conjs,
        ) {
            return Some(res);
        }
        let fallback_having = match &query.having {
            Some(h) => Some(resolve_uncorrelated_subqueries_in_expr(
                h,
                &rels,
                amorphic,
                active_ctes,
            )?),
            None => None,
        };
        return exec_bushy_plan(
            &query,
            fallback_having.as_ref(),
            None,
            &mut rels,
            &equi_edges,
            &mut local_filters,
            &residual_conjs,
        );
    }
    exec_bushy_plan(
        &query,
        resolved_having.as_ref(),
        None,
        &mut rels,
        &equi_edges,
        &mut local_filters,
        &residual_conjs,
    )
}

/// CSR-Sorted-Adjacency Worst-Case Optimal / Free Join (`CSR-Leapfrog WCOJ`) for closed 3-relation
/// cyclic integer equi-joins (`R0(x, y) ⋈ R1(y, z) ⋈ R2(z, x)`).
///
/// Preserves exact SQL bag multiplicities (`m01 * m12 * m20`) while intersecting sorted neighbor
/// slices via galloping binary search (`O(min(|N_1|, |N_2|) * log max)`), preventing the `O(|E|^2)`
/// intermediate memory & time blowup of binary hash joins on hub-skewed power-law graphs!
fn try_execute_cyclic_csr_wcoj(
    query: &SqlQuery,
    resolved_having: Option<&Expression>,
    rels: &[RelEntry],
    equi_edges: &[((usize, String), (usize, String))],
    local_filters: &[Vec<LocalFilter>],
    residual_conjs: &[Expression],
) -> Option<(Vec<String>, Vec<Vec<serde_json::Value>>)> {
    if rels.len() != 3
        || equi_edges.len() != 3
        || !residual_conjs.is_empty()
        || resolved_having.is_some()
        || !query.group_by.is_empty()
    {
        return None;
    }

    // Match the 3 undirected cycle edges `{0,1}`, `{1,2}`, `{0,2}`:
    // - `e01`: `(col0_y, col1_y)` joining `rels[0]` and `rels[1]` on variable `Y`
    // - `e12`: `(col1_z, col2_z)` joining `rels[1]` and `rels[2]` on variable `Z`
    // - `e20`: `(col0_x, col2_x)` joining `rels[0]` and `rels[2]` on variable `X`
    let mut e01: Option<(String, String)> = None;
    let mut e12: Option<(String, String)> = None;
    let mut e02: Option<(String, String)> = None;
    for ((ra, ca), (rb, cb)) in equi_edges {
        match (*ra, *rb) {
            (0, 1) if e01.is_none() => e01 = Some((ca.clone(), cb.clone())),
            (1, 0) if e01.is_none() => e01 = Some((cb.clone(), ca.clone())),
            (1, 2) if e12.is_none() => e12 = Some((ca.clone(), cb.clone())),
            (2, 1) if e12.is_none() => e12 = Some((cb.clone(), ca.clone())),
            (0, 2) if e02.is_none() => e02 = Some((ca.clone(), cb.clone())),
            (2, 0) if e02.is_none() => e02 = Some((cb.clone(), ca.clone())),
            _ => return None,
        }
    }
    let (c0_y, c1_y) = e01?;
    let (c1_z, c2_z) = e12?;
    let (c0_x, c2_x) = e02?;
    if c0_x.eq_ignore_ascii_case(&c0_y)
        || c1_y.eq_ignore_ascii_case(&c1_z)
        || c2_z.eq_ignore_ascii_case(&c2_x)
    {
        return None;
    }

    // Classify SELECT columns: either pure `COUNT(*)` OR projections of the 3 cycle variables `(X, Y, Z)`.
    enum CycleOut {
        VarX,
        VarY,
        VarZ,
    }
    let is_count_star = query.columns.len() == 1
        && query.order_by.is_empty()
        && matches!(
            &query.columns[0].expr,
            Expression::Function { name, args }
                if name.eq_ignore_ascii_case("COUNT")
                    && args.len() == 1
                    && matches!(args[0], Expression::Wildcard)
        );

    let mut proj_vars: Vec<CycleOut> = Vec::new();
    let mut out_names: Vec<String> = Vec::with_capacity(query.columns.len());
    if is_count_star {
        let cname = query.columns[0]
            .alias
            .clone()
            .unwrap_or_else(|| "COUNT(*)".to_string());
        out_names.push(cname);
    } else {
        for sc in &query.columns {
            let (ri, col) = resolve_rel_col(rels, &sc.expr)?;
            let var = match ri {
                0 if col.eq_ignore_ascii_case(&c0_x) => CycleOut::VarX,
                0 if col.eq_ignore_ascii_case(&c0_y) => CycleOut::VarY,
                1 if col.eq_ignore_ascii_case(&c1_y) => CycleOut::VarY,
                1 if col.eq_ignore_ascii_case(&c1_z) => CycleOut::VarZ,
                2 if col.eq_ignore_ascii_case(&c2_z) => CycleOut::VarZ,
                2 if col.eq_ignore_ascii_case(&c2_x) => CycleOut::VarX,
                _ => return None,
            };
            let default_name = match &sc.expr {
                Expression::Column(n) => n.clone(),
                Expression::QualifiedColumn { column, .. } => column.clone(),
                _ => col,
            };
            out_names.push(sc.alias.clone().unwrap_or(default_name));
            proj_vars.push(var);
        }
    }

    // Resolve `ORDER BY` on projected columns if present
    let mut order_specs: Vec<(usize, bool)> = Vec::with_capacity(query.order_by.len());
    if !is_count_star {
        for ob in &query.order_by {
            let idx = match &ob.expr {
                Expression::Literal(AstValue::Int(i))
                    if *i >= 1 && (*i as usize) <= out_names.len() =>
                {
                    *i as usize - 1
                }
                Expression::Column(n) if out_names.iter().any(|x| x == n) => {
                    out_names.iter().position(|x| x == n)?
                }
                e => {
                    let (ri, col) = resolve_rel_col(rels, e)?;
                    let want = match ri {
                        0 if col.eq_ignore_ascii_case(&c0_x) => 0u8,
                        0 if col.eq_ignore_ascii_case(&c0_y) => 1u8,
                        1 if col.eq_ignore_ascii_case(&c1_y) => 1u8,
                        1 if col.eq_ignore_ascii_case(&c1_z) => 2u8,
                        2 if col.eq_ignore_ascii_case(&c2_z) => 2u8,
                        2 if col.eq_ignore_ascii_case(&c2_x) => 0u8,
                        _ => return None,
                    };
                    proj_vars.iter().position(|pv| {
                        matches!(
                            (pv, want),
                            (CycleOut::VarX, 0) | (CycleOut::VarY, 1) | (CycleOut::VarZ, 2)
                        )
                    })?
                }
            };
            order_specs.push((idx, ob.descending));
        }
    }

    // Build sorted compressed adjacency lists `u -> sorted Vec<(v, multiplicity)>` for an edge relation
    let build_sorted_adj =
        |ri: usize, col_u: &str, col_v: &str| -> Option<FxMap<i64, Vec<(i64, u64)>>> {
            let rel = &rels[ri].rel;
            let ru = rel.resolve_col_name(col_u)?;
            let rv = rel.resolve_col_name(col_v)?;
            let col_refs = [ru.as_str(), rv.as_str()];
            let seg_pairs: Option<Vec<Vec<(i64, i64)>>> = (0..rel.num_segments())
                .into_par_iter()
                .map(|si| {
                    let Some((seg, sel)) =
                        rel.load_filtered_segment(si, &col_refs, &local_filters[ri])?
                    else {
                        return Some(Vec::new());
                    };
                    let tc = seg.tc();
                    let cu = tc.cols.get(&ru)?;
                    let cv = tc.cols.get(&rv)?;
                    let mut pairs = Vec::with_capacity(sel.len());
                    for &r in &sel {
                        let row = r as usize;
                        if let (BVal::Int(u), BVal::Int(v)) =
                            (read_col_bval(cu, row), read_col_bval(cv, row))
                        {
                            pairs.push((u, v));
                        }
                    }
                    Some(pairs)
                })
                .collect();
            let mut adj_raw: FxMap<i64, Vec<i64>> = FxMap::default();
            for chunk in seg_pairs? {
                for (u, v) in chunk {
                    adj_raw.entry(u).or_default().push(v);
                }
            }
            let mut adj: FxMap<i64, Vec<(i64, u64)>> =
                FxMap::with_capacity_and_hasher(adj_raw.len(), Default::default());
            for (u, mut vs) in adj_raw {
                vs.sort_unstable();
                let mut dedup: Vec<(i64, u64)> = Vec::with_capacity(vs.len());
                for v in vs {
                    if let Some(last) = dedup.last_mut()
                        && last.0 == v
                    {
                        last.1 += 1;
                    } else {
                        dedup.push((v, 1));
                    }
                }
                adj.insert(u, dedup);
            }
            Some(adj)
        };

    let adj01 = build_sorted_adj(0, &c0_x, &c0_y)?;
    let adj20 = build_sorted_adj(2, &c2_x, &c2_z)?; // keyed by `x`, sorted by `z`!
    let adj12 = build_sorted_adj(1, &c1_y, &c1_z)?; // keyed by `y`, sorted by `z`!

    // Collect `x` keys present in BOTH `adj01` and `adj20` (domain intersection on variable `X`!)
    let active_xs: Vec<i64> = if adj01.len() <= adj20.len() {
        adj01
            .keys()
            .copied()
            .filter(|x| adj20.contains_key(x))
            .collect()
    } else {
        adj20
            .keys()
            .copied()
            .filter(|x| adj01.contains_key(x))
            .collect()
    };

    // Galloping / binary-search sorted slice intersection: `O(|small| * log |large|)` when skewed,
    // `O(|A| + |B|)` when balanced — eliminates `O(|N(H)|^2)` hub intermediate blowup!
    fn intersect_z(a: &[(i64, u64)], b: &[(i64, u64)], mut on_hit: impl FnMut(i64, u64)) {
        if a.is_empty() || b.is_empty() {
            return;
        }
        // Range overlap prune in O(1)
        if a[a.len() - 1].0 < b[0].0 || b[b.len() - 1].0 < a[0].0 {
            return;
        }
        let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
        if small.len().saturating_mul(8) < large.len() {
            let mut lo = 0usize;
            for &(z, ms) in small {
                if lo >= large.len() {
                    break;
                }
                match large[lo..].binary_search_by_key(&z, |p| p.0) {
                    Ok(rel_idx) => {
                        let pos = lo + rel_idx;
                        on_hit(z, ms * large[pos].1);
                        lo = pos + 1;
                    }
                    Err(ins_idx) => {
                        lo += ins_idx;
                    }
                }
            }
        } else {
            let (mut ia, mut ib) = (0usize, 0usize);
            while ia < a.len() && ib < b.len() {
                match a[ia].0.cmp(&b[ib].0) {
                    Ordering::Less => ia += 1,
                    Ordering::Greater => ib += 1,
                    Ordering::Equal => {
                        on_hit(a[ia].0, a[ia].1 * b[ib].1);
                        ia += 1;
                        ia_or_noop();
                        ib += 1;
                    }
                }
            }
        }
    }
    #[inline]
    fn ia_or_noop() {}

    let off = query.offset.unwrap_or(0);
    let take = query.limit.map(|l| off.saturating_add(l));

    if is_count_star {
        let total: u64 = active_xs
            .par_iter()
            .map(|x| {
                let Some(ys) = adj01.get(x) else { return 0 };
                let Some(zs_x) = adj20.get(x) else { return 0 };
                let mut acc = 0u64;
                for &(y, m01) in ys {
                    if let Some(zs_y) = adj12.get(&y) {
                        intersect_z(zs_y, zs_x, |_z, m_zz| {
                            acc += m01 * m_zz;
                        });
                    }
                }
                acc
            })
            .sum();
        let all_rows = vec![vec![serde_json::json!(total)]];
        let end = take.unwrap_or(usize::MAX).min(all_rows.len());
        return Some((out_names, all_rows[off.min(end)..end].to_vec()));
    }

    let cap_per_worker = if order_specs.is_empty() {
        take.unwrap_or(usize::MAX)
    } else {
        usize::MAX
    };
    let mut triples: Vec<(i64, i64, i64)> = active_xs
        .par_iter()
        .fold(Vec::new, |mut acc, x| {
            if acc.len() >= cap_per_worker {
                return acc;
            }
            let (Some(ys), Some(zs_x)) = (adj01.get(x), adj20.get(x)) else {
                return acc;
            };
            for &(y, m01) in ys {
                if acc.len() >= cap_per_worker {
                    break;
                }
                if let Some(zs_y) = adj12.get(&y) {
                    intersect_z(zs_y, zs_x, |z, m_zz| {
                        let mult = m01 * m_zz;
                        for _ in 0..mult {
                            if acc.len() >= cap_per_worker {
                                break;
                            }
                            acc.push((*x, y, z));
                        }
                    });
                }
            }
            acc
        })
        .reduce(Vec::new, |mut a, mut b| {
            if a.len() < cap_per_worker {
                let rem = cap_per_worker - a.len();
                if b.len() > rem {
                    b.truncate(rem);
                }
                a.extend(b);
            }
            a
        });

    let col_val = |t: &(i64, i64, i64), ci: usize| -> i64 {
        match proj_vars[ci] {
            CycleOut::VarX => t.0,
            CycleOut::VarY => t.1,
            CycleOut::VarZ => t.2,
        }
    };

    if !order_specs.is_empty() {
        triples.sort_unstable_by(|a, b| {
            for &(ci, desc) in &order_specs {
                let ord = col_val(a, ci).cmp(&col_val(b, ci));
                let ord = if desc { ord.reverse() } else { ord };
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            Ordering::Equal
        });
    }
    let end = take.unwrap_or(usize::MAX).min(triples.len());
    let rows: Vec<Vec<serde_json::Value>> = triples[off.min(end)..end]
        .iter()
        .map(|t| {
            (0..proj_vars.len())
                .map(|ci| serde_json::json!(col_val(t, ci)))
                .collect()
        })
        .collect();
    Some((out_names, rows))
}

/// Generalized SIGMOD 2023 Free Join (`COLT` Lazy Tries) for >=3-relation cyclic & hybrid
/// cyclic+acyclic integer equi-join graph/pattern queries (`C4`, `K4`, diamond, triangle+tail).
fn try_execute_general_cyclic_free_join(
    query: &SqlQuery,
    resolved_having: Option<&Expression>,
    rels: &[RelEntry],
    equi_edges: &[((usize, String), (usize, String))],
    local_filters: &[Vec<LocalFilter>],
    residual_conjs: &[Expression],
) -> Option<(Vec<String>, Vec<Vec<serde_json::Value>>)> {
    if rels.len() < 3
        || equi_edges.len() < rels.len()
        || !residual_conjs.is_empty()
        || resolved_having.is_some()
        || !query.group_by.is_empty()
    {
        return None;
    }

    // Build connected equivalence classes over `(ri, resolved_col_name)`
    let mut node_list: Vec<(usize, String)> = Vec::new();
    let mut resolved_edges: Vec<((usize, String), (usize, String))> =
        Vec::with_capacity(equi_edges.len());
    for ((ra, ca), (rb, cb)) in equi_edges {
        let rca = rels[*ra].rel.resolve_col_name(ca)?;
        let rcb = rels[*rb].rel.resolve_col_name(cb)?;
        if !rels[*ra].rel.col_is_int(&rca) || !rels[*rb].rel.col_is_int(&rcb) {
            return None;
        }
        let na = (*ra, rca);
        let nb = (*rb, rcb);
        if !node_list.contains(&na) {
            node_list.push(na.clone());
        }
        if !node_list.contains(&nb) {
            node_list.push(nb.clone());
        }
        resolved_edges.push((na, nb));
    }

    let mut parent: Vec<usize> = (0..node_list.len()).collect();
    fn uf_find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for (na, nb) in &resolved_edges {
        let ia = node_list.iter().position(|n| n == na)?;
        let ib = node_list.iter().position(|n| n == nb)?;
        let ra = uf_find(&mut parent, ia);
        let rb = uf_find(&mut parent, ib);
        if ra != rb {
            parent[rb] = ra;
        }
    }

    let mut root_to_var: HashMap<usize, String> = HashMap::new();
    let mut node_to_var: HashMap<(usize, String), String> = HashMap::new();
    for i in 0..node_list.len() {
        let r = uf_find(&mut parent, i);
        let next_idx = root_to_var.len();
        let vname = root_to_var
            .entry(r)
            .or_insert_with(|| format!("v{next_idx}"))
            .clone();
        node_to_var.insert(node_list[i].clone(), vname);
    }

    // Collect participating columns per relation `ri`
    let mut rel_cols_vars: Vec<Vec<(String, String)>> = vec![Vec::new(); rels.len()];
    for ((ri, col), vname) in &node_to_var {
        rel_cols_vars[*ri].push((col.clone(), vname.clone()));
    }
    if rel_cols_vars.iter().any(Vec::is_empty) {
        return None;
    }
    for slot in &mut rel_cols_vars {
        slot.sort();
    }

    let is_count_star = query.columns.len() == 1
        && matches!(
            &query.columns[0].expr,
            Expression::Function { name, args }
                if name.eq_ignore_ascii_case("COUNT")
                    && (args.is_empty() || matches!(args.first(), Some(Expression::Wildcard)))
        );

    let mut out_names = Vec::with_capacity(query.columns.len());
    let mut proj_vars: Vec<String> = Vec::new();
    if is_count_star {
        out_names.push(
            query.columns[0]
                .alias
                .clone()
                .unwrap_or_else(|| "COUNT".to_string()),
        );
    } else {
        for sc in &query.columns {
            let (ri, col) = resolve_rel_col(rels, &sc.expr)?;
            let rcol = rels[ri].rel.resolve_col_name(&col)?;
            let vname = node_to_var.get(&(ri, rcol))?.clone();
            let dname = match &sc.expr {
                Expression::Column(c) => c.clone(),
                Expression::QualifiedColumn { column, .. } => column.clone(),
                _ => vname.clone(),
            };
            out_names.push(sc.alias.clone().unwrap_or(dname));
            proj_vars.push(vname);
        }
    }

    let mut order_specs: Vec<(usize, bool)> = Vec::with_capacity(query.order_by.len());
    for ob in &query.order_by {
        if is_count_star {
            return None;
        }
        let col_idx = match &ob.expr {
            Expression::Literal(AstValue::Int(ord))
                if *ord >= 1 && (*ord as usize) <= proj_vars.len() =>
            {
                (*ord as usize) - 1
            }
            Expression::Column(c) if out_names.iter().any(|n| n.eq_ignore_ascii_case(c)) => {
                out_names.iter().position(|n| n.eq_ignore_ascii_case(c))?
            }
            other => {
                let (ri, col) = resolve_rel_col(rels, other)?;
                let rcol = rels[ri].rel.resolve_col_name(&col)?;
                let v = node_to_var.get(&(ri, rcol))?;
                proj_vars.iter().position(|pv| pv == v)?
            }
        };
        order_specs.push((col_idx, ob.descending));
    }

    let mut fj_atoms = Vec::with_capacity(rels.len());
    for (ri, r) in rels.iter().enumerate() {
        let rel_key = format!("rel_{ri}");
        let vars: Vec<String> = rel_cols_vars[ri].iter().map(|(_, v)| v.clone()).collect();
        fj_atoms.push(joule_db_query::free_join::FreeJoinAtom {
            relation: rel_key,
            alias: r.alias.clone(),
            vars,
        });
    }
    if !joule_db_query::free_join::is_hypergraph_cyclic(&fj_atoms) {
        return None;
    }

    // Materialize filtered integer columns per relation in parallel across segments!
    let mut fj_rels = Vec::with_capacity(rels.len());
    for (ri, r) in rels.iter().enumerate() {
        let col_names: Vec<String> = rel_cols_vars[ri].iter().map(|(c, _)| c.clone()).collect();
        let col_refs: Vec<&str> = col_names.iter().map(String::as_str).collect();
        let arity = col_names.len();
        let seg_vecs: Option<Vec<Vec<Vec<i64>>>> = (0..r.rel.num_segments())
            .into_par_iter()
            .map(|si| {
                let Some((seg, sel)) = r
                    .rel
                    .load_filtered_segment(si, &col_refs, &local_filters[ri])?
                else {
                    return Some(vec![Vec::new(); arity]);
                };
                if sel.is_empty() {
                    return Some(vec![Vec::new(); arity]);
                }
                let tc = seg.tc();
                let mut src_cols = Vec::with_capacity(arity);
                for cn in &col_names {
                    let Col::Int(ref ints, ref nls) = *tc.cols.get(cn)? else {
                        return None;
                    };
                    src_cols.push((ints, nls.as_slice()));
                }
                let mut cols_out = vec![Vec::with_capacity(sel.len()); arity];
                'r_loop: for &row_u32 in &sel {
                    let row = row_u32 as usize;
                    for &(_, nls) in &src_cols {
                        if nl(nls, row) {
                            continue 'r_loop;
                        }
                    }
                    for (ci, &(ints, _)) in src_cols.iter().enumerate() {
                        cols_out[ci].push(ints.at(row));
                    }
                }
                Some(cols_out)
            })
            .collect();
        let parts = seg_vecs?;
        let total_r: usize = parts.iter().map(|p| p[0].len()).sum();
        let mut merged_cols = vec![Vec::with_capacity(total_r); arity];
        for p in parts {
            for (ci, sub) in p.into_iter().enumerate() {
                merged_cols[ci].extend(sub);
            }
        }
        fj_rels.push(joule_db_query::free_join::FreeJoinRelation {
            name: format!("rel_{ri}"),
            cols: merged_cols,
        });
    }

    let off = query.offset.unwrap_or(0);
    let take = query.limit.map(|l| off.saturating_add(l));
    let max_rows_req = if is_count_star {
        Some(0)
    } else if order_specs.is_empty() {
        Some(take.unwrap_or(1_000_000))
    } else {
        Some(2_000_000)
    };

    let out_vars_slice = if is_count_star {
        None
    } else {
        Some(proj_vars.as_slice())
    };
    let receipt =
        joule_db_query::free_join::execute_free_join(&fj_atoms, &fj_rels, out_vars_slice, max_rows_req)
            .ok()?;

    if is_count_star {
        let all_rows = vec![vec![serde_json::json!(receipt.total_bag_multiplicity as i64)]];
        let end = take.unwrap_or(usize::MAX).min(all_rows.len());
        return Some((out_names, all_rows[off.min(end)..end].to_vec()));
    }

    let mut mat_rows = receipt.rows;
    if !order_specs.is_empty() {
        mat_rows.sort_unstable_by(|a, b| {
            for &(ci, desc) in &order_specs {
                let ord = a[ci].cmp(&b[ci]);
                let ord = if desc { ord.reverse() } else { ord };
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            Ordering::Equal
        });
    }
    let end = take.unwrap_or(usize::MAX).min(mat_rows.len());
    let json_rows: Vec<Vec<serde_json::Value>> = mat_rows[off.min(end)..end]
        .iter()
        .map(|r| r.iter().map(|&v| serde_json::json!(v)).collect())
        .collect();
    Some((out_names, json_rows))
}

/// Shared raw `LEFT OUTER JOIN ... GROUP BY left_key` parallel counter (`TPC-H Q13`).
struct LeftOuterGroupedCountsRaw {
    out_col_names: Vec<String>,
    is_dense_contiguous: bool,
    min_k: i64,
    left_multiplicity: Vec<u16>,
    unique_keys: Vec<i64>,
    counts: Vec<u32>,
}

fn compute_left_outer_grouped_counts_raw(
    query: &SqlQuery,
    rename_cols: Option<&[String]>,
    amorphic: &AmorphicTableStorage,
    cte_rels: &HashMap<String, ColRel>,
) -> Option<LeftOuterGroupedCountsRaw> {
    if query.having.is_some() || !query.order_by.is_empty() || query.limit.is_some() {
        return None;
    }
    let from = query.from.as_ref()?;
    let left_tbl = from.table_name()?;
    let join = &query.joins[0];
    let left_entry = RelEntry {
        alias: from.alias.clone().unwrap_or_else(|| left_tbl.to_string()),
        table: left_tbl.to_string(),
        rel: load_rel(left_tbl, amorphic, cte_rels)?,
    };
    let right_entry = RelEntry {
        alias: join.alias.clone().unwrap_or_else(|| join.table.clone()),
        table: join.table.clone(),
        rel: load_rel(&join.table, amorphic, cte_rels)?,
    };
    let rels = [left_entry, right_entry];

    let cond = join.condition.as_ref()?;
    let mut on_conjs = Vec::new();
    split_and_owned(cond, &mut on_conjs);
    let mut join_pair: Option<(String, String)> = None;
    let mut right_filters: Vec<LocalFilter> = Vec::new();

    for c in on_conjs {
        if let Expression::Binary {
            ref left,
            op: Operator::Eq,
            ref right,
        } = c
            && let (Some((ra, ca)), Some((rb, cb))) =
                (resolve_rel_col(&rels, left), resolve_rel_col(&rels, right))
            && ra != rb
        {
            let (lc, rc) = if ra == 0 { (ca, cb) } else { (cb, ca) };
            if rels[0].rel.col_is_int(&lc) && rels[1].rel.col_is_int(&rc) && join_pair.is_none() {
                join_pair = Some((lc, rc));
                continue;
            }
        }
        let mut touched = HashSet::new();
        if expr_referenced_rels(&c, &rels, &mut touched)
            && touched.len() == 1
            && touched.contains(&1)
        {
            right_filters.push(LocalFilter::Expr(c));
        } else {
            return None;
        }
    }
    let (left_key, right_key) = join_pair?;

    let mut left_filters: Vec<LocalFilter> = Vec::new();
    if let Some(ref w) = query.where_clause {
        let mut wconjs = Vec::new();
        split_and_owned(w, &mut wconjs);
        for wc in wconjs {
            let mut touched = HashSet::new();
            if expr_referenced_rels(&wc, &rels, &mut touched)
                && touched.len() == 1
                && touched.contains(&0)
            {
                left_filters.push(LocalFilter::Expr(wc));
            } else {
                return None;
            }
        }
    }

    if query.group_by.len() != 1 || query.columns.len() != 2 {
        return None;
    }
    let (g_ri, g_col) = resolve_rel_col(&rels, &query.group_by[0])?;
    if g_ri != 0 || !g_col.eq_ignore_ascii_case(&left_key) {
        return None;
    }
    let (c0_ri, c0_col) = resolve_rel_col(&rels, &query.columns[0].expr)?;
    if c0_ri != 0 || !c0_col.eq_ignore_ascii_case(&left_key) {
        return None;
    }
    let Expression::Function {
        name: fn_name,
        args: fn_args,
    } = &query.columns[1].expr
    else {
        return None;
    };
    if !fn_name.eq_ignore_ascii_case("COUNT") || fn_args.len() != 1 {
        return None;
    }
    let (cnt_ri, cnt_col) = resolve_rel_col(&rels, &fn_args[0])?;
    if cnt_ri != 1 {
        return None;
    }

    // 1. Fast metadata shortcut when `left` (`customer`) has no filters and `left_key` is a dense
    // contiguous `1..N` unique non-null integer PK (`0` `customer` segment `pread`s!)
    let mut out_col_names = vec![
        query.columns[0]
            .alias
            .clone()
            .unwrap_or_else(|| left_key.clone()),
        query.columns[1]
            .alias
            .clone()
            .unwrap_or_else(|| "count".to_string()),
    ];
    if let Some(rc) = rename_cols
        && rc.len() == 2
    {
        out_col_names = rc.to_vec();
    }

    let dense_contiguous_bounds: Option<(i64, i64, usize)> = if left_filters.is_empty()
        && rels[0].rel.total_rows() > 0
        && let Some((lo, hi)) = rels[0].rel.col_nonnull_int_bounds(&left_key)
        && hi >= lo
        && ((hi as i128 - lo as i128 + 1) as usize) == rels[0].rel.total_rows()
        && rels[0].rel.col_is_unique_nonnull_int(&left_key)
    {
        Some((lo, hi, rels[0].rel.total_rows()))
    } else {
        None
    };

    let (min_k, max_k, span_len, left_multiplicity, unique_keys) =
        if let Some((lo, hi, tot)) = dense_contiguous_bounds {
            (lo, hi, tot, Vec::<u16>::new(), Vec::<i64>::new())
        } else {
            let mut l_needed = HashSet::new();
            l_needed.insert(left_key.clone());
            for lf in &left_filters {
                lf.collect_cols(&rels[0].rel, &mut l_needed);
            }
            let l_col_vec: Vec<String> = l_needed.into_iter().collect();
            let l_col_refs: Vec<&str> = l_col_vec.iter().map(String::as_str).collect();
            let n_lsegs = rels[0].rel.num_segments();
            let l_parts: Option<Vec<(Vec<i64>, i64, i64)>> = (0..n_lsegs)
                .into_par_iter()
                .map(|si| {
                    let seg = rels[0].rel.load_segment(si, &l_col_refs)?;
                    let tc = seg.tc();
                    let sel = filter_segment_rows(tc, &left_filters)?;
                    let lk_col = tc.cols.get(&left_key)?;
                    let mut keys = Vec::with_capacity(sel.len());
                    let mut lo = i64::MAX;
                    let mut hi = i64::MIN;
                    for &r_u32 in &sel {
                        if let BVal::Int(k) = read_col_bval(lk_col, r_u32 as usize) {
                            lo = lo.min(k);
                            hi = hi.max(k);
                            keys.push(k);
                        }
                    }
                    Some((keys, lo, hi))
                })
                .collect();
            let l_parts = l_parts?;
            let total_left: usize = l_parts.iter().map(|(v, _, _)| v.len()).sum();

            if total_left == 0 {
                return Some(LeftOuterGroupedCountsRaw {
                    out_col_names,
                    is_dense_contiguous: false,
                    min_k: 0,
                    left_multiplicity: Vec::new(),
                    unique_keys: Vec::new(),
                    counts: Vec::new(),
                });
            }

            let min_k = l_parts.iter().map(|(_, lo, _)| *lo).min().unwrap_or(0);
            let max_k = l_parts.iter().map(|(_, _, hi)| *hi).max().unwrap_or(-1);
            let span = (max_k as i128) - (min_k as i128);
            if !(0..=32_000_000).contains(&span)
                || (span as usize) > total_left.saturating_mul(8).max(4096)
            {
                return None;
            }
            let span_len = (span as usize) + 1;

            let mut mult = vec![0u16; span_len];
            let mut ukeys = Vec::with_capacity(total_left);
            for (part_keys, _, _) in l_parts {
                for k in part_keys {
                    let idx = (k - min_k) as usize;
                    if mult[idx] == 0 {
                        ukeys.push(k);
                    }
                    mult[idx] = mult[idx].saturating_add(1);
                    if mult[idx] == u16::MAX {
                        return None;
                    }
                }
            }
            (min_k, max_k, span_len, mult, ukeys)
        };

    // 2. Stream `right` (`orders` `15M` rows) in parallel with lock-free `AtomicU32` increments!
    let cnt_guaranteed_nonnull =
        cnt_col.eq_ignore_ascii_case(&right_key) || rels[1].rel.col_has_no_nulls(&cnt_col);
    let mut r_needed = HashSet::new();
    r_needed.insert(right_key.clone());
    if !cnt_guaranteed_nonnull {
        r_needed.insert(cnt_col.clone());
    }
    let r_col_vec: Vec<String> = r_needed.into_iter().collect();
    let r_col_refs: Vec<&str> = r_col_vec.iter().map(String::as_str).collect();

    let n_rsegs = rels[1].rel.num_segments();
    let counts: Vec<u32> = if span_len <= 2_097_152 && n_rsegs >= 2 {
        let fused_txt: Option<(&DiskColumnTable, String, Expression)> = match (
            &rels[1].rel,
            right_filters.as_slice(),
        ) {
            (ColRel::Disk(dt), [LocalFilter::Expr(ex)]) => {
                extract_raw_text_filter_col(&rels[1].rel, dt, ex)
                    .map(|tcol| (dt.as_ref(), tcol, ex.clone()))
            }
            _ => None,
        };
        let seg_indices: Vec<usize> = (0..n_rsegs).collect();
        let n_workers = rayon::current_num_threads().clamp(1, 16).min(n_rsegs);
        let chunk_sz = n_rsegs.div_ceil(n_workers).max(1);
        let parts: Option<Vec<Vec<u32>>> = seg_indices
            .par_chunks(chunk_sz)
            .map(|chunk| {
                let mut local_cnts = vec![0u32; span_len];
                let compiled_opt = fused_txt
                    .as_ref()
                    .map(|(_, _, ex)| CompiledRawTextPred::compile(ex));
                let fsst_hint_opt: Option<(&[u8], bool)> = compiled_opt.as_ref().and_then(|cp| {
                    if let CompiledRawTextPred::PercentChain {
                        anchored_start: false,
                        negated,
                        ref tokens,
                        ..
                    } = *cp
                    {
                        tokens.first().filter(|t| t.len() >= 2).map(|&t| (t, negated))
                    } else {
                        None
                    }
                });

                for &si in chunk {
                    if cnt_guaranteed_nonnull
                        && let (Some((dt, tcol, _)), Some(cp)) = (&fused_txt, &compiled_opt)
                    {
                        match dt.accumulate_nonnull_int_counts_where_raw_text(
                            si,
                            &right_key,
                            tcol,
                            fsst_hint_opt,
                            min_k,
                            max_k,
                            &mut local_cnts,
                            |db| cp.eval(db),
                        ) {
                            Ok(true) => continue,
                            Ok(false) => {}
                            Err(_) => return None,
                        }
                    }

                    let opt_seg =
                        rels[1]
                            .rel
                            .load_filtered_segment(si, &r_col_refs, &right_filters)?;
                    let Some((seg, sel)) = opt_seg else {
                        continue;
                    };
                    let tc = seg.tc();
                    let rk_col = tc.cols.get(&right_key)?;
                    if cnt_guaranteed_nonnull {
                        if let Col::Int(ints, nls) = rk_col
                            && nls.is_empty()
                        {
                            for &row_u32 in &sel {
                                let k = ints.at(row_u32 as usize);
                                if k >= min_k && k <= max_k {
                                    local_cnts[(k - min_k) as usize] += 1;
                                }
                            }
                            continue;
                        }
                        for &row_u32 in &sel {
                            if let BVal::Int(k) = read_col_bval(rk_col, row_u32 as usize)
                                && k >= min_k
                                && k <= max_k
                            {
                                local_cnts[(k - min_k) as usize] += 1;
                            }
                        }
                        continue;
                    }
                    let rc_col = tc.cols.get(&cnt_col)?;
                    for &row_u32 in &sel {
                        let row = row_u32 as usize;
                        if let BVal::Int(k) = read_col_bval(rk_col, row)
                            && k >= min_k
                            && k <= max_k
                            && !matches!(read_col_bval(rc_col, row), BVal::Null)
                        {
                            local_cnts[(k - min_k) as usize] += 1;
                        }
                    }
                }
                Some(local_cnts)
            })
            .collect();
        let parts = parts?;
        let mut merged = vec![0u32; span_len];
        merged
            .par_chunks_mut(65_536)
            .enumerate()
            .for_each(|(ci, dst)| {
                let off = ci * 65_536;
                let len = dst.len();
                for p in &parts {
                    let src = &p[off..off + len];
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d += s;
                    }
                }
            });
        merged
    } else {
        let atomic_counts: Vec<std::sync::atomic::AtomicU32> = (0..span_len)
            .into_par_iter()
            .map(|_| std::sync::atomic::AtomicU32::new(0))
            .collect();

        let ok_scan: Vec<bool> = (0..n_rsegs)
            .into_par_iter()
            .map(|si| {
                let Some(opt_seg) = rels[1]
                    .rel
                    .load_filtered_segment(si, &r_col_refs, &right_filters)
                else {
                    return false;
                };
                let Some((seg, sel)) = opt_seg else {
                    return true;
                };
                let tc = seg.tc();
                let Some(rk_col) = tc.cols.get(&right_key) else {
                    return false;
                };
                if cnt_guaranteed_nonnull {
                    if let Col::Int(ints, nls) = rk_col
                        && nls.is_empty()
                    {
                        for &row_u32 in &sel {
                            let k = ints.at(row_u32 as usize);
                            if k >= min_k && k <= max_k {
                                atomic_counts[(k - min_k) as usize]
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                        return true;
                    }
                    for &row_u32 in &sel {
                        if let BVal::Int(k) = read_col_bval(rk_col, row_u32 as usize)
                            && k >= min_k
                            && k <= max_k
                        {
                            atomic_counts[(k - min_k) as usize]
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    return true;
                }
                let Some(rc_col) = tc.cols.get(&cnt_col) else {
                    return false;
                };
                for &row_u32 in &sel {
                    let row = row_u32 as usize;
                    if let BVal::Int(k) = read_col_bval(rk_col, row)
                        && k >= min_k
                        && k <= max_k
                        && !matches!(read_col_bval(rc_col, row), BVal::Null)
                    {
                        atomic_counts[(k - min_k) as usize]
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                true
            })
            .collect();
        if ok_scan.iter().any(|&ok| !ok) {
            return None;
        }
        atomic_counts
            .into_iter()
            .map(std::sync::atomic::AtomicU32::into_inner)
            .collect()
    };

    Some(LeftOuterGroupedCountsRaw {
        out_col_names,
        is_dense_contiguous: dense_contiguous_bounds.is_some(),
        min_k,
        left_multiplicity,
        unique_keys,
        counts,
    })
}

/// Fused Outer-Histogram Fast Path (`TPC-H Q13`: `SELECT c_count, COUNT(*) AS custdist FROM (<left_outer_grouped_count>) GROUP BY c_count ...`).
/// Aggregates `atomic_counts` directly in parallel (`par_chunks(65_536)`) into `[u64; 128]` + overflow `FxHashMap`,
/// eliminating `12 MB` of `TableColumns` allocations and the single-segment outer `GROUP BY` hash scan!
fn try_exec_fused_left_outer_count_histogram(
    outer: &SqlQuery,
    outer_from: &SqlFrom,
    sub: &SqlQuery,
    amorphic: &AmorphicTableStorage,
    cte_rels: &HashMap<String, ColRel>,
) -> Option<(Vec<String>, Vec<Vec<serde_json::Value>>)> {
    if outer.distinct
        || outer.set_op.is_some()
        || outer.where_clause.is_some()
        || outer.having.is_some()
        || outer.group_by.len() != 1
        || outer.columns.len() != 2
    {
        return None;
    }
    if !sub.ctes.is_empty()
        || sub.joins.len() != 1
        || sub.joins[0].join_type != JoinType::Left
        || sub.set_op.is_some()
        || sub.distinct
    {
        return None;
    }
    let sub_alias = outer_from.effective_name();
    let cnt_col_name = sub.columns.get(1)?.alias.as_deref().unwrap_or("count");

    let matches_cnt_col = |e: &Expression| -> bool {
        match e {
            Expression::Column(c) => c.eq_ignore_ascii_case(cnt_col_name),
            Expression::QualifiedColumn { table, column } => {
                table.eq_ignore_ascii_case(sub_alias) && column.eq_ignore_ascii_case(cnt_col_name)
            }
            _ => false,
        }
    };
    let is_count_star_expr = |e: &Expression| -> bool {
        matches!(
            e,
            Expression::Function { name, args }
                if name.eq_ignore_ascii_case("COUNT")
                    && (args.is_empty() || matches!(&args[0], Expression::Wildcard))
        )
    };

    // Match `SELECT c_count, COUNT(*)` (or `SELECT COUNT(*), c_count`)
    let (cnt_out_idx, freq_out_idx) =
        if matches_cnt_col(&outer.columns[0].expr) && is_count_star_expr(&outer.columns[1].expr) {
            (0usize, 1usize)
        } else if is_count_star_expr(&outer.columns[0].expr)
            && matches_cnt_col(&outer.columns[1].expr)
        {
            (1usize, 0usize)
        } else {
            return None;
        };

    // Verify `GROUP BY` matches `c_count` (column, alias, or 1-based ordinal)
    let grp_ok = match &outer.group_by[0] {
        Expression::Literal(AstValue::Int(n)) => (*n as usize) == cnt_out_idx + 1,
        other => {
            matches_cnt_col(other)
                || outer.columns[cnt_out_idx]
                    .alias
                    .as_deref()
                    .is_some_and(|al| matches!(other, Expression::Column(c) if c.eq_ignore_ascii_case(al)))
        }
    };
    if !grp_ok {
        return None;
    }

    // Parse `ORDER BY` specs on `(cnt_val, freq_val)`
    let mut order_specs: Vec<(usize, bool)> = Vec::with_capacity(outer.order_by.len());
    for ob in &outer.order_by {
        let col_pos = match &ob.expr {
            Expression::Literal(AstValue::Int(1)) => 0usize,
            Expression::Literal(AstValue::Int(2)) => 1usize,
            other if matches_cnt_col(other) => cnt_out_idx,
            other if is_count_star_expr(other) => freq_out_idx,
            Expression::Column(c) => {
                if outer.columns[0]
                    .alias
                    .as_deref()
                    .is_some_and(|al| c.eq_ignore_ascii_case(al))
                {
                    0usize
                } else if outer.columns[1]
                    .alias
                    .as_deref()
                    .is_some_and(|al| c.eq_ignore_ascii_case(al))
                {
                    1usize
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        order_specs.push((col_pos, ob.descending));
    }

    let raw = compute_left_outer_grouped_counts_raw(sub, None, amorphic, cte_rels)?;
    let mut small_hist = [0u64; 128];
    let mut big_hist: rustc_hash::FxHashMap<i64, u64> = rustc_hash::FxHashMap::default();

    if raw.is_dense_contiguous {
        let partials: Vec<([u64; 128], rustc_hash::FxHashMap<i64, u64>)> = raw
            .counts
            .par_chunks(65_536)
            .map(|chunk| {
                let mut loc_small = [0u64; 128];
                let mut loc_big: rustc_hash::FxHashMap<i64, u64> = rustc_hash::FxHashMap::default();
                for &cv in chunk {
                    let c = cv as usize;
                    if c < 128 {
                        loc_small[c] += 1;
                    } else {
                        *loc_big.entry(c as i64).or_insert(0) += 1;
                    }
                }
                (loc_small, loc_big)
            })
            .collect();
        for (ls, lb) in partials {
            for i in 0..128 {
                small_hist[i] += ls[i];
            }
            for (k, v) in lb {
                *big_hist.entry(k).or_insert(0) += v;
            }
        }
    } else if !raw.unique_keys.is_empty() {
        let partials: Vec<([u64; 128], rustc_hash::FxHashMap<i64, u64>)> = raw
            .unique_keys
            .par_chunks(65_536)
            .map(|chunk| {
                let mut loc_small = [0u64; 128];
                let mut loc_big: rustc_hash::FxHashMap<i64, u64> = rustc_hash::FxHashMap::default();
                for &k in chunk {
                    let idx = (k - raw.min_k) as usize;
                    let mult = raw.left_multiplicity[idx] as i64;
                    let rc = raw.counts[idx] as i64;
                    let c = mult * rc;
                    if (0..128).contains(&c) {
                        loc_small[c as usize] += 1;
                    } else {
                        *loc_big.entry(c).or_insert(0) += 1;
                    }
                }
                (loc_small, loc_big)
            })
            .collect();
        for (ls, lb) in partials {
            for i in 0..128 {
                small_hist[i] += ls[i];
            }
            for (k, v) in lb {
                *big_hist.entry(k).or_insert(0) += v;
            }
        }
    }

    let mut pairs: Vec<[i64; 2]> = Vec::with_capacity(64 + big_hist.len());
    for (c, &freq) in small_hist.iter().enumerate() {
        if freq > 0 {
            let mut row = [0i64; 2];
            row[cnt_out_idx] = c as i64;
            row[freq_out_idx] = freq as i64;
            pairs.push(row);
        }
    }
    for (c, freq) in big_hist {
        if freq > 0 {
            let mut row = [0i64; 2];
            row[cnt_out_idx] = c;
            row[freq_out_idx] = freq as i64;
            pairs.push(row);
        }
    }

    if !order_specs.is_empty() {
        pairs.sort_unstable_by(|a, b| {
            for &(ci, desc) in &order_specs {
                let ord = a[ci].cmp(&b[ci]);
                let ord = if desc { ord.reverse() } else { ord };
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            Ordering::Equal
        });
    }

    let out_names: Vec<String> = outer
        .columns
        .iter()
        .enumerate()
        .map(|(i, sc)| {
            sc.alias.clone().unwrap_or_else(|| {
                if i == cnt_out_idx {
                    cnt_col_name.to_string()
                } else {
                    "count".to_string()
                }
            })
        })
        .collect();
    let off = outer.offset.unwrap_or(0);
    let end = outer
        .limit
        .map(|l| off.saturating_add(l))
        .unwrap_or(usize::MAX)
        .min(pairs.len());
    let json_rows: Vec<Vec<serde_json::Value>> = pairs[off.min(end)..end]
        .iter()
        .map(|r| vec![serde_json::json!(r[0]), serde_json::json!(r[1])])
        .collect();
    Some((out_names, json_rows))
}

/// Zero-JSON parallel atomic `LEFT OUTER JOIN` grouped count directly producing `TableColumns`
/// (`Q13`: `SELECT c_custkey, COUNT(o_orderkey) FROM customer LEFT OUTER JOIN orders ... GROUP BY c_custkey`).
/// Eliminates `34` `FxHashMap` builds and `1,500,000` `Vec<serde_json::Value>` intermediate heap allocations!
fn exec_left_outer_grouped_to_tc(
    query: &SqlQuery,
    rename_cols: Option<&[String]>,
    amorphic: &AmorphicTableStorage,
    cte_rels: &HashMap<String, ColRel>,
) -> Option<TableColumns> {
    let raw = compute_left_outer_grouped_counts_raw(query, rename_cols, amorphic, cte_rels)?;
    let out_col_names = raw.out_col_names;
    if raw.is_dense_contiguous {
        let n_groups = raw.counts.len();
        let min_k = raw.min_k;
        let max_k = min_k + (n_groups as i64) - 1;
        let keys_col = if min_k >= i32::MIN as i64 && max_k <= i32::MAX as i64 {
            let kv: Vec<i32> = (0..n_groups)
                .into_par_iter()
                .map(|i| (min_k + i as i64) as i32)
                .collect();
            Col::Int(crate::columnar_exec::Ints::I32(kv), Vec::new())
        } else {
            let kv: Vec<i64> = (0..n_groups)
                .into_par_iter()
                .map(|i| min_k + i as i64)
                .collect();
            Col::Int(crate::columnar_exec::Ints::I64(kv), Vec::new())
        };
        let counts_i32: Vec<i32> = raw
            .counts
            .into_par_iter()
            .map(|c| c as i32)
            .collect();
        let mut tc = TableColumns::empty_with_len(n_groups, out_col_names.clone());
        tc.insert_decoded_columns(
            n_groups,
            vec![
                (out_col_names[0].clone(), keys_col),
                (
                    out_col_names[1].clone(),
                    Col::Int(crate::columnar_exec::Ints::I32(counts_i32), Vec::new()),
                ),
            ],
        );
        return Some(tc);
    }

    if raw.unique_keys.is_empty() {
        let mut tc = TableColumns::empty_with_len(0, out_col_names.clone());
        tc.insert_decoded_columns(
            0,
            vec![
                (
                    out_col_names[0].clone(),
                    Col::Int(crate::columnar_exec::Ints::I64(Vec::new()), Vec::new()),
                ),
                (
                    out_col_names[1].clone(),
                    Col::Int(crate::columnar_exec::Ints::I64(Vec::new()), Vec::new()),
                ),
            ],
        );
        return Some(tc);
    }

    let n_groups = raw.unique_keys.len();
    let counts_vec: Vec<i64> = raw
        .unique_keys
        .par_iter()
        .map(|&k| {
            let idx = (k - raw.min_k) as usize;
            let mult = raw.left_multiplicity[idx] as i64;
            let rc = raw.counts[idx] as i64;
            mult * rc
        })
        .collect();

    let mut tc = TableColumns::empty_with_len(n_groups, out_col_names.clone());
    tc.insert_decoded_columns(
        n_groups,
        vec![
            (
                out_col_names[0].clone(),
                Col::Int(crate::columnar_exec::Ints::I64(raw.unique_keys), Vec::new()),
            ),
            (
                out_col_names[1].clone(),
                Col::Int(crate::columnar_exec::Ints::I64(counts_vec), Vec::new()),
            ),
        ],
    );
    Some(tc)
}

fn exec_left_outer_grouped(
    query: &SqlQuery,
    amorphic: &AmorphicTableStorage,
    cte_rels: &HashMap<String, ColRel>,
) -> Option<(Vec<String>, Vec<Vec<serde_json::Value>>)> {
    // Supports `SELECT a.k, COUNT(b.col) FROM A LEFT OUTER JOIN B ON a.k = b.k [AND P(B)] [WHERE P(A)] GROUP BY a.k` (`Q13`)
    if query.having.is_some() || !query.order_by.is_empty() || query.limit.is_some() {
        return None;
    }
    let from = query.from.as_ref()?;
    let left_tbl = from.table_name()?;
    let join = &query.joins[0];
    let left_entry = RelEntry {
        alias: from.alias.clone().unwrap_or_else(|| left_tbl.to_string()),
        table: left_tbl.to_string(),
        rel: load_rel(left_tbl, amorphic, cte_rels)?,
    };
    let right_entry = RelEntry {
        alias: join.alias.clone().unwrap_or_else(|| join.table.clone()),
        table: join.table.clone(),
        rel: load_rel(&join.table, amorphic, cte_rels)?,
    };
    let rels = [left_entry, right_entry];

    let cond = join.condition.as_ref()?;
    let mut on_conjs = Vec::new();
    split_and_owned(cond, &mut on_conjs);
    let mut join_pair: Option<(String, String)> = None;
    let mut right_filters: Vec<LocalFilter> = Vec::new();

    for c in on_conjs {
        if let Expression::Binary {
            ref left,
            op: Operator::Eq,
            ref right,
        } = c
            && let (Some((ra, ca)), Some((rb, cb))) =
                (resolve_rel_col(&rels, left), resolve_rel_col(&rels, right))
            && ra != rb
        {
            let (lc, rc) = if ra == 0 { (ca, cb) } else { (cb, ca) };
            if rels[0].rel.col_is_int(&lc) && rels[1].rel.col_is_int(&rc) && join_pair.is_none() {
                join_pair = Some((lc, rc));
                continue;
            }
        }
        let mut touched = HashSet::new();
        if expr_referenced_rels(&c, &rels, &mut touched)
            && touched.len() == 1
            && touched.contains(&1)
        {
            right_filters.push(LocalFilter::Expr(c));
        } else {
            return None;
        }
    }
    let (left_key, right_key) = join_pair?;

    let mut left_filters: Vec<LocalFilter> = Vec::new();
    if let Some(ref w) = query.where_clause {
        let mut wconjs = Vec::new();
        split_and_owned(w, &mut wconjs);
        for wc in wconjs {
            let mut touched = HashSet::new();
            if expr_referenced_rels(&wc, &rels, &mut touched)
                && touched.len() == 1
                && touched.contains(&0)
            {
                left_filters.push(LocalFilter::Expr(wc));
            } else {
                return None;
            }
        }
    }

    if query.group_by.len() != 1 || query.columns.len() != 2 {
        return None;
    }
    let (g_ri, g_col) = resolve_rel_col(&rels, &query.group_by[0])?;
    if g_ri != 0 || !g_col.eq_ignore_ascii_case(&left_key) {
        return None;
    }
    let (c0_ri, c0_col) = resolve_rel_col(&rels, &query.columns[0].expr)?;
    if c0_ri != 0 || !c0_col.eq_ignore_ascii_case(&left_key) {
        return None;
    }
    let Expression::Function {
        name: fn_name,
        args: fn_args,
    } = &query.columns[1].expr
    else {
        return None;
    };
    if !fn_name.eq_ignore_ascii_case("COUNT") || fn_args.len() != 1 {
        return None;
    }
    let (cnt_ri, cnt_col) = resolve_rel_col(&rels, &fn_args[0])?;
    if cnt_ri != 1 {
        return None;
    }

    // Stream right relation (`orders`) in parallel, counting non-null `cnt_col` per `right_key`!
    let mut r_needed = HashSet::new();
    r_needed.insert(right_key.clone());
    r_needed.insert(cnt_col.clone());
    for rf in &right_filters {
        rf.collect_cols(&rels[1].rel, &mut r_needed);
    }
    let r_col_vec: Vec<String> = r_needed.into_iter().collect();
    let r_col_refs: Vec<&str> = r_col_vec.iter().map(String::as_str).collect();

    let n_rsegs = rels[1].rel.num_segments();
    let part_maps: Option<Vec<FxMap<i64, i64>>> = (0..n_rsegs)
        .into_par_iter()
        .map(|si| {
            let seg = rels[1].rel.load_segment(si, &r_col_refs)?;
            let tc = seg.tc();
            let sel = filter_segment_rows(tc, &right_filters)?;
            let rk_col = tc.cols.get(&right_key)?;
            let rc_col = tc.cols.get(&cnt_col)?;
            let mut m: FxMap<i64, i64> = FxMap::default();
            for &row_u32 in &sel {
                let row = row_u32 as usize;
                if let BVal::Int(k) = read_col_bval(rk_col, row)
                    && !matches!(read_col_bval(rc_col, row), BVal::Null)
                {
                    *m.entry(k).or_insert(0) += 1;
                }
            }
            Some(m)
        })
        .collect();

    let mut right_counts: FxMap<i64, i64> = FxMap::default();
    for pm in part_maps? {
        for (k, c) in pm {
            *right_counts.entry(k).or_insert(0) += c;
        }
    }

    // Stream left relation (`customer`) and accumulate per `left_key`
    let mut l_needed = HashSet::new();
    l_needed.insert(left_key.clone());
    for lf in &left_filters {
        lf.collect_cols(&rels[0].rel, &mut l_needed);
    }
    let l_col_vec: Vec<String> = l_needed.into_iter().collect();
    let l_col_refs: Vec<&str> = l_col_vec.iter().map(String::as_str).collect();

    let mut left_groups: FxMap<i64, i64> = FxMap::default();
    for si in 0..rels[0].rel.num_segments() {
        let seg = rels[0].rel.load_segment(si, &l_col_refs)?;
        let tc = seg.tc();
        let sel = filter_segment_rows(tc, &left_filters)?;
        let lk_col = tc.cols.get(&left_key)?;
        for &row_u32 in &sel {
            if let BVal::Int(k) = read_col_bval(lk_col, row_u32 as usize) {
                let add_c = right_counts.get(&k).copied().unwrap_or(0);
                *left_groups.entry(k).or_insert(0) += add_c;
            }
        }
    }

    let out_cols = vec![
        query.columns[0]
            .alias
            .clone()
            .unwrap_or_else(|| left_key.clone()),
        query.columns[1]
            .alias
            .clone()
            .unwrap_or_else(|| "count".to_string()),
    ];
    let rows: Vec<Vec<serde_json::Value>> = left_groups
        .into_iter()
        .map(|(k, c)| {
            vec![
                serde_json::Value::Number(serde_json::Number::from(k)),
                serde_json::Value::Number(serde_json::Number::from(c)),
            ]
        })
        .collect();
    Some((out_cols, rows))
}

fn expr_refs_outer(expr: &Expression, inner_rels: &[RelEntry], outer_rels: &[RelEntry]) -> bool {
    match expr {
        Expression::Column(_) | Expression::QualifiedColumn { .. } => {
            resolve_rel_col(inner_rels, expr).is_none()
                && resolve_rel_col(outer_rels, expr).is_some()
        }
        Expression::Binary { left, right, .. } => {
            expr_refs_outer(left, inner_rels, outer_rels)
                || expr_refs_outer(right, inner_rels, outer_rels)
        }
        Expression::Unary { expr: x, .. }
        | Expression::IsNull { expr: x, .. }
        | Expression::Like { expr: x, .. }
        | Expression::Cast { expr: x, .. } => expr_refs_outer(x, inner_rels, outer_rels),
        Expression::Function { args, .. } => args
            .iter()
            .any(|a| expr_refs_outer(a, inner_rels, outer_rels)),
        Expression::Case {
            operand,
            when_clauses,
            else_clause,
        } => {
            operand
                .as_deref()
                .is_some_and(|o| expr_refs_outer(o, inner_rels, outer_rels))
                || when_clauses.iter().any(|(w, t)| {
                    expr_refs_outer(w, inner_rels, outer_rels)
                        || expr_refs_outer(t, inner_rels, outer_rels)
                })
                || else_clause
                    .as_deref()
                    .is_some_and(|el| expr_refs_outer(el, inner_rels, outer_rels))
        }
        Expression::In { expr: x, list, .. } => {
            expr_refs_outer(x, inner_rels, outer_rels)
                || list
                    .iter()
                    .any(|i| expr_refs_outer(i, inner_rels, outer_rels))
        }
        Expression::Between {
            expr: x, low, high, ..
        } => {
            expr_refs_outer(x, inner_rels, outer_rels)
                || expr_refs_outer(low, inner_rels, outer_rels)
                || expr_refs_outer(high, inner_rels, outer_rels)
        }
        _ => false,
    }
}

fn subquery_rels(
    sub: &SqlQuery,
    amorphic: &AmorphicTableStorage,
    cte_rels: &HashMap<String, ColRel>,
) -> Option<Vec<RelEntry>> {
    let from = sub.from.as_ref()?;
    let base_tbl = from.table_name()?;
    let mut rels = Vec::with_capacity(1 + sub.joins.len());
    rels.push(RelEntry {
        alias: from.alias.clone().unwrap_or_else(|| base_tbl.to_string()),
        table: base_tbl.to_string(),
        rel: load_rel(base_tbl, amorphic, cte_rels)?,
    });
    for j in &sub.joins {
        rels.push(RelEntry {
            alias: j.alias.clone().unwrap_or_else(|| j.table.clone()),
            table: j.table.clone(),
            rel: load_rel(&j.table, amorphic, cte_rels)?,
        });
    }
    Some(rels)
}

fn eval_uncorrelated_scalar_subquery(
    sub_ast: &AstQuery,
    outer_rels: &[RelEntry],
    amorphic: &AmorphicTableStorage,
    cte_rels: &HashMap<String, ColRel>,
) -> Option<Expression> {
    let sub_sql = ast_query_to_sql_query(sub_ast)?;
    let inner_rels = subquery_rels(&sub_sql, amorphic, cte_rels)?;
    if sub_sql
        .where_clause
        .as_ref()
        .is_some_and(|w| expr_refs_outer(w, &inner_rels, outer_rels))
    {
        return None;
    }
    let (_, rows) = exec_core_query(&sub_sql, amorphic, cte_rels)?;
    let cell = rows.first().and_then(|r| r.first())?;
    match cell {
        serde_json::Value::Null => Some(Expression::Literal(AstValue::Null)),
        serde_json::Value::Bool(b) => Some(Expression::Literal(AstValue::Bool(*b))),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Some(Expression::Literal(AstValue::Int(i)))
            } else {
                Some(Expression::Literal(AstValue::Float(n.as_f64()?)))
            }
        }
        serde_json::Value::String(s) => Some(Expression::Literal(AstValue::String(s.clone()))),
        _ => None,
    }
}

fn resolve_uncorrelated_subqueries_in_expr(
    expr: &Expression,
    outer_rels: &[RelEntry],
    amorphic: &AmorphicTableStorage,
    cte_rels: &HashMap<String, ColRel>,
) -> Option<Expression> {
    match expr {
        Expression::Subquery(sq) => {
            eval_uncorrelated_scalar_subquery(sq, outer_rels, amorphic, cte_rels)
        }
        Expression::Binary { left, op, right } => Some(Expression::Binary {
            left: Box::new(resolve_uncorrelated_subqueries_in_expr(
                left, outer_rels, amorphic, cte_rels,
            )?),
            op: *op,
            right: Box::new(resolve_uncorrelated_subqueries_in_expr(
                right, outer_rels, amorphic, cte_rels,
            )?),
        }),
        Expression::Unary { op, expr: inner } => Some(Expression::Unary {
            op: *op,
            expr: Box::new(resolve_uncorrelated_subqueries_in_expr(
                inner, outer_rels, amorphic, cte_rels,
            )?),
        }),
        Expression::Exists(_) => None,
        other => Some(other.clone()),
    }
}

/// Compute selective surviving integer key set for `(outer_ri, outer_col)` if `outer_ri`
/// (or an equi-joined neighbor) has local filters (`Q02`, `Q17`, `Q20`, `Q21`)!
fn try_compute_outer_domain_set(
    outer_ri: usize,
    outer_col: &str,
    outer_rels: &[RelEntry],
    equi_edges: &[((usize, String), (usize, String))],
    local_filters: &[Vec<LocalFilter>],
) -> Option<IntKeySet> {
    const MAX_DOMAIN_SCAN_ROWS: usize = 65_000_000;
    let est_effective_rows = |ri: usize| -> usize {
        let total = outer_rels[ri].rel.total_rows();
        let mut est = total;
        for lf in &local_filters[ri] {
            match lf {
                LocalFilter::KeyIn {
                    set,
                    negated: false,
                    ..
                } => {
                    // Selective dimension semi-join (`Q21`: `l_suppkey IN {4,000}` on `60M` `lineitem` -> ~4%!)
                    let klen = set.estimated_len();
                    if klen <= 50_000 && total >= 1_000_000 {
                        est = est.min(total / 16);
                    } else {
                        est = est.min(klen.saturating_mul(4).max(1));
                    }
                }
                LocalFilter::Expr(_) | LocalFilter::NeqExists { .. } => {
                    est = (est / 2).max(1);
                }
                _ => {}
            }
        }
        est
    };
    let mut best: Option<(usize, String, usize)> = None;
    let mut consider = |ri: usize, col: &str| {
        if !local_filters[ri].is_empty() {
            let nrows = outer_rels[ri].rel.total_rows();
            let eff = est_effective_rows(ri);
            if nrows <= MAX_DOMAIN_SCAN_ROWS && best.as_ref().is_none_or(|b| eff < b.2) {
                best = Some((ri, col.to_string(), eff));
            }
        }
    };
    consider(outer_ri, outer_col);
    for ((ra, ca), (rb, cb)) in equi_edges {
        if *ra == outer_ri && ca.eq_ignore_ascii_case(outer_col) {
            consider(*rb, cb);
        } else if *rb == outer_ri && cb.eq_ignore_ascii_case(outer_col) {
            consider(*ra, ca);
        }
    }
    let (ri, kcol, _) = best?;
    scan_distinct_int_keys(&outer_rels[ri].rel, &kcol, &local_filters[ri])
}

fn set_atomic_bit_ttas(
    atomic_words: &[std::sync::atomic::AtomicU64],
    base_lo: i64,
    k: i64,
) {
    let bit = (k - base_lo) as usize;
    let w_idx = bit >> 6;
    let mask = 1u64 << (bit & 63);
    let aw = &atomic_words[w_idx];
    if (aw.load(std::sync::atomic::Ordering::Relaxed) & mask) == 0 {
        aw.fetch_or(mask, std::sync::atomic::Ordering::Relaxed);
    }
}

fn scan_distinct_int_keys(
    rel: &ColRel,
    key_col: &str,
    filters: &[LocalFilter],
) -> Option<IntKeySet> {
    let resolved_k = rel.resolve_col_name(key_col)?;
    let col_refs: [&str; 1] = [resolved_k.as_str()];
    let n_segs = rel.num_segments();

    if let Some((lo, hi)) = rel.col_int_bounds_any(&resolved_k) {
        let span = (hi as i128) - (lo as i128);
        if (0..=64_000_000).contains(&span) {
            let nwords = ((span as usize) + 64) / 64;
            let atomic_words: Vec<std::sync::atomic::AtomicU64> = (0..nwords)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect();
            let any_err = std::sync::atomic::AtomicBool::new(false);
            (0..n_segs).into_par_iter().for_each(|si| {
                if any_err.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                if filters.is_empty() {
                    let Some(seg) = rel.load_segment(si, &col_refs) else {
                        any_err.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    };
                    let tc = seg.tc();
                    if tc.len == 0 {
                        return;
                    }
                    let Some(Col::Int(ints, nulls)) = tc.cols.get(&resolved_k) else {
                        any_err.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    };
                    if nulls.is_empty() {
                        match ints {
                            Ints::I32(sl) => {
                                for &v in sl.iter().take(tc.len) {
                                    set_atomic_bit_ttas(&atomic_words, lo, v as i64);
                                }
                            }
                            Ints::I64(sl) => {
                                for &v in sl.iter().take(tc.len) {
                                    set_atomic_bit_ttas(&atomic_words, lo, v);
                                }
                            }
                            Ints::I16(sl) => {
                                for &v in sl.iter().take(tc.len) {
                                    set_atomic_bit_ttas(&atomic_words, lo, v as i64);
                                }
                            }
                            Ints::I8(sl) => {
                                for &v in sl.iter().take(tc.len) {
                                    set_atomic_bit_ttas(&atomic_words, lo, v as i64);
                                }
                            }
                        }
                    } else {
                        for ri in 0..tc.len {
                            if !nl(nulls, ri) {
                                set_atomic_bit_ttas(&atomic_words, lo, ints.at(ri));
                            }
                        }
                    }
                } else {
                    let Some(loaded) = rel.load_filtered_segment(si, &col_refs, filters) else {
                        any_err.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    };
                    let Some((seg, sel)) = loaded else {
                        return;
                    };
                    let Some(Col::Int(ints, nulls)) = seg.tc().cols.get(&resolved_k) else {
                        any_err.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    };
                    if nulls.is_empty() {
                        for &r in &sel {
                            set_atomic_bit_ttas(&atomic_words, lo, ints.at(r as usize));
                        }
                    } else {
                        for &r in &sel {
                            let ri = r as usize;
                            if !nl(nulls, ri) {
                                set_atomic_bit_ttas(&atomic_words, lo, ints.at(ri));
                            }
                        }
                    }
                }
            });
            if !any_err.load(std::sync::atomic::Ordering::Relaxed) {
                return Some(IntKeySet::Dense(Arc::new(DenseKeyBits::from_atomic_words(
                    lo,
                    atomic_words,
                ))));
            }
        }
    }

    let parts: Option<Vec<Vec<i64>>> = (0..n_segs)
        .into_par_iter()
        .map(|si| {
            let Some((seg, sel)) = rel.load_filtered_segment(si, &col_refs, filters)? else {
                return Some(Vec::new());
            };
            let tc = seg.tc();
            let kc = tc.cols.get(&resolved_k)?;
            let mut v = Vec::with_capacity(sel.len());
            for &r in &sel {
                if let BVal::Int(k) = read_col_bval(kc, r as usize) {
                    v.push(k);
                }
            }
            Some(v)
        })
        .collect();
    let mut all = Vec::new();
    for p in parts? {
        all.extend(p);
    }
    Some(IntKeySet::from_vec(all))
}

/// Extract multiple distinct integer join-key columns from `rel` in ONE parallel segment pass
/// (eliminating double/triple scans of multi-FK tables like `orders` in `Q05`/`Q03`!).
fn scan_distinct_int_keys_multi(
    rel: &ColRel,
    key_cols: &[String],
    filters: &[LocalFilter],
) -> Option<Vec<IntKeySet>> {
    let resolved: Vec<String> = key_cols
        .iter()
        .map(|kc| rel.resolve_col_name(kc))
        .collect::<Option<Vec<_>>>()?;
    let col_refs: Vec<&str> = resolved.iter().map(String::as_str).collect();
    let m = resolved.len();
    let n_segs = rel.num_segments();

    let all_bounds: Option<Vec<(i64, usize)>> = resolved
        .iter()
        .map(|rk| {
            let (lo, hi) = rel.col_int_bounds_any(rk)?;
            let span = (hi as i128) - (lo as i128);
            (0..=64_000_000)
                .contains(&span)
                .then_some((lo, ((span as usize) + 64) / 64))
        })
        .collect();
    if let Some(bounds) = all_bounds {
        let multi_words: Vec<Vec<std::sync::atomic::AtomicU64>> = bounds
            .iter()
            .map(|&(_, nw)| {
                (0..nw)
                    .map(|_| std::sync::atomic::AtomicU64::new(0))
                    .collect()
            })
            .collect();
        let any_err = std::sync::atomic::AtomicBool::new(false);
        (0..n_segs).into_par_iter().for_each(|si| {
            if any_err.load(std::sync::atomic::Ordering::Relaxed) {
                return;
            }
            let Some(loaded) = rel.load_filtered_segment(si, &col_refs, filters) else {
                any_err.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            };
            let Some((seg, sel)) = loaded else {
                return;
            };
            let tc = seg.tc();
            for (ci, rk) in resolved.iter().enumerate() {
                let Some(Col::Int(ints, nulls)) = tc.cols.get(rk) else {
                    any_err.store(true, std::sync::atomic::Ordering::Relaxed);
                    return;
                };
                let lo = bounds[ci].0;
                let aw_slice = &multi_words[ci];
                if nulls.is_empty() {
                    for &r in &sel {
                        set_atomic_bit_ttas(aw_slice, lo, ints.at(r as usize));
                    }
                } else {
                    for &r in &sel {
                        let ri = r as usize;
                        if !nl(nulls, ri) {
                            set_atomic_bit_ttas(aw_slice, lo, ints.at(ri));
                        }
                    }
                }
            }
        });
        if !any_err.load(std::sync::atomic::Ordering::Relaxed) {
            return Some(
                bounds
                    .into_iter()
                    .zip(multi_words)
                    .map(|((lo, _), aw)| {
                        IntKeySet::Dense(Arc::new(DenseKeyBits::from_atomic_words(lo, aw)))
                    })
                    .collect(),
            );
        }
    }

    let parts: Option<Vec<Vec<Vec<i64>>>> = (0..n_segs)
        .into_par_iter()
        .map(|si| {
            let Some((seg, sel)) = rel.load_filtered_segment(si, &col_refs, filters)? else {
                return Some(vec![Vec::new(); m]);
            };
            let tc = seg.tc();
            let kcols: Vec<&Col> = resolved
                .iter()
                .map(|rk| tc.cols.get(rk))
                .collect::<Option<Vec<_>>>()?;
            let mut seg_vecs: Vec<Vec<i64>> =
                (0..m).map(|_| Vec::with_capacity(sel.len())).collect();
            for &r in &sel {
                let ri = r as usize;
                for (ci, &kc) in kcols.iter().enumerate() {
                    if let BVal::Int(k) = read_col_bval(kc, ri) {
                        seg_vecs[ci].push(k);
                    }
                }
            }
            Some(seg_vecs)
        })
        .collect();
    let mut merged: Vec<Vec<i64>> = (0..m).map(|_| Vec::new()).collect();
    for seg_part in parts? {
        for (ci, pv) in seg_part.into_iter().enumerate() {
            merged[ci].extend(pv);
        }
    }
    Some(merged.into_iter().map(IntKeySet::from_vec).collect())
}

/// Collect resolved column names on `target_ri` referenced by `expr` (`false` if wildcard/subquery).
fn collect_rel_cols_in_expr(
    expr: &Expression,
    target_ri: usize,
    rels: &[RelEntry],
    select_aliases: &[Option<String>],
    inside_fn: bool,
    out: &mut HashSet<String>,
) -> bool {
    match expr {
        Expression::Literal(_) => true,
        Expression::Wildcard if inside_fn => true,
        Expression::Column(c)
            if select_aliases
                .iter()
                .flatten()
                .any(|al| al.eq_ignore_ascii_case(c)) =>
        {
            true
        }
        Expression::Column(_) | Expression::QualifiedColumn { .. } => {
            if let Some((ri, real_c)) = resolve_rel_col(rels, expr) {
                if ri == target_ri {
                    out.insert(real_c);
                }
                true
            } else {
                false
            }
        }
        Expression::Binary { left, right, .. } => {
            collect_rel_cols_in_expr(left, target_ri, rels, select_aliases, inside_fn, out)
                && collect_rel_cols_in_expr(right, target_ri, rels, select_aliases, inside_fn, out)
        }
        Expression::Unary { expr: x, .. }
        | Expression::IsNull { expr: x, .. }
        | Expression::Like { expr: x, .. }
        | Expression::Cast { expr: x, .. } => {
            collect_rel_cols_in_expr(x, target_ri, rels, select_aliases, inside_fn, out)
        }
        Expression::Function { args, .. } => args
            .iter()
            .all(|a| collect_rel_cols_in_expr(a, target_ri, rels, select_aliases, true, out)),
        Expression::Case {
            operand,
            when_clauses,
            else_clause,
        } => {
            operand.as_deref().is_none_or(|o| {
                collect_rel_cols_in_expr(o, target_ri, rels, select_aliases, inside_fn, out)
            }) && when_clauses.iter().all(|(w, t)| {
                collect_rel_cols_in_expr(w, target_ri, rels, select_aliases, inside_fn, out)
                    && collect_rel_cols_in_expr(t, target_ri, rels, select_aliases, inside_fn, out)
            }) && else_clause.as_deref().is_none_or(|el| {
                collect_rel_cols_in_expr(el, target_ri, rels, select_aliases, inside_fn, out)
            })
        }
        Expression::In { expr: x, list, .. } => {
            collect_rel_cols_in_expr(x, target_ri, rels, select_aliases, inside_fn, out)
                && list.iter().all(|i| {
                    collect_rel_cols_in_expr(i, target_ri, rels, select_aliases, inside_fn, out)
                })
        }
        Expression::Between {
            expr: x, low, high, ..
        } => {
            collect_rel_cols_in_expr(x, target_ri, rels, select_aliases, inside_fn, out)
                && collect_rel_cols_in_expr(low, target_ri, rels, select_aliases, inside_fn, out)
                && collect_rel_cols_in_expr(high, target_ri, rels, select_aliases, inside_fn, out)
        }
        _ => false,
    }
}

/// Fuse two correlated `EXISTS` / `NOT EXISTS` subqueries over the same inner table and same
/// `(eq_col, ne_col)` correlation pair (`Q21`: `EXISTS l2` + `NOT EXISTS l3` over 60M-row `lineitem`!)
/// into a single outer domain precomputation + single parallel `.jcol` scan!
#[allow(clippy::too_many_arguments)]
fn try_decorrelate_fused_neq_exists_pair(
    conj_a: &Expression,
    conj_b: &Expression,
    outer_query: &SqlQuery,
    resolved_having: Option<&Expression>,
    residual_conjs: &[Expression],
    only_two_subq: bool,
    outer_rels: &mut [RelEntry],
    equi_edges: &[((usize, String), (usize, String))],
    local_filters: &mut [Vec<LocalFilter>],
    amorphic: &AmorphicTableStorage,
    cte_rels: &HashMap<String, ColRel>,
) -> Option<()> {
    struct ParsedNeq {
        is_not: bool,
        table_lower: String,
        inner_rel: ColRel,
        in_eq_col: String,
        out_ri: usize,
        out_eq_col: String,
        in_ne_col: String,
        out_ne_col: String,
        inner_filters: Vec<LocalFilter>,
    }

    let parse_one = |conj: &Expression| -> Option<ParsedNeq> {
        let (sq, is_not) = match conj {
            Expression::Exists(sq) => (sq.as_ref(), false),
            Expression::Unary {
                op: UnaryOperator::Not,
                expr: inner,
            } => match inner.as_ref() {
                Expression::Exists(sq) => (sq.as_ref(), true),
                _ => return None,
            },
            _ => return None,
        };
        let sub_sql = ast_query_to_sql_query(sq)?;
        if !sub_sql.joins.is_empty() || !sub_sql.group_by.is_empty() {
            return None;
        }
        let inner_rels = subquery_rels(&sub_sql, amorphic, cte_rels)?;
        if inner_rels.len() != 1 {
            return None;
        }
        let table_lower = inner_rels[0].table.to_ascii_lowercase();
        let inner_rel = inner_rels[0].rel.clone();
        let mut sub_conjs = Vec::new();
        if let Some(ref w) = sub_sql.where_clause {
            split_and_owned(w, &mut sub_conjs);
        }
        let mut eq_corr: Option<(String, usize, String)> = None;
        let mut ne_corr: Option<(String, usize, String)> = None;
        let mut inner_filters: Vec<LocalFilter> = Vec::new();
        for sc in sub_conjs {
            if !expr_refs_outer(&sc, &inner_rels, outer_rels) {
                inner_filters.push(LocalFilter::Expr(sc));
                continue;
            }
            let Expression::Binary {
                ref left,
                op: op @ (Operator::Eq | Operator::Ne),
                ref right,
            } = sc
            else {
                return None;
            };
            let pair = if let (Some((_, ic)), Some((ori, oc))) = (
                resolve_rel_col(&inner_rels, left),
                resolve_rel_col(outer_rels, right),
            ) {
                Some((ic, ori, oc))
            } else if let (Some((_, ic)), Some((ori, oc))) = (
                resolve_rel_col(&inner_rels, right),
                resolve_rel_col(outer_rels, left),
            ) {
                Some((ic, ori, oc))
            } else {
                None
            };
            let (ic, ori, oc) = pair?;
            if !inner_rel.col_is_int(&ic) || !outer_rels[ori].rel.col_is_int(&oc) {
                return None;
            }
            if op == Operator::Eq && eq_corr.is_none() {
                eq_corr = Some((ic, ori, oc));
            } else if op == Operator::Ne && ne_corr.is_none() {
                ne_corr = Some((ic, ori, oc));
            } else {
                return None;
            }
        }
        let (in_eq_col, out_ri, out_eq_col) = eq_corr?;
        let (in_ne_col, ne_out_ri, out_ne_col) = ne_corr?;
        if ne_out_ri != out_ri {
            return None;
        }
        Some(ParsedNeq {
            is_not,
            table_lower,
            inner_rel,
            in_eq_col,
            out_ri,
            out_eq_col,
            in_ne_col,
            out_ne_col,
            inner_filters,
        })
    };

    let pa = parse_one(conj_a)?;
    let pb = parse_one(conj_b)?;
    if pa.table_lower != pb.table_lower
        || pa.out_ri != pb.out_ri
        || !pa.in_eq_col.eq_ignore_ascii_case(&pb.in_eq_col)
        || !pa.out_eq_col.eq_ignore_ascii_case(&pb.out_eq_col)
        || !pa.in_ne_col.eq_ignore_ascii_case(&pb.in_ne_col)
        || !pa.out_ne_col.eq_ignore_ascii_case(&pb.out_ne_col)
    {
        return None;
    }

    let inner_rel = &pa.inner_rel;
    let rk = inner_rel.resolve_col_name(&pa.in_eq_col)?;
    let rn = inner_rel.resolve_col_name(&pa.in_ne_col)?;

    // Fast Path Q21-Disjoint: When `inner_rel` and `outer_rels[pa.out_ri]` are the SAME `.jcol`
    // table correlated on a boundary-stitched disjoint integer key (`lineitem.l_orderkey`) and
    // `outer_rels[pa.out_ri]` already carries selective local filters (`l_suppkey IN {4,000}` +
    // `l_receiptdate > l_commitdate`), fuse outer candidate discovery + both `NeqSummary` builds
    // + outer `PreFilteredSegs` compaction into ONE single `.jcol` pass using L2-cache flat arrays!
    const NEQ_SHARDS: usize = 64;
    if outer_rels[pa.out_ri]
        .table
        .eq_ignore_ascii_case(&pa.table_lower)
        && pa.out_eq_col.eq_ignore_ascii_case(&pa.in_eq_col)
        && !local_filters[pa.out_ri].is_empty()
        && let Some(seg_bounds) = inner_rel.col_disjoint_segment_bounds(&pa.in_eq_col)
        && seg_bounds.iter().all(|b| {
            b.is_none_or(|(lo, hi, _, _)| hi >= lo && (hi as i128 - lo as i128) <= 4_194_304)
        })
    {
        let keep_out_cols_opt: Option<Vec<String>> = if only_two_subq
            && outer_rels.len() >= 2
            && matches!(outer_rels[pa.out_ri].rel, ColRel::Disk(_))
        {
            let select_aliases: Vec<Option<String>> =
                outer_query.columns.iter().map(|c| c.alias.clone()).collect();
            let mut out_set = HashSet::new();
            out_set.insert(rk.clone());
            out_set.insert(rn.clone());
            for ((ra, ca), (rb, cb)) in equi_edges {
                if *ra == pa.out_ri
                    && let Some(rc) = outer_rels[pa.out_ri].rel.resolve_col_name(ca)
                {
                    out_set.insert(rc);
                }
                if *rb == pa.out_ri
                    && let Some(rc) = outer_rels[pa.out_ri].rel.resolve_col_name(cb)
                {
                    out_set.insert(rc);
                }
            }
            let ok = outer_query.columns.iter().all(|sc| {
                collect_rel_cols_in_expr(
                    &sc.expr,
                    pa.out_ri,
                    outer_rels,
                    &select_aliases,
                    false,
                    &mut out_set,
                )
            }) && outer_query.group_by.iter().all(|ge| {
                collect_rel_cols_in_expr(
                    ge,
                    pa.out_ri,
                    outer_rels,
                    &select_aliases,
                    false,
                    &mut out_set,
                )
            }) && resolved_having.is_none_or(|he| {
                collect_rel_cols_in_expr(
                    he,
                    pa.out_ri,
                    outer_rels,
                    &select_aliases,
                    false,
                    &mut out_set,
                )
            }) && outer_query.order_by.iter().all(|ob| {
                matches!(&ob.expr, Expression::Literal(AstValue::Int(_)))
                    || collect_rel_cols_in_expr(
                        &ob.expr,
                        pa.out_ri,
                        outer_rels,
                        &select_aliases,
                        false,
                        &mut out_set,
                    )
            }) && residual_conjs.iter().all(|rc| {
                collect_rel_cols_in_expr(
                    rc,
                    pa.out_ri,
                    outer_rels,
                    &select_aliases,
                    false,
                    &mut out_set,
                )
            });
            if ok {
                let mut v: Vec<String> = out_set.into_iter().collect();
                v.sort();
                Some(v)
            } else {
                None
            }
        } else {
            None
        };

        let mut needed = HashSet::new();
        needed.insert(rk.clone());
        needed.insert(rn.clone());
        if let Some(ref kcols) = keep_out_cols_opt {
            for kc in kcols {
                needed.insert(kc.clone());
            }
        }
        for f in &local_filters[pa.out_ri] {
            f.collect_cols(inner_rel, &mut needed);
        }
        for f in &pa.inner_filters {
            f.collect_cols(inner_rel, &mut needed);
        }
        for f in &pb.inner_filters {
            f.collect_cols(inner_rel, &mut needed);
        }
        let col_vec: Vec<String> = needed.into_iter().collect();
        let col_refs: Vec<&str> = col_vec.iter().map(String::as_str).collect();
        let empty_base: [LocalFilter; 0] = [];
        let outer_lfs = &local_filters[pa.out_ri];

        type WorkerTriple = (
            Vec<FxMap<i64, NeqSummary>>,
            Vec<FxMap<i64, NeqSummary>>,
            Vec<TableColumns>,
        );
        let any_err = std::sync::atomic::AtomicBool::new(false);
        let mut worker_triples: Vec<WorkerTriple> = (0..inner_rel.num_segments())
            .into_par_iter()
            .fold(
                || {
                    (
                        (0..NEQ_SHARDS).map(|_| FxMap::default()).collect(),
                        (0..NEQ_SHARDS).map(|_| FxMap::default()).collect(),
                        Vec::new(),
                    )
                },
                |mut pair: WorkerTriple, si| {
                    if any_err.load(std::sync::atomic::Ordering::Relaxed) {
                        return pair;
                    }
                    let Some((lo, hi, inner_lo, inner_hi)) = seg_bounds[si] else {
                        return pair;
                    };
                    let Some(loaded) = inner_rel.load_filtered_segment(si, &col_refs, &empty_base)
                    else {
                        any_err.store(true, std::sync::atomic::Ordering::Relaxed);
                        return pair;
                    };
                    let Some((seg, _)) = loaded else {
                        return pair;
                    };
                    let tc = seg.tc();
                    let (Some(kc), Some(nc)) = (tc.cols.get(&rk), tc.cols.get(&rn)) else {
                        any_err.store(true, std::sync::atomic::Ordering::Relaxed);
                        return pair;
                    };
                    let Some(sel_out) = filter_segment_rows(tc, outer_lfs) else {
                        any_err.store(true, std::sync::atomic::Ordering::Relaxed);
                        return pair;
                    };
                    if !sel_out.is_empty()
                        && let Some(ref kcols) = keep_out_cols_opt
                    {
                        if let Some(comp_tc) = compact_table_columns_selected(tc, &sel_out, kcols) {
                            pair.2.push(comp_tc);
                        } else {
                            any_err.store(true, std::sync::atomic::Ordering::Relaxed);
                            return pair;
                        }
                    }
                    let has_left_boundary = inner_lo > lo;
                    let has_right_boundary = inner_hi < hi;
                    if sel_out.is_empty() && !has_left_boundary && !has_right_boundary {
                        return pair;
                    }

                    let span = (hi - lo + 1) as usize;
                    let mut cand_bits = vec![0u64; span.div_ceil(64)];
                    let mut cand_indices: Vec<u32> = Vec::with_capacity(sel_out.len() + 4);
                    let mut mark_idx = |idx: usize| {
                        let w = idx >> 6;
                        let m = 1u64 << (idx & 63);
                        if (cand_bits[w] & m) == 0 {
                            cand_bits[w] |= m;
                            cand_indices.push(idx as u32);
                        }
                    };
                    if has_left_boundary {
                        let left_end = ((inner_lo - lo) as usize).min(span);
                        for idx in 0..left_end {
                            mark_idx(idx);
                        }
                    }
                    if has_right_boundary {
                        let right_start = ((inner_hi - lo + 1).max(0) as usize).min(span);
                        for idx in right_start..span {
                            mark_idx(idx);
                        }
                    }
                    for &r in &sel_out {
                        if let BVal::Int(k) = read_col_bval(kc, r as usize)
                            && k >= lo
                            && k <= hi
                        {
                            mark_idx((k - lo) as usize);
                        }
                    }
                    if cand_indices.is_empty() {
                        return pair;
                    }

                    // 0 = Empty, 1 = One(val), 2 = Many
                    let mut tag_a = vec![0u8; span];
                    let mut val_a = vec![0i64; span];
                    let mut tag_b = vec![0u8; span];
                    let mut val_b = vec![0i64; span];

                    // Pre-filter segment rows against `cand_bits` in ONE integer pass (`~4%` of rows
                    // in `Q21`!) so `pa` and `pb.inner_filters` (`l3.l_receiptdate > l3.l_commitdate`)
                    // never evaluate string predicates on the `96%` of rows outside `cand_bits`!
                    let mut cand_rows: Vec<u32> = Vec::with_capacity(cand_indices.len() * 4);
                    for row in 0..tc.len {
                        if let BVal::Int(k) = read_col_bval(kc, row)
                            && k >= lo
                            && k <= hi
                        {
                            let idx = (k - lo) as usize;
                            if (cand_bits[idx >> 6] & (1u64 << (idx & 63))) != 0 {
                                cand_rows.push(row as u32);
                            }
                        }
                    }
                    if cand_rows.is_empty() {
                        return pair;
                    }

                    let update_flat_unchecked = |row: usize, tags: &mut [u8], vals: &mut [i64]| {
                        if let BVal::Int(k) = read_col_bval(kc, row) {
                            let idx = (k - lo) as usize;
                            let t = tags[idx];
                            if t == 2 {
                                return;
                            }
                            if let BVal::Int(nv) = read_col_bval(nc, row) {
                                if t == 0 {
                                    tags[idx] = 1;
                                    vals[idx] = nv;
                                } else if vals[idx] != nv {
                                    tags[idx] = 2;
                                }
                            }
                        }
                    };

                    if pa.inner_filters.is_empty() {
                        for &r in &cand_rows {
                            update_flat_unchecked(r as usize, &mut tag_a, &mut val_a);
                        }
                    } else {
                        let Some(fa) =
                            filter_segment_rows_subset(tc, &pa.inner_filters, Some(&cand_rows))
                        else {
                            any_err.store(true, std::sync::atomic::Ordering::Relaxed);
                            return pair;
                        };
                        for &r in &fa {
                            update_flat_unchecked(r as usize, &mut tag_a, &mut val_a);
                        }
                    }

                    if pb.inner_filters.is_empty() {
                        for &r in &cand_rows {
                            update_flat_unchecked(r as usize, &mut tag_b, &mut val_b);
                        }
                    } else {
                        let Some(fb) =
                            filter_segment_rows_subset(tc, &pb.inner_filters, Some(&cand_rows))
                        else {
                            any_err.store(true, std::sync::atomic::Ordering::Relaxed);
                            return pair;
                        };
                        for &r in &fb {
                            update_flat_unchecked(r as usize, &mut tag_b, &mut val_b);
                        }
                    }

                    for &idx_u32 in &cand_indices {
                        let idx = idx_u32 as usize;
                        let k = lo + idx as i64;
                        let sh = (((k as u64).wrapping_mul(0x517cc1b727220a95)) >> 58) as usize;
                        match tag_a[idx] {
                            1 => {
                                let nv = val_a[idx];
                                pair.0[sh]
                                    .entry(k)
                                    .and_modify(|s| {
                                        if let NeqSummary::One(prev) = *s
                                            && prev != nv
                                        {
                                            *s = NeqSummary::Many;
                                        }
                                    })
                                    .or_insert(NeqSummary::One(nv));
                            }
                            2 => {
                                pair.0[sh].insert(k, NeqSummary::Many);
                            }
                            _ => {}
                        }
                        match tag_b[idx] {
                            1 => {
                                let nv = val_b[idx];
                                pair.1[sh]
                                    .entry(k)
                                    .and_modify(|s| {
                                        if let NeqSummary::One(prev) = *s
                                            && prev != nv
                                        {
                                            *s = NeqSummary::Many;
                                        }
                                    })
                                    .or_insert(NeqSummary::One(nv));
                            }
                            2 => {
                                pair.1[sh].insert(k, NeqSummary::Many);
                            }
                            _ => {}
                        }
                    }
                    pair
                },
            )
            .collect();

        if !any_err.load(std::sync::atomic::Ordering::Relaxed) {
            let merge_shard_vec =
                |mut by_sh: Vec<Vec<FxMap<i64, NeqSummary>>>| -> Vec<FxMap<i64, NeqSummary>> {
                    by_sh
                        .into_par_iter()
                        .map(|mut parts| {
                            let mut merged = parts.pop().unwrap_or_default();
                            for pm in parts {
                                for (k, v) in pm {
                                    merged
                                        .entry(k)
                                        .and_modify(|cur| match (*cur, v) {
                                            (NeqSummary::Many, _) => {}
                                            (_, NeqSummary::Many) => *cur = NeqSummary::Many,
                                            (NeqSummary::One(a), NeqSummary::One(b)) if a != b => {
                                                *cur = NeqSummary::Many;
                                            }
                                            _ => {}
                                        })
                                        .or_insert(v);
                                }
                            }
                            merged
                        })
                        .collect()
                };
            let mut by_sh_a: Vec<Vec<FxMap<i64, NeqSummary>>> = (0..NEQ_SHARDS)
                .map(|_| Vec::with_capacity(worker_triples.len()))
                .collect();
            let mut by_sh_b: Vec<Vec<FxMap<i64, NeqSummary>>> = (0..NEQ_SHARDS)
                .map(|_| Vec::with_capacity(worker_triples.len()))
                .collect();
            let mut compact_out_segs: Vec<TableColumns> = Vec::new();
            for (wa, wb, wsegs) in &mut worker_triples {
                for (sh, m) in wa.iter_mut().enumerate() {
                    by_sh_a[sh].push(std::mem::take(m));
                }
                for (sh, m) in wb.iter_mut().enumerate() {
                    by_sh_b[sh].push(std::mem::take(m));
                }
                compact_out_segs.append(wsegs);
            }
            drop(worker_triples);
            let merged_a = Arc::new(merge_shard_vec(by_sh_a));
            let merged_b = Arc::new(merge_shard_vec(by_sh_b));

            if let Some(keep_out_vec) = keep_out_cols_opt {
                let neq_lfs = [
                    LocalFilter::NeqExists {
                        key_col: pa.out_eq_col.clone(),
                        neq_col: pa.out_ne_col.clone(),
                        shards: merged_a.clone(),
                        negated: pa.is_not,
                    },
                    LocalFilter::NeqExists {
                        key_col: pb.out_eq_col.clone(),
                        neq_col: pb.out_ne_col.clone(),
                        shards: merged_b.clone(),
                        negated: pb.is_not,
                    },
                ];
                let filtered_parts: Option<Vec<Option<(TableColumns, Vec<i64>)>>> =
                    compact_out_segs
                        .into_par_iter()
                        .map(|seg_tc| {
                            let sel2 = filter_segment_rows(&seg_tc, &neq_lfs)?;
                            if sel2.is_empty() {
                                return Some(None);
                            }
                            let final_tc =
                                compact_table_columns_selected(&seg_tc, &sel2, &keep_out_vec)?;
                            let mut seg_keys = Vec::with_capacity(final_tc.len);
                            if let Some(kc) = final_tc.cols.get(&rk) {
                                for r in 0..final_tc.len {
                                    if let BVal::Int(k) = read_col_bval(kc, r) {
                                        seg_keys.push(k);
                                    }
                                }
                            }
                            Some(Some((final_tc, seg_keys)))
                        })
                        .collect();
                if let Some(parts) = filtered_parts {
                    let mut final_segs = Vec::with_capacity(parts.len());
                    let mut total_surviving = 0usize;
                    let mut all_keys: Vec<i64> = Vec::new();
                    for (ftc, sk) in parts.into_iter().flatten() {
                        total_surviving += ftc.len;
                        all_keys.extend(sk);
                        final_segs.push(ftc);
                    }
                    let fk_set = IntKeySet::from_vec(all_keys);
                    for ((ra, ca), (rb, cb)) in equi_edges {
                        if *ra == pa.out_ri && ca.eq_ignore_ascii_case(&pa.out_eq_col) {
                            let peer_tot = outer_rels[*rb].rel.total_rows().max(1);
                            if fk_set.estimated_len().saturating_mul(2) <= peer_tot {
                                local_filters[*rb].push(LocalFilter::KeyIn {
                                    col: cb.clone(),
                                    set: fk_set.clone(),
                                    negated: false,
                                });
                            }
                        } else if *rb == pa.out_ri && cb.eq_ignore_ascii_case(&pa.out_eq_col) {
                            let peer_tot = outer_rels[*ra].rel.total_rows().max(1);
                            if fk_set.estimated_len().saturating_mul(2) <= peer_tot {
                                local_filters[*ra].push(LocalFilter::KeyIn {
                                    col: ca.clone(),
                                    set: fk_set.clone(),
                                    negated: false,
                                });
                            }
                        }
                    }
                    let mut int_cols = HashSet::new();
                    for c in &keep_out_vec {
                        if outer_rels[pa.out_ri].rel.col_is_int(c) {
                            int_cols.insert(c.clone());
                        }
                    }
                    outer_rels[pa.out_ri].rel = ColRel::PreFilteredSegs(Arc::new(PreFilteredRel {
                        total_rows: total_surviving,
                        col_order: keep_out_vec,
                        int_cols,
                        segs: final_segs,
                    }));
                    local_filters[pa.out_ri].clear();
                    return Some(());
                }
            }

            local_filters[pa.out_ri].push(LocalFilter::NeqExists {
                key_col: pa.out_eq_col,
                neq_col: pa.out_ne_col,
                shards: merged_a,
                negated: pa.is_not,
            });
            local_filters[pb.out_ri].push(LocalFilter::NeqExists {
                key_col: pb.out_eq_col,
                neq_col: pb.out_ne_col,
                shards: merged_b,
                negated: pb.is_not,
            });
            return Some(());
        }
    }

    let mut base_filters: Vec<LocalFilter> = Vec::new();
    if let Some(ds) = try_compute_outer_domain_set(
        pa.out_ri,
        &pa.out_eq_col,
        outer_rels,
        equi_edges,
        local_filters,
    ) && ds.estimated_len().saturating_mul(2) <= inner_rel.total_rows().max(1)
    {
        base_filters.push(LocalFilter::KeyIn {
            col: pa.in_eq_col.clone(),
            set: ds,
            negated: false,
        });
    }

    let mut needed = HashSet::new();
    needed.insert(rk.clone());
    needed.insert(rn.clone());
    for f in &pa.inner_filters {
        f.collect_cols(inner_rel, &mut needed);
    }
    for f in &pb.inner_filters {
        f.collect_cols(inner_rel, &mut needed);
    }
    let col_vec: Vec<String> = needed.into_iter().collect();
    let col_refs: Vec<&str> = col_vec.iter().map(String::as_str).collect();

    type WorkerPair = (Vec<FxMap<i64, NeqSummary>>, Vec<FxMap<i64, NeqSummary>>);

    let intersect_sorted_u32 = |a: &[u32], b: &[u32]| -> Vec<u32> {
        let mut out = Vec::with_capacity(a.len().min(b.len()));
        let (mut ia, mut ib) = (0usize, 0usize);
        while ia < a.len() && ib < b.len() {
            match a[ia].cmp(&b[ib]) {
                Ordering::Less => ia += 1,
                Ordering::Greater => ib += 1,
                Ordering::Equal => {
                    out.push(a[ia]);
                    ia += 1;
                    ib += 1;
                }
            }
        }
        out
    };

    let any_err = std::sync::atomic::AtomicBool::new(false);
    let mut worker_pairs: Vec<WorkerPair> = (0..inner_rel.num_segments())
        .into_par_iter()
        .fold(
            || {
                (
                    (0..NEQ_SHARDS).map(|_| FxMap::default()).collect(),
                    (0..NEQ_SHARDS).map(|_| FxMap::default()).collect(),
                )
            },
            |mut pair: WorkerPair, si| {
                if any_err.load(std::sync::atomic::Ordering::Relaxed) {
                    return pair;
                }
                let Some(loaded) = inner_rel.load_filtered_segment(si, &col_refs, &base_filters)
                else {
                    any_err.store(true, std::sync::atomic::Ordering::Relaxed);
                    return pair;
                };
                let Some((seg, sel)) = loaded else {
                    return pair;
                };
                let tc = seg.tc();
                let (Some(kc), Some(nc)) = (tc.cols.get(&rk), tc.cols.get(&rn)) else {
                    any_err.store(true, std::sync::atomic::Ordering::Relaxed);
                    return pair;
                };

                let feed_rows = |rows_u32: &[u32], shards: &mut [FxMap<i64, NeqSummary>]| {
                    for &r in rows_u32 {
                        let row = r as usize;
                        if let (BVal::Int(k), BVal::Int(nv)) =
                            (read_col_bval(kc, row), read_col_bval(nc, row))
                        {
                            let sh = (((k as u64).wrapping_mul(0x517cc1b727220a95)) >> 58) as usize;
                            shards[sh]
                                .entry(k)
                                .and_modify(|s| {
                                    if let NeqSummary::One(prev) = *s
                                        && prev != nv
                                    {
                                        *s = NeqSummary::Many;
                                    }
                                })
                                .or_insert(NeqSummary::One(nv));
                        }
                    }
                };

                if pa.inner_filters.is_empty() {
                    feed_rows(&sel, &mut pair.0);
                } else {
                    let Some(fa) = filter_segment_rows(tc, &pa.inner_filters) else {
                        any_err.store(true, std::sync::atomic::Ordering::Relaxed);
                        return pair;
                    };
                    let rows_a = if base_filters.is_empty() {
                        fa
                    } else {
                        intersect_sorted_u32(&sel, &fa)
                    };
                    feed_rows(&rows_a, &mut pair.0);
                }

                if pb.inner_filters.is_empty() {
                    feed_rows(&sel, &mut pair.1);
                } else {
                    let Some(fb) = filter_segment_rows(tc, &pb.inner_filters) else {
                        any_err.store(true, std::sync::atomic::Ordering::Relaxed);
                        return pair;
                    };
                    let rows_b = if base_filters.is_empty() {
                        fb
                    } else {
                        intersect_sorted_u32(&sel, &fb)
                    };
                    feed_rows(&rows_b, &mut pair.1);
                }

                pair
            },
        )
        .collect();
    if any_err.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }

    let merge_shard_vec =
        |mut by_sh: Vec<Vec<FxMap<i64, NeqSummary>>>| -> Vec<FxMap<i64, NeqSummary>> {
            by_sh
                .into_par_iter()
                .map(|mut parts| {
                    let mut merged = parts.pop().unwrap_or_default();
                    for pm in parts {
                        for (k, v) in pm {
                            merged
                                .entry(k)
                                .and_modify(|cur| match (*cur, v) {
                                    (NeqSummary::Many, _) => {}
                                    (_, NeqSummary::Many) => *cur = NeqSummary::Many,
                                    (NeqSummary::One(a), NeqSummary::One(b)) if a != b => {
                                        *cur = NeqSummary::Many;
                                    }
                                    _ => {}
                                })
                                .or_insert(v);
                        }
                    }
                    merged
                })
                .collect()
        };

    let mut by_sh_a: Vec<Vec<FxMap<i64, NeqSummary>>> = (0..NEQ_SHARDS)
        .map(|_| Vec::with_capacity(worker_pairs.len()))
        .collect();
    let mut by_sh_b: Vec<Vec<FxMap<i64, NeqSummary>>> = (0..NEQ_SHARDS)
        .map(|_| Vec::with_capacity(worker_pairs.len()))
        .collect();
    for (wa, wb) in &mut worker_pairs {
        for (sh, m) in wa.iter_mut().enumerate() {
            by_sh_a[sh].push(std::mem::take(m));
        }
        for (sh, m) in wb.iter_mut().enumerate() {
            by_sh_b[sh].push(std::mem::take(m));
        }
    }
    drop(worker_pairs);

    let merged_a = merge_shard_vec(by_sh_a);
    let merged_b = merge_shard_vec(by_sh_b);

    local_filters[pa.out_ri].push(LocalFilter::NeqExists {
        key_col: pa.out_eq_col,
        neq_col: pa.out_ne_col,
        shards: Arc::new(merged_a),
        negated: pa.is_not,
    });
    local_filters[pb.out_ri].push(LocalFilter::NeqExists {
        key_col: pb.out_eq_col,
        neq_col: pb.out_ne_col,
        shards: Arc::new(merged_b),
        negated: pb.is_not,
    });
    Some(())
}

#[allow(clippy::too_many_arguments)]
fn decorrelate_conjunct(
    conj: &Expression,
    outer_query: &SqlQuery,
    resolved_having: Option<&Expression>,
    only_one_subq: bool,
    outer_rels: &mut [RelEntry],
    equi_edges: &[((usize, String), (usize, String))],
    local_filters: &mut [Vec<LocalFilter>],
    residual_conjs: &mut Vec<Expression>,
    amorphic: &AmorphicTableStorage,
    cte_rels: &HashMap<String, ColRel>,
) -> Option<()> {
    // Case 1: `col [NOT] IN (SELECT inner_col FROM ...)` (`Q16, Q18, Q20`)
    if let Expression::In {
        expr: lhs,
        list,
        negated,
    } = conj
        && list.len() == 1
        && let Expression::Subquery(sq) = &list[0]
    {
        let (outer_ri, outer_col) = resolve_rel_col(outer_rels, lhs)?;
        if !outer_rels[outer_ri].rel.col_is_int(&outer_col) {
            return None;
        }
        let sub_sql = ast_query_to_sql_query(sq)?;
        let (_, rows) = exec_core_query(&sub_sql, amorphic, cte_rels)?;
        let mut keys = Vec::with_capacity(rows.len());
        for r in &rows {
            match r.first() {
                Some(serde_json::Value::Number(n)) => {
                    if let Some(i) = n.as_i64() {
                        keys.push(i);
                    }
                }
                Some(serde_json::Value::Null) => {
                    if *negated {
                        // SQL `x NOT IN (..., NULL)` is never TRUE!
                        return None;
                    }
                }
                _ => return None,
            }
        }
        local_filters[outer_ri].push(LocalFilter::KeyIn {
            col: outer_col,
            set: IntKeySet::from_vec(keys),
            negated: *negated,
        });
        return Some(());
    }

    // Case 2: `EXISTS (SELECT ...)` or `NOT EXISTS (SELECT ...)` (`Q04, Q21, Q22`)
    let exists_info = match conj {
        Expression::Exists(sq) => Some((sq.as_ref(), false)),
        Expression::Unary {
            op: UnaryOperator::Not,
            expr: inner,
        } => match inner.as_ref() {
            Expression::Exists(sq) => Some((sq.as_ref(), true)),
            _ => None,
        },
        _ => None,
    };
    if let Some((sq, is_not)) = exists_info {
        let sub_sql = ast_query_to_sql_query(sq)?;
        if !sub_sql.joins.is_empty() || !sub_sql.group_by.is_empty() {
            return None;
        }
        let inner_rels = subquery_rels(&sub_sql, amorphic, cte_rels)?;
        let inner_rel = &inner_rels[0].rel;
        let mut sub_conjs = Vec::new();
        if let Some(ref w) = sub_sql.where_clause {
            split_and_owned(w, &mut sub_conjs);
        }
        let mut eq_corr: Option<(String, usize, String)> = None;
        let mut ne_corr: Option<(String, usize, String)> = None;
        let mut inner_filters: Vec<LocalFilter> = Vec::new();

        for sc in sub_conjs {
            if !expr_refs_outer(&sc, &inner_rels, outer_rels) {
                inner_filters.push(LocalFilter::Expr(sc));
                continue;
            }
            if let Expression::Binary {
                ref left,
                op: op @ (Operator::Eq | Operator::Ne),
                ref right,
            } = sc
            {
                let pair = if let (Some((_, ic)), Some((ori, oc))) = (
                    resolve_rel_col(&inner_rels, left),
                    resolve_rel_col(outer_rels, right),
                ) {
                    Some((ic, ori, oc))
                } else if let (Some((_, ic)), Some((ori, oc))) = (
                    resolve_rel_col(&inner_rels, right),
                    resolve_rel_col(outer_rels, left),
                ) {
                    Some((ic, ori, oc))
                } else {
                    None
                };
                let (ic, ori, oc) = pair?;
                if !inner_rel.col_is_int(&ic) || !outer_rels[ori].rel.col_is_int(&oc) {
                    return None;
                }
                if op == Operator::Eq && eq_corr.is_none() {
                    eq_corr = Some((ic, ori, oc));
                } else if op == Operator::Ne && ne_corr.is_none() {
                    ne_corr = Some((ic, ori, oc));
                } else {
                    return None;
                }
            } else {
                return None;
            }
        }

        let (in_eq_col, out_ri, out_eq_col) = eq_corr?;
        // Push selective outer correlation key domain into BOTH `NeqExists` (`Q21`) and `EXISTS` (`Q04`)!
        if let Some(ds) =
            try_compute_outer_domain_set(out_ri, &out_eq_col, outer_rels, equi_edges, local_filters)
            && ds.estimated_len().saturating_mul(2) <= inner_rel.total_rows().max(1)
        {
            inner_filters.push(LocalFilter::KeyIn {
                col: in_eq_col.clone(),
                set: ds,
                negated: false,
            });
        }
        if let Some((in_ne_col, ne_out_ri, out_ne_col)) = ne_corr {
            if ne_out_ri != out_ri {
                return None;
            }
            // Stream `inner_rel` in parallel building 64 radix-partitioned `FxMap<i64, NeqSummary>` shards (`Q21`!)
            const NEQ_SHARDS: usize = 64;
            let rk = inner_rel.resolve_col_name(&in_eq_col)?;
            let rn = inner_rel.resolve_col_name(&in_ne_col)?;
            let col_refs: [&str; 2] = [rk.as_str(), rn.as_str()];
            let any_neq_err = std::sync::atomic::AtomicBool::new(false);
            let mut worker_shards: Vec<Vec<FxMap<i64, NeqSummary>>> = (0..inner_rel.num_segments())
                .into_par_iter()
                .fold(
                    || {
                        (0..NEQ_SHARDS)
                            .map(|_| FxMap::<i64, NeqSummary>::default())
                            .collect::<Vec<_>>()
                    },
                    |mut shards, si| {
                        if any_neq_err.load(std::sync::atomic::Ordering::Relaxed) {
                            return shards;
                        }
                        let Some(loaded) =
                            inner_rel.load_filtered_segment(si, &col_refs, &inner_filters)
                        else {
                            any_neq_err.store(true, std::sync::atomic::Ordering::Relaxed);
                            return shards;
                        };
                        let Some((seg, sel)) = loaded else {
                            return shards;
                        };
                        let tc = seg.tc();
                        let (Some(kc), Some(nc)) = (tc.cols.get(&rk), tc.cols.get(&rn)) else {
                            any_neq_err.store(true, std::sync::atomic::Ordering::Relaxed);
                            return shards;
                        };
                        for &r in &sel {
                            let row = r as usize;
                            if let (BVal::Int(k), BVal::Int(nv)) =
                                (read_col_bval(kc, row), read_col_bval(nc, row))
                            {
                                let sh =
                                    (((k as u64).wrapping_mul(0x517cc1b727220a95)) >> 58) as usize;
                                shards[sh]
                                    .entry(k)
                                    .and_modify(|s| {
                                        if let NeqSummary::One(prev) = *s
                                            && prev != nv
                                        {
                                            *s = NeqSummary::Many;
                                        }
                                    })
                                    .or_insert(NeqSummary::One(nv));
                            }
                        }
                        shards
                    },
                )
                .collect();
            if any_neq_err.load(std::sync::atomic::Ordering::Relaxed) {
                return None;
            }
            let mut by_shard: Vec<Vec<FxMap<i64, NeqSummary>>> = (0..NEQ_SHARDS)
                .map(|_| Vec::with_capacity(worker_shards.len()))
                .collect();
            for wv in &mut worker_shards {
                for (sh, m) in wv.iter_mut().enumerate() {
                    by_shard[sh].push(std::mem::take(m));
                }
            }
            drop(worker_shards);
            let merged_shards: Vec<FxMap<i64, NeqSummary>> = by_shard
                .into_par_iter()
                .map(|mut parts| {
                    let mut merged = parts.pop().unwrap_or_default();
                    for pm in parts {
                        for (k, v) in pm {
                            merged
                                .entry(k)
                                .and_modify(|cur| match (*cur, v) {
                                    (NeqSummary::Many, _) => {}
                                    (_, NeqSummary::Many) => *cur = NeqSummary::Many,
                                    (NeqSummary::One(a), NeqSummary::One(b)) if a != b => {
                                        *cur = NeqSummary::Many;
                                    }
                                    _ => {}
                                })
                                .or_insert(v);
                        }
                    }
                    merged
                })
                .collect();
            local_filters[out_ri].push(LocalFilter::NeqExists {
                key_col: out_eq_col,
                neq_col: out_ne_col,
                shards: Arc::new(merged_shards),
                negated: is_not,
            });
            return Some(());
        } else {
            let key_set = scan_distinct_int_keys(inner_rel, &in_eq_col, &inner_filters)?;
            local_filters[out_ri].push(LocalFilter::KeyIn {
                col: out_eq_col,
                set: key_set,
                negated: is_not,
            });
            return Some(());
        }
    }

    // Case 3: Correlated or Uncorrelated Scalar Comparison `lhs <op> (SELECT ...)` (`Q02, Q15, Q17, Q20, Q22`)
    let cmp_sub = if let Expression::Binary { left, op, right } = conj
        && matches!(
            op,
            Operator::Eq | Operator::Ne | Operator::Lt | Operator::Le | Operator::Gt | Operator::Ge
        ) {
        if let Expression::Subquery(sq) = right.as_ref() {
            Some((left.as_ref().clone(), *op, sq.as_ref()))
        } else if let Expression::Subquery(sq) = left.as_ref() {
            let flipped = match op {
                Operator::Lt => Operator::Gt,
                Operator::Le => Operator::Ge,
                Operator::Gt => Operator::Lt,
                Operator::Ge => Operator::Le,
                same => *same,
            };
            Some((right.as_ref().clone(), flipped, sq.as_ref()))
        } else {
            None
        }
    } else {
        None
    };

    if let Some((outer_lhs, cmp_op, sq)) = cmp_sub {
        let sub_sql = ast_query_to_sql_query(sq)?;
        let inner_rels = subquery_rels(&sub_sql, amorphic, cte_rels)?;
        let has_corr = sub_sql
            .where_clause
            .as_ref()
            .is_some_and(|w| expr_refs_outer(w, &inner_rels, outer_rels));

        if !has_corr {
            let lit_rhs = eval_uncorrelated_scalar_subquery(sq, outer_rels, amorphic, cte_rels)?;
            let new_cmp = Expression::Binary {
                left: Box::new(outer_lhs),
                op: cmp_op,
                right: Box::new(lit_rhs),
            };
            let mut touched = HashSet::new();
            if expr_referenced_rels(&new_cmp, outer_rels, &mut touched) && touched.len() == 1 {
                let ri = *touched.iter().next()?;
                local_filters[ri].push(LocalFilter::Expr(new_cmp));
            } else {
                residual_conjs.push(new_cmp);
            }
            return Some(());
        }

        // Correlated scalar aggregate subquery (`Q02`, `Q17`, `Q20`)!
        if sub_sql.columns.len() != 1 || !sub_sql.group_by.is_empty() {
            return None;
        }
        let mut sub_conjs = Vec::new();
        if let Some(ref w) = sub_sql.where_clause {
            split_and_owned(w, &mut sub_conjs);
        }
        let mut corr_pairs: Vec<((usize, String), (usize, String))> = Vec::new();
        let mut inner_only: Vec<Expression> = Vec::new();
        for sc in sub_conjs {
            if !expr_refs_outer(&sc, &inner_rels, outer_rels) {
                inner_only.push(sc);
                continue;
            }
            if let Expression::Binary {
                ref left,
                op: Operator::Eq,
                ref right,
            } = sc
            {
                if let (Some(ic), Some(oc)) = (
                    resolve_rel_col(&inner_rels, left),
                    resolve_rel_col(outer_rels, right),
                ) {
                    corr_pairs.push((ic, oc));
                    continue;
                }
                if let (Some(ic), Some(oc)) = (
                    resolve_rel_col(&inner_rels, right),
                    resolve_rel_col(outer_rels, left),
                ) {
                    corr_pairs.push((ic, oc));
                    continue;
                }
            }
            return None;
        }
        if corr_pairs.is_empty() || corr_pairs.len() > 2 {
            return None;
        }

        // Find which single outer relation owns `outer_lhs` AND can probe the correlation key(s)!
        // Note: in `Q02` (`p_partkey = ps_partkey`), `outer_lhs` is `ps_supplycost` (on `partsupp`) while
        // `p_partkey` is on `part` — and `(part, p_partkey) == (partsupp, ps_partkey)` is in `equi_edges`!
        let mut lhs_touched = HashSet::new();
        if !expr_referenced_rels(&outer_lhs, outer_rels, &mut lhs_touched) || lhs_touched.len() != 1
        {
            return None;
        }
        let target_outer_ri = *lhs_touched.iter().next()?;

        let map_to_target_col = |ori: usize, ocol: &str| -> Option<String> {
            if ori == target_outer_ri {
                return Some(ocol.to_string());
            }
            for ((ra, ca), (rb, cb)) in equi_edges {
                if *ra == ori && ca.eq_ignore_ascii_case(ocol) && *rb == target_outer_ri {
                    return Some(cb.clone());
                }
                if *rb == ori && cb.eq_ignore_ascii_case(ocol) && *ra == target_outer_ri {
                    return Some(ca.clone());
                }
            }
            None
        };

        // Push selective outer domain (`Q02` 600 brass parts, `Q17` 200 Brand#23 MED BOX parts,
        // `Q20` 2,100 forest parts) directly into `inner_only` as an `IN` filter if small, OR run grouped query!
        let mut grouped_cols: Vec<SqlColumn> = corr_pairs
            .iter()
            .enumerate()
            .map(|(ki, ((iri, ic), _))| SqlColumn {
                expr: Expression::QualifiedColumn {
                    table: inner_rels[*iri].alias.clone(),
                    column: ic.clone(),
                },
                alias: Some(format!("__ck{ki}")),
            })
            .collect();
        grouped_cols.push(SqlColumn {
            expr: sub_sql.columns[0].expr.clone(),
            alias: Some("__cagg".to_string()),
        });
        let grouped_by: Vec<Expression> = corr_pairs
            .iter()
            .map(|((iri, ic), _)| Expression::QualifiedColumn {
                table: inner_rels[*iri].alias.clone(),
                column: ic.clone(),
            })
            .collect();

        // Semi-join domain pushdown for correlation key 0!
        let ((in_ri0, ref in_c0), (out_ri0, ref out_c0)) = corr_pairs[0];
        let domain_set0 =
            try_compute_outer_domain_set(out_ri0, out_c0, outer_rels, equi_edges, local_filters);

        // Fast single-table inner correlated aggregate (`Q17`, `Q20`) with domain pushdown
        // + single-pass `PreFilteredSegs` self-join fusion (`Q17`: scans 60M `lineitem` rows ONCE instead of TWICE!)
        if inner_rels.len() == 1 {
            let fused_self_cols_opt: Option<Vec<String>> = if only_one_subq
                && corr_pairs.len() == 1
                && inner_only.is_empty()
                && outer_rels[target_outer_ri]
                    .table
                    .eq_ignore_ascii_case(&inner_rels[0].table)
                && matches!(outer_rels[target_outer_ri].rel, ColRel::Disk(_))
                && domain_set0.as_ref().is_some_and(|ds| {
                    ds.estimated_len().saturating_mul(20)
                        <= inner_rels[0].rel.total_rows().max(1)
                })
                && map_to_target_col(out_ri0, out_c0)
                    .as_ref()
                    .is_some_and(|tc| tc.eq_ignore_ascii_case(in_c0))
            {
                let select_aliases: Vec<Option<String>> =
                    outer_query.columns.iter().map(|c| c.alias.clone()).collect();
                let mut out_set = HashSet::new();
                if let Some(rc) = outer_rels[target_outer_ri].rel.resolve_col_name(in_c0) {
                    out_set.insert(rc);
                }
                collect_single_rel_cols(
                    &outer_lhs,
                    &outer_rels[target_outer_ri].rel,
                    &mut out_set,
                );
                for ((ra, ca), (rb, cb)) in equi_edges {
                    if *ra == target_outer_ri
                        && let Some(rc) = outer_rels[target_outer_ri].rel.resolve_col_name(ca)
                    {
                        out_set.insert(rc);
                    }
                    if *rb == target_outer_ri
                        && let Some(rc) = outer_rels[target_outer_ri].rel.resolve_col_name(cb)
                    {
                        out_set.insert(rc);
                    }
                }
                for lf in &local_filters[target_outer_ri] {
                    lf.collect_cols(&outer_rels[target_outer_ri].rel, &mut out_set);
                }
                let ok = outer_query.columns.iter().all(|sc| {
                    collect_rel_cols_in_expr(
                        &sc.expr,
                        target_outer_ri,
                        outer_rels,
                        &select_aliases,
                        false,
                        &mut out_set,
                    )
                }) && outer_query.group_by.iter().all(|ge| {
                    collect_rel_cols_in_expr(
                        ge,
                        target_outer_ri,
                        outer_rels,
                        &select_aliases,
                        false,
                        &mut out_set,
                    )
                }) && resolved_having.is_none_or(|he| {
                    collect_rel_cols_in_expr(
                        he,
                        target_outer_ri,
                        outer_rels,
                        &select_aliases,
                        false,
                        &mut out_set,
                    )
                }) && outer_query.order_by.iter().all(|ob| {
                    matches!(&ob.expr, Expression::Literal(AstValue::Int(_)))
                        || collect_rel_cols_in_expr(
                            &ob.expr,
                            target_outer_ri,
                            outer_rels,
                            &select_aliases,
                            false,
                            &mut out_set,
                        )
                }) && residual_conjs.iter().all(|rc| {
                    collect_rel_cols_in_expr(
                        rc,
                        target_outer_ri,
                        outer_rels,
                        &select_aliases,
                        false,
                        &mut out_set,
                    )
                });
                if ok && !out_set.is_empty() {
                    let mut v: Vec<String> = out_set.into_iter().collect();
                    v.sort();
                    Some(v)
                } else {
                    None
                }
            } else {
                None
            };

            if let Some((fast_res, fused_segs_opt)) = try_fast_single_table_corr_agg(
                &inner_rels[0].rel,
                &corr_pairs,
                &sub_sql.columns[0].expr,
                &inner_only,
                domain_set0.as_ref(),
                fused_self_cols_opt.as_deref(),
                &local_filters[target_outer_ri],
            ) {
                match fast_res {
                    FastCorrMap::M1(m) => {
                        let tcol = map_to_target_col(out_ri0, out_c0)?;
                        let outer_tot = outer_rels[target_outer_ri].rel.total_rows().max(1);
                        let did_fuse =
                            if let (Some(col_order), Some(segs)) = (fused_self_cols_opt, fused_segs_opt)
                            {
                                let surviving_rows: usize = segs.iter().map(|tc| tc.len).sum();
                                let mut int_cols = HashSet::new();
                                for c in &col_order {
                                    if outer_rels[target_outer_ri].rel.col_is_int(c) {
                                        int_cols.insert(c.clone());
                                    }
                                }
                                outer_rels[target_outer_ri].rel =
                                    ColRel::PreFilteredSegs(Arc::new(PreFilteredRel {
                                        total_rows: surviving_rows,
                                        col_order,
                                        int_cols,
                                        segs,
                                    }));
                                local_filters[target_outer_ri].clear();
                                true
                            } else {
                                false
                            };
                        if !did_fuse && m.len().saturating_mul(4) <= outer_tot {
                            let kset = IntKeySet::from_vec(m.keys().copied().collect());
                            push_intersect_key_in(
                                &mut local_filters[target_outer_ri],
                                tcol.clone(),
                                kset,
                            );
                        }
                        let arc_m = Arc::new(m);
                        local_filters[target_outer_ri].push(LocalFilter::CorrScalar1 {
                            key_col: tcol,
                            lhs_expr: outer_lhs,
                            op: cmp_op,
                            map: arc_m,
                        });
                    }
                    FastCorrMap::M2(m) => {
                        let tcol1 = map_to_target_col(out_ri0, out_c0)?;
                        let (_, (out_ri1, ref out_c1)) = corr_pairs[1];
                        let tcol2 = map_to_target_col(out_ri1, out_c1)?;
                        local_filters[target_outer_ri].push(LocalFilter::CorrScalar2 {
                            key_col1: tcol1,
                            key_col2: tcol2,
                            lhs_expr: outer_lhs,
                            op: cmp_op,
                            map: Arc::new(m),
                        });
                    }
                }
                return Some(());
            }
        }

        // General multi-table correlated aggregate (`Q02`!): inject `KeyIn` bitset/hash directly as a seed filter!
        let seed_f = domain_set0.map(|ds| {
            (
                in_ri0,
                LocalFilter::KeyIn {
                    col: in_c0.clone(),
                    set: ds,
                    negated: false,
                },
            )
        });

        let grouped_q = SqlQuery {
            ctes: Vec::new(),
            distinct: false,
            columns: grouped_cols,
            from: sub_sql.from.clone(),
            joins: sub_sql.joins.clone(),
            where_clause: combine_and(inner_only),
            group_by: grouped_by,
            having: None,
            order_by: Vec::new(),
            limit: None,
            offset: None,
            set_op: None,
            as_of_timestamp: None,
        };
        let (_, grows) = exec_core_query_seeded(&grouped_q, amorphic, cte_rels, seed_f)?;
        if corr_pairs.len() == 1 {
            let tcol = map_to_target_col(out_ri0, out_c0)?;
            let mut m: FxMap<i64, f64> = FxMap::default();
            m.reserve(grows.len());
            for gr in &grows {
                if let (Some(k), Some(v)) = (
                    gr.first().and_then(|x| x.as_i64()),
                    gr.get(1).and_then(|x| x.as_f64()),
                ) {
                    m.insert(k, v);
                }
            }
            let outer_tot = outer_rels[target_outer_ri].rel.total_rows().max(1);
            if m.len().saturating_mul(4) <= outer_tot {
                let kset = IntKeySet::from_vec(m.keys().copied().collect());
                push_intersect_key_in(
                    &mut local_filters[target_outer_ri],
                    tcol.clone(),
                    kset,
                );
            }
            local_filters[target_outer_ri].push(LocalFilter::CorrScalar1 {
                key_col: tcol,
                lhs_expr: outer_lhs,
                op: cmp_op,
                map: Arc::new(m),
            });
            return Some(());
        } else {
            let tcol1 = map_to_target_col(out_ri0, out_c0)?;
            let (_, (out_ri1, ref out_c1)) = corr_pairs[1];
            let tcol2 = map_to_target_col(out_ri1, out_c1)?;
            let mut m: FxMap<(i64, i64), f64> = FxMap::default();
            m.reserve(grows.len());
            for gr in &grows {
                if let (Some(k1), Some(k2), Some(v)) = (
                    gr.first().and_then(|x| x.as_i64()),
                    gr.get(1).and_then(|x| x.as_i64()),
                    gr.get(2).and_then(|x| x.as_f64()),
                ) {
                    m.insert((k1, k2), v);
                }
            }
            local_filters[target_outer_ri].push(LocalFilter::CorrScalar2 {
                key_col1: tcol1,
                key_col2: tcol2,
                lhs_expr: outer_lhs,
                op: cmp_op,
                map: Arc::new(m),
            });
            return Some(());
        }
    }

    None
}

enum FastCorrMap {
    M1(FxMap<i64, f64>),
    M2(FxMap<(i64, i64), f64>),
}

#[allow(clippy::too_many_arguments)]
fn try_fast_single_table_corr_agg(
    rel: &ColRel,
    corr_pairs: &[((usize, String), (usize, String))],
    select_expr: &Expression,
    inner_preds: &[Expression],
    domain_k0: Option<&IntKeySet>,
    fused_outer_cols: Option<&[String]>,
    outer_extra_filters: &[LocalFilter],
) -> Option<(FastCorrMap, Option<Vec<TableColumns>>)> {
    // Unwrap optional `scale * AGG(col)` or `AGG(col) * scale`
    let (scale, agg_fn, agg_arg) = match select_expr {
        Expression::Function { name, args } if args.len() == 1 => (1.0, name.as_str(), &args[0]),
        Expression::Binary {
            left,
            op: Operator::Mul,
            right,
        } => {
            if let (Expression::Literal(v), Expression::Function { name, args }) =
                (left.as_ref(), right.as_ref())
                && args.len() == 1
            {
                let sc = match v {
                    AstValue::Float(f) => *f,
                    AstValue::Int(i) => *i as f64,
                    _ => return None,
                };
                (sc, name.as_str(), &args[0])
            } else if let (Expression::Function { name, args }, Expression::Literal(v)) =
                (left.as_ref(), right.as_ref())
                && args.len() == 1
            {
                let sc = match v {
                    AstValue::Float(f) => *f,
                    AstValue::Int(i) => *i as f64,
                    _ => return None,
                };
                (sc, name.as_str(), &args[0])
            } else {
                return None;
            }
        }
        _ => return None,
    };

    #[derive(Clone, Copy)]
    enum SimpleAgg {
        Sum,
        Avg,
        Min,
        Max,
    }
    let kind = match agg_fn.to_ascii_uppercase().as_str() {
        "SUM" => SimpleAgg::Sum,
        "AVG" => SimpleAgg::Avg,
        "MIN" => SimpleAgg::Min,
        "MAX" => SimpleAgg::Max,
        _ => return None,
    };

    let val_col = match agg_arg {
        Expression::Column(c) => rel.resolve_col_name(c)?,
        Expression::QualifiedColumn { column, .. } => rel.resolve_col_name(column)?,
        _ => return None,
    };
    let k0_col = &corr_pairs[0].0.1;

    let mut filters: Vec<LocalFilter> = Vec::new();
    if let Some(ds) = domain_k0 {
        filters.push(LocalFilter::KeyIn {
            col: k0_col.clone(),
            set: ds.clone(),
            negated: false,
        });
    }
    for p in inner_preds {
        filters.push(LocalFilter::Expr(p.clone()));
    }

    let rk0 = rel.resolve_col_name(k0_col)?;
    if corr_pairs.len() == 1 {
        let mut load_cols_vec: Vec<String> = vec![rk0.clone(), val_col.clone()];
        if let Some(fcols) = fused_outer_cols {
            for fc in fcols {
                if !load_cols_vec.iter().any(|x| x == fc) {
                    load_cols_vec.push(fc.clone());
                }
            }
        }
        let col_refs: Vec<&str> = load_cols_vec.iter().map(String::as_str).collect();
        let parts: Option<Vec<(FxMap<i64, (f64, u64)>, Option<TableColumns>)>> =
            (0..rel.num_segments())
                .into_par_iter()
                .map(|si| {
                    let Some((seg, sel)) = rel.load_filtered_segment(si, &col_refs, &filters)?
                    else {
                        return Some((FxMap::default(), None));
                    };
                    let tc = seg.tc();
                    let kc = tc.cols.get(&rk0)?;
                    let vc = tc.cols.get(&val_col)?;
                    let mut m: FxMap<i64, (f64, u64)> = FxMap::default();
                    if let (Col::Int(k_ints, k_nls), Col::Float(v_f64, v_nls)) = (kc, vc)
                        && k_nls.is_empty()
                        && v_nls.is_empty()
                    {
                        for &r in &sel {
                            let row = r as usize;
                            let k = k_ints.at(row);
                            let v = v_f64[row];
                            m.entry(k)
                                .and_modify(|(acc, cnt)| {
                                    match kind {
                                        SimpleAgg::Sum | SimpleAgg::Avg => *acc += v,
                                        SimpleAgg::Min => *acc = acc.min(v),
                                        SimpleAgg::Max => *acc = acc.max(v),
                                    }
                                    *cnt += 1;
                                })
                                .or_insert((v, 1));
                        }
                    } else {
                        for &r in &sel {
                            let row = r as usize;
                            if let (BVal::Int(k), Some(v)) =
                                (read_col_bval(kc, row), read_col_bval(vc, row).as_f64())
                            {
                                m.entry(k)
                                    .and_modify(|(acc, cnt)| {
                                        match kind {
                                            SimpleAgg::Sum | SimpleAgg::Avg => *acc += v,
                                            SimpleAgg::Min => *acc = acc.min(v),
                                            SimpleAgg::Max => *acc = acc.max(v),
                                        }
                                        *cnt += 1;
                                    })
                                    .or_insert((v, 1));
                            }
                        }
                    }
                    let comp_opt = if let Some(fcols) = fused_outer_cols {
                        let out_sel = if outer_extra_filters.is_empty() {
                            sel
                        } else {
                            filter_segment_rows_subset(tc, outer_extra_filters, Some(&sel))?
                        };
                        if out_sel.is_empty() {
                            None
                        } else {
                            Some(compact_table_columns_selected(tc, &out_sel, fcols)?)
                        }
                    } else {
                        None
                    };
                    Some((m, comp_opt))
                })
                .collect();
        let mut merged: FxMap<i64, (f64, u64)> = FxMap::default();
        let mut fused_segs: Vec<TableColumns> = Vec::new();
        for (pm, cseg_opt) in parts? {
            if let Some(cseg) = cseg_opt {
                fused_segs.push(cseg);
            }
            for (k, (v, c)) in pm {
                merged
                    .entry(k)
                    .and_modify(|(acc, cnt)| {
                        match kind {
                            SimpleAgg::Sum | SimpleAgg::Avg => *acc += v,
                            SimpleAgg::Min => *acc = acc.min(v),
                            SimpleAgg::Max => *acc = acc.max(v),
                        }
                        *cnt += c;
                    })
                    .or_insert((v, c));
            }
        }
        let mut out: FxMap<i64, f64> = FxMap::default();
        out.reserve(merged.len());
        for (k, (acc, cnt)) in merged {
            let final_v = match kind {
                SimpleAgg::Avg => (acc / (cnt as f64)) * scale,
                _ => acc * scale,
            };
            out.insert(k, final_v);
        }
        Some((
            FastCorrMap::M1(out),
            fused_outer_cols.map(|_| fused_segs),
        ))
    } else {
        let rk1 = rel.resolve_col_name(&corr_pairs[1].0.1)?;
        let col_refs: [&str; 3] = [rk0.as_str(), rk1.as_str(), val_col.as_str()];
        let parts: Option<Vec<FxMap<(i64, i64), (f64, u64)>>> = (0..rel.num_segments())
            .into_par_iter()
            .map(|si| {
                let Some((seg, sel)) = rel.load_filtered_segment(si, &col_refs, &filters)? else {
                    return Some(FxMap::default());
                };
                let tc = seg.tc();
                let kc0 = tc.cols.get(&rk0)?;
                let kc1 = tc.cols.get(&rk1)?;
                let vc = tc.cols.get(&val_col)?;
                let mut m: FxMap<(i64, i64), (f64, u64)> = FxMap::default();
                for &r in &sel {
                    let row = r as usize;
                    if let (BVal::Int(k0), BVal::Int(k1), Some(v)) = (
                        read_col_bval(kc0, row),
                        read_col_bval(kc1, row),
                        read_col_bval(vc, row).as_f64(),
                    ) {
                        m.entry((k0, k1))
                            .and_modify(|(acc, cnt)| {
                                match kind {
                                    SimpleAgg::Sum | SimpleAgg::Avg => *acc += v,
                                    SimpleAgg::Min => *acc = acc.min(v),
                                    SimpleAgg::Max => *acc = acc.max(v),
                                }
                                *cnt += 1;
                            })
                            .or_insert((v, 1));
                    }
                }
                Some(m)
            })
            .collect();
        let mut merged: FxMap<(i64, i64), (f64, u64)> = FxMap::default();
        for pm in parts? {
            for (k, (v, c)) in pm {
                merged
                    .entry(k)
                    .and_modify(|(acc, cnt)| {
                        match kind {
                            SimpleAgg::Sum | SimpleAgg::Avg => *acc += v,
                            SimpleAgg::Min => *acc = acc.min(v),
                            SimpleAgg::Max => *acc = acc.max(v),
                        }
                        *cnt += c;
                    })
                    .or_insert((v, c));
            }
        }
        let mut out: FxMap<(i64, i64), f64> = FxMap::default();
        out.reserve(merged.len());
        for (k, (acc, cnt)) in merged {
            let final_v = match kind {
                SimpleAgg::Avg => (acc / (cnt as f64)) * scale,
                _ => acc * scale,
            };
            out.insert(k, final_v);
        }
        Some((FastCorrMap::M2(out), None))
    }
}

fn propagate_initial_key_sets(
    rels: &[RelEntry],
    equi_edges: &[((usize, String), (usize, String))],
    local_filters: &mut [Vec<LocalFilter>],
    scanned: &mut HashSet<(usize, String, usize)>,
    pushed_edges: &mut HashSet<(usize, String, usize, String)>,
    for_subquery_decorr: bool,
    is_cyclic_graph_cand: bool,
) -> Option<()> {
    // Multi-hop transitive semi-join pushdown across full equi-join equivalence classes!
    // Handles 3..5-hop cyclic/snowflake chains such as `TPC-H Q05` (`region ('ASIA') -> nation (5)
    // -> {supplier (20K), customer (300K)} -> orders (456K) -> lineitem (365K / 60M = 0.61%)`!)
    // and `Q21` (`nation ('SAUDI ARABIA') -> supplier (4K) -> l1`).
    let mut equiv_peers: HashMap<(usize, String), Vec<(usize, String)>> = HashMap::new();
    {
        let mut adj: HashMap<(usize, String), Vec<(usize, String)>> = HashMap::new();
        let mut all_nodes: Vec<(usize, String)> = Vec::new();
        for ((ra, ca), (rb, cb)) in equi_edges {
            let ka = (*ra, ca.to_ascii_lowercase());
            let kb = (*rb, cb.to_ascii_lowercase());
            adj.entry(ka.clone()).or_default().push((*rb, cb.clone()));
            adj.entry(kb.clone()).or_default().push((*ra, ca.clone()));
            all_nodes.push(ka);
            all_nodes.push(kb);
        }
        all_nodes.sort();
        all_nodes.dedup();
        for start_k in &all_nodes {
            let mut visited: HashSet<(usize, String)> = HashSet::new();
            let mut q = std::collections::VecDeque::new();
            visited.insert(start_k.clone());
            q.push_back(start_k.clone());
            let mut peers: Vec<(usize, String)> = Vec::new();
            while let Some(cur) = q.pop_front() {
                if let Some(nbrs) = adj.get(&cur) {
                    for (n_ri, n_orig_col) in nbrs {
                        let nk = (*n_ri, n_orig_col.to_ascii_lowercase());
                        if visited.insert(nk.clone()) {
                            peers.push((*n_ri, n_orig_col.clone()));
                            q.push_back(nk);
                        }
                    }
                }
            }
            if !peers.is_empty() {
                equiv_peers.insert(start_k.clone(), peers);
            }
        }
    }

    // Track scanned `(ri, key_col)` pairs so no relation (`orders` 15M / `lineitem` 60M) is ever
    // scanned twice, and propagate bottom-up by table cardinality (`<= 5M` small dimensions first ->
    // `<= 20M` medium tables like `orders` with upstream `customer` `KeyIn`s already attached ->
    // `> 20M` fact tables only when root-filtered in Round 0 or ultra-selective `<= 10%` like `Q21`)!
    let mut rel_key_cols: Vec<Vec<String>> = vec![Vec::new(); rels.len()];
    for (ri, slot) in rel_key_cols.iter_mut().enumerate() {
        let mut kc_set = HashSet::new();
        for ((ra, ca), (rb, cb)) in equi_edges {
            if *ra == ri {
                kc_set.insert(ca.clone());
            } else if *rb == ri {
                kc_set.insert(cb.clone());
            }
        }
        let mut kcs: Vec<String> = kc_set.into_iter().collect();
        kcs.sort();
        *slot = kcs;
    }
    let max_rel_rows = rels.iter().map(|r| r.rel.total_rows()).max().unwrap_or(0);

    for _round in 0..6 {
        let mut seeds: Vec<(usize, String, IntKeySet)> = Vec::new();
        // Forward any existing positive `KeyIn` across equivalence-class peers in `O(1)` (`0` I/O)!
        for (ri, flist) in local_filters.iter().enumerate() {
            for f in flist {
                if let LocalFilter::KeyIn {
                    col,
                    set,
                    negated: false,
                } = f
                {
                    seeds.push((ri, col.clone(), set.clone()));
                }
            }
        }

        let scan_cap = if for_subquery_decorr {
            5_000_000usize
        } else if is_cyclic_graph_cand {
            500_000usize
        } else {
            65_536usize
        };
        let has_unscanned_tier = |limit_rows: usize| -> bool {
            rels.iter().enumerate().any(|(oi, or_rel)| {
                let tot = or_rel.rel.total_rows();
                if tot >= 500_000 && tot == max_rel_rows {
                    return false;
                }
                let flen = local_filters[oi].len();
                flen > 0
                    && tot <= limit_rows
                    && rel_key_cols[oi]
                        .iter()
                        .any(|kc| !scanned.contains(&(oi, kc.to_ascii_lowercase(), flen)))
            })
        };
        let tier_max_rows = if has_unscanned_tier(65_536.min(scan_cap)) {
            65_536.min(scan_cap)
        } else if has_unscanned_tier(scan_cap) {
            scan_cap
        } else {
            80_000_000
        };

        for (ri, r) in rels.iter().enumerate() {
            let r_tot = r.rel.total_rows();
            let flen = local_filters[ri].len();
            if flen == 0 || r_tot > tier_max_rows {
                continue;
            }
            // Never pre-scan large (`> scan_cap`) relations or the root probe fact table in
            // `propagate_initial_key_sets` UNLESS they already carry an ultra-selective `KeyIn`
            // (`<= 2%` of that key column's domain, e.g. `Q18` `624`-key `orders` -> `customer`),
            // because `exec_bushy_plan` (`materialize_node` + `build_snowflake_branch`) already
            // builds every Snowflake branch once and pushes its exact `KeyIn` bitset!
            if r_tot > scan_cap || (rels.len() >= 2 && r_tot >= 500_000 && r_tot == max_rel_rows)
            {
                let has_ultra_selective_key_in = local_filters[ri].iter().any(|f| {
                    if let LocalFilter::KeyIn {
                        col,
                        set,
                        negated: false,
                    } = f
                    {
                        let col_domain = r
                            .rel
                            .col_nonnull_int_bounds(col)
                            .map(|(lo, hi)| (hi as i128 - lo as i128 + 1).max(1) as usize)
                            .unwrap_or(r_tot.max(1))
                            .min(r_tot.max(1));
                        set.estimated_len().saturating_mul(50) <= col_domain.max(1)
                    } else {
                        false
                    }
                });
                if !has_ultra_selective_key_in {
                    continue;
                }
            }

            let mut kcs_needed: Vec<String> = Vec::new();
            for kc in &rel_key_cols[ri] {
                let key_low = kc.to_ascii_lowercase();
                let scan_id = (ri, key_low.clone(), flen);
                if scanned.contains(&scan_id) {
                    continue;
                }
                let key_id = (ri, key_low);
                let needs_push = equiv_peers.get(&key_id).is_some_and(|peers| {
                    peers.iter().any(|(dst_ri, dst_col)| {
                        let dst_tot = rels[*dst_ri].rel.total_rows();
                        if r_tot >= 500_000 && dst_tot <= 512 {
                            return false;
                        }
                        if matches!(rels[*dst_ri].rel, ColRel::PreFilteredSegs(_))
                            && r_tot >= dst_tot
                        {
                            return false;
                        }
                        !local_filters[*dst_ri].iter().any(|f| {
                            matches!(
                                f,
                                LocalFilter::KeyIn {
                                    col,
                                    set: ex_set,
                                    negated: false,
                                } if col.eq_ignore_ascii_case(dst_col)
                                    && ex_set.estimated_len().saturating_mul(2) <= r_tot
                            )
                        })
                    })
                });
                scanned.insert(scan_id);
                if needs_push {
                    kcs_needed.push(kc.clone());
                }
            }

            if kcs_needed.is_empty() {
                continue;
            }
            if kcs_needed.len() == 1 {
                let kc = &kcs_needed[0];
                if let Some(ks) = scan_distinct_int_keys(&r.rel, kc, &local_filters[ri])
                    && ks.estimated_len().saturating_mul(2) <= r_tot.max(1)
                {
                    seeds.push((ri, kc.clone(), ks));
                }
            } else if let Some(multi_sets) =
                scan_distinct_int_keys_multi(&r.rel, &kcs_needed, &local_filters[ri])
            {
                for (kc, ks) in kcs_needed.into_iter().zip(multi_sets.into_iter()) {
                    if ks.estimated_len().saturating_mul(2) <= r_tot.max(1) {
                        seeds.push((ri, kc, ks));
                    }
                }
            }
        }

        if seeds.is_empty() {
            break;
        }
        let mut any_new = false;
        for (src_ri, src_col, set) in seeds {
            let src_key = (src_ri, src_col.to_ascii_lowercase());
            let Some(peers) = equiv_peers.get(&src_key) else {
                continue;
            };
            for (dst_ri, dst_col) in peers {
                if set.estimated_len().saturating_mul(2) > rels[*dst_ri].rel.total_rows().max(1) {
                    continue;
                }
                // Allow a second tighter `KeyIn` on the same `(dst_ri, dst_col)` if `set` is `>= 2x` smaller!
                let dst_col_low = dst_col.to_ascii_lowercase();
                let existing_min = local_filters[*dst_ri]
                    .iter()
                    .filter_map(|f| match f {
                        LocalFilter::KeyIn {
                            col,
                            set: ex_set,
                            negated: false,
                        } if col.eq_ignore_ascii_case(dst_col) => Some(ex_set.estimated_len()),
                        _ => None,
                    })
                    .min();
                if let Some(ex_len) = existing_min
                    && set.estimated_len().saturating_mul(2) > ex_len
                {
                    continue;
                }
                let eid = (
                    src_ri,
                    src_key.1.clone(),
                    *dst_ri,
                    format!("{dst_col_low}:{}", set.estimated_len()),
                );
                if pushed_edges.insert(eid)
                    && push_intersect_key_in(
                        &mut local_filters[*dst_ri],
                        dst_col.clone(),
                        set.clone(),
                    )
                {
                    any_new = true;
                }
            }
        }
        if !any_new {
            break;
        }
    }
    Some(())
}

/// Multi-relation expression evaluated during tuple probing (`JoinExpr`).
#[derive(Clone)]
enum JoinExpr {
    LitNull,
    LitBool(bool),
    LitInt(i64),
    LitFloat(f64),
    LitStr(String),
    Slot(usize),
    Neg(Box<JoinExpr>),
    Not(Box<JoinExpr>),
    IsNull(Box<JoinExpr>, bool),
    Arith(Box<JoinExpr>, Operator, Box<JoinExpr>),
    Cmp(Box<JoinExpr>, Operator, Box<JoinExpr>),
    And(Box<JoinExpr>, Box<JoinExpr>),
    Or(Box<JoinExpr>, Box<JoinExpr>),
    Between {
        expr: Box<JoinExpr>,
        low: Box<JoinExpr>,
        high: Box<JoinExpr>,
        negated: bool,
    },
    InList {
        expr: Box<JoinExpr>,
        list: Vec<JoinExpr>,
        negated: bool,
    },
    Like {
        expr: Box<JoinExpr>,
        pat: Arc<LikePattern>,
        negated: bool,
    },
    Substr {
        expr: Box<JoinExpr>,
        start_1based: usize,
        len: Option<usize>,
    },
    ExtractYear(Box<JoinExpr>),
    ExtractMonth(Box<JoinExpr>),
    ExtractDay(Box<JoinExpr>),
    Case {
        operand: Option<Box<JoinExpr>>,
        whens: Vec<(JoinExpr, JoinExpr)>,
        else_expr: Option<Box<JoinExpr>>,
    },
}

impl JoinExpr {
    fn collect_slots(&self, out: &mut HashSet<usize>) {
        match self {
            JoinExpr::LitNull
            | JoinExpr::LitBool(_)
            | JoinExpr::LitInt(_)
            | JoinExpr::LitFloat(_)
            | JoinExpr::LitStr(_) => {}
            JoinExpr::Slot(s) => {
                out.insert(*s);
            }
            JoinExpr::Neg(e)
            | JoinExpr::Not(e)
            | JoinExpr::IsNull(e, _)
            | JoinExpr::Like { expr: e, .. }
            | JoinExpr::Substr { expr: e, .. }
            | JoinExpr::ExtractYear(e)
            | JoinExpr::ExtractMonth(e)
            | JoinExpr::ExtractDay(e) => e.collect_slots(out),
            JoinExpr::Arith(a, _, b)
            | JoinExpr::Cmp(a, _, b)
            | JoinExpr::And(a, b)
            | JoinExpr::Or(a, b) => {
                a.collect_slots(out);
                b.collect_slots(out);
            }
            JoinExpr::Between {
                expr, low, high, ..
            } => {
                expr.collect_slots(out);
                low.collect_slots(out);
                high.collect_slots(out);
            }
            JoinExpr::InList { expr, list, .. } => {
                expr.collect_slots(out);
                for x in list {
                    x.collect_slots(out);
                }
            }
            JoinExpr::Case {
                operand,
                whens,
                else_expr,
            } => {
                if let Some(op) = operand {
                    op.collect_slots(out);
                }
                for (w, t) in whens {
                    w.collect_slots(out);
                    t.collect_slots(out);
                }
                if let Some(el) = else_expr {
                    el.collect_slots(out);
                }
            }
        }
    }
}

fn compile_join_expr(
    expr: &Expression,
    rels: &[RelEntry],
    slot_map: &mut Vec<(usize, String)>,
) -> Option<JoinExpr> {
    let mut get_slot = |ri: usize, col: String| -> usize {
        if let Some(pos) = slot_map
            .iter()
            .position(|(r, c)| *r == ri && c.eq_ignore_ascii_case(&col))
        {
            pos
        } else {
            let pos = slot_map.len();
            slot_map.push((ri, col));
            pos
        }
    };

    match expr {
        Expression::Literal(v) => match v {
            AstValue::Null => Some(JoinExpr::LitNull),
            AstValue::Bool(b) => Some(JoinExpr::LitBool(*b)),
            AstValue::Int(i) => Some(JoinExpr::LitInt(*i)),
            AstValue::Float(f) => Some(JoinExpr::LitFloat(*f)),
            AstValue::String(s) => Some(JoinExpr::LitStr(s.clone())),
            AstValue::Timestamp(ts) => Some(JoinExpr::LitStr(epoch_secs_to_iso10(*ts))),
            _ => None,
        },
        Expression::Column(_) | Expression::QualifiedColumn { .. } => {
            let (ri, col) = resolve_rel_col(rels, expr)?;
            Some(JoinExpr::Slot(get_slot(ri, col)))
        }
        Expression::Cast {
            expr: inner,
            target_type,
        } => {
            let sub = compile_join_expr(inner, rels, slot_map)?;
            let tt = target_type.to_ascii_uppercase();
            if tt == "DATE" {
                if let JoinExpr::LitStr(s) = sub {
                    return Some(JoinExpr::LitStr(if s.len() >= 10 {
                        s[..10].to_string()
                    } else {
                        s
                    }));
                }
                return None;
            }
            if tt.contains("FLOAT")
                || tt.contains("DOUBLE")
                || tt.contains("DECIMAL")
                || tt.contains("NUMERIC")
                || tt.contains("REAL")
            {
                return match sub {
                    JoinExpr::LitFloat(f) => Some(JoinExpr::LitFloat(f)),
                    JoinExpr::LitInt(i) => Some(JoinExpr::LitFloat(i as f64)),
                    JoinExpr::LitStr(s) => s.trim().parse::<f64>().ok().map(JoinExpr::LitFloat),
                    _ => None,
                };
            }
            if tt.contains("INT") {
                return match sub {
                    JoinExpr::LitInt(i) => Some(JoinExpr::LitInt(i)),
                    JoinExpr::LitFloat(f) => Some(JoinExpr::LitInt(f as i64)),
                    JoinExpr::LitStr(s) => s.trim().parse::<i64>().ok().map(JoinExpr::LitInt),
                    _ => None,
                };
            }
            None
        }
        Expression::Unary { op, expr: inner } => {
            let sub = compile_join_expr(inner, rels, slot_map)?;
            match op {
                UnaryOperator::Neg => Some(JoinExpr::Neg(Box::new(sub))),
                UnaryOperator::Not => Some(JoinExpr::Not(Box::new(sub))),
                _ => None,
            }
        }
        Expression::IsNull {
            expr: inner,
            negated,
        } => Some(JoinExpr::IsNull(
            Box::new(compile_join_expr(inner, rels, slot_map)?),
            *negated,
        )),
        Expression::Like {
            expr: inner,
            pattern,
            negated,
            case_insensitive,
        } => Some(JoinExpr::Like {
            expr: Box::new(compile_join_expr(inner, rels, slot_map)?),
            pat: Arc::new(LikePattern::new(pattern, *case_insensitive)),
            negated: *negated,
        }),
        Expression::Between {
            expr: inner,
            low,
            high,
            negated,
        } => Some(JoinExpr::Between {
            expr: Box::new(compile_join_expr(inner, rels, slot_map)?),
            low: Box::new(compile_join_expr(low, rels, slot_map)?),
            high: Box::new(compile_join_expr(high, rels, slot_map)?),
            negated: *negated,
        }),
        Expression::In {
            expr: inner,
            list,
            negated,
        } => {
            let sub = compile_join_expr(inner, rels, slot_map)?;
            let mut cl = Vec::with_capacity(list.len());
            for item in list {
                cl.push(compile_join_expr(item, rels, slot_map)?);
            }
            Some(JoinExpr::InList {
                expr: Box::new(sub),
                list: cl,
                negated: *negated,
            })
        }
        Expression::Case {
            operand,
            when_clauses,
            else_clause,
        } => {
            let op_c = match operand {
                Some(o) => Some(Box::new(compile_join_expr(o, rels, slot_map)?)),
                None => None,
            };
            let mut wc = Vec::with_capacity(when_clauses.len());
            for (w, t) in when_clauses {
                wc.push((
                    compile_join_expr(w, rels, slot_map)?,
                    compile_join_expr(t, rels, slot_map)?,
                ));
            }
            let el_c = match else_clause {
                Some(el) => Some(Box::new(compile_join_expr(el, rels, slot_map)?)),
                None => None,
            };
            Some(JoinExpr::Case {
                operand: op_c,
                whens: wc,
                else_expr: el_c,
            })
        }
        Expression::Function { name, args } => {
            let up = name.to_ascii_uppercase();
            match up.as_str() {
                "SUBSTRING" | "SUBSTR" if args.len() == 2 || args.len() == 3 => {
                    let inner = compile_join_expr(&args[0], rels, slot_map)?;
                    let JoinExpr::LitInt(st) = compile_join_expr(&args[1], rels, slot_map)? else {
                        return None;
                    };
                    let len = if args.len() == 3 {
                        let JoinExpr::LitInt(l) = compile_join_expr(&args[2], rels, slot_map)?
                        else {
                            return None;
                        };
                        Some(l.max(0) as usize)
                    } else {
                        None
                    };
                    Some(JoinExpr::Substr {
                        expr: Box::new(inner),
                        start_1based: st.max(1) as usize,
                        len,
                    })
                }
                "EXTRACT" | "DATE_PART" if args.len() == 2 => {
                    let JoinExpr::LitStr(part) = compile_join_expr(&args[0], rels, slot_map)?
                    else {
                        return None;
                    };
                    let inner = compile_join_expr(&args[1], rels, slot_map)?;
                    match part.to_ascii_uppercase().as_str() {
                        "YEAR" => Some(JoinExpr::ExtractYear(Box::new(inner))),
                        "MONTH" => Some(JoinExpr::ExtractMonth(Box::new(inner))),
                        "DAY" => Some(JoinExpr::ExtractDay(Box::new(inner))),
                        _ => None,
                    }
                }
                _ => None,
            }
        }
        Expression::Binary { left, op, right } => {
            let l = compile_join_expr(left, rels, slot_map)?;
            let r = compile_join_expr(right, rels, slot_map)?;
            match op {
                Operator::And => Some(JoinExpr::And(Box::new(l), Box::new(r))),
                Operator::Or => Some(JoinExpr::Or(Box::new(l), Box::new(r))),
                Operator::Add | Operator::Sub | Operator::Mul | Operator::Div => {
                    Some(JoinExpr::Arith(Box::new(l), *op, Box::new(r)))
                }
                Operator::Eq
                | Operator::Ne
                | Operator::Lt
                | Operator::Le
                | Operator::Gt
                | Operator::Ge => Some(JoinExpr::Cmp(Box::new(l), *op, Box::new(r))),
                _ => None,
            }
        }
        _ => None,
    }
}

impl JoinExpr {
    #[inline]
    fn eval<'a>(&'a self, tuple: &[BVal<'a>]) -> BVal<'a> {
        match self {
            JoinExpr::LitNull => BVal::Null,
            JoinExpr::LitBool(b) => BVal::Bool(*b),
            JoinExpr::LitInt(i) => BVal::Int(*i),
            JoinExpr::LitFloat(f) => BVal::Float(*f),
            JoinExpr::LitStr(s) => BVal::Str(s.as_str()),
            JoinExpr::Slot(si) => tuple[*si],
            JoinExpr::Neg(x) => match x.eval(tuple) {
                BVal::Int(i) => BVal::Int(i.wrapping_neg()),
                BVal::Float(f) => BVal::Float(-f),
                _ => BVal::Null,
            },
            JoinExpr::Not(x) => match x.eval(tuple) {
                BVal::Bool(b) => BVal::Bool(!b),
                _ => BVal::Null,
            },
            JoinExpr::IsNull(x, neg) => {
                let is_n = matches!(x.eval(tuple), BVal::Null);
                BVal::Bool(if *neg { !is_n } else { is_n })
            }
            JoinExpr::And(a, b) => {
                let av = a.eval(tuple);
                if matches!(av, BVal::Bool(false)) {
                    return BVal::Bool(false);
                }
                let bv = b.eval(tuple);
                match (av, bv) {
                    (BVal::Bool(true), BVal::Bool(true)) => BVal::Bool(true),
                    (_, BVal::Bool(false)) => BVal::Bool(false),
                    _ => BVal::Null,
                }
            }
            JoinExpr::Or(a, b) => {
                let av = a.eval(tuple);
                if matches!(av, BVal::Bool(true)) {
                    return BVal::Bool(true);
                }
                let bv = b.eval(tuple);
                match (av, bv) {
                    (_, BVal::Bool(true)) => BVal::Bool(true),
                    (BVal::Bool(false), BVal::Bool(false)) => BVal::Bool(false),
                    _ => BVal::Null,
                }
            }
            JoinExpr::Arith(l, op, r) => {
                let lv = l.eval(tuple);
                let rv = r.eval(tuple);
                match (lv, rv) {
                    (BVal::Null, _) | (_, BVal::Null) => BVal::Null,
                    (BVal::Int(a), BVal::Int(b)) => match op {
                        Operator::Add => BVal::Int(a.wrapping_add(b)),
                        Operator::Sub => BVal::Int(a.wrapping_sub(b)),
                        Operator::Mul => BVal::Int(a.wrapping_mul(b)),
                        Operator::Div => {
                            if b == 0 {
                                BVal::Null
                            } else {
                                BVal::Float((a as f64) / (b as f64))
                            }
                        }
                        _ => BVal::Null,
                    },
                    (a, b) => {
                        let (Some(fa), Some(fb)) = (a.as_f64(), b.as_f64()) else {
                            return BVal::Null;
                        };
                        match op {
                            Operator::Add => BVal::Float(fa + fb),
                            Operator::Sub => BVal::Float(fa - fb),
                            Operator::Mul => BVal::Float(fa * fb),
                            Operator::Div => {
                                if fb == 0.0 {
                                    BVal::Null
                                } else {
                                    BVal::Float(fa / fb)
                                }
                            }
                            _ => BVal::Null,
                        }
                    }
                }
            }
            JoinExpr::Cmp(l, op, r) => {
                let lv = l.eval(tuple);
                let rv = r.eval(tuple);
                match (lv, rv) {
                    (BVal::Float(fa), BVal::Float(fb)) => BVal::Bool(eval_float_cmp(fa, *op, fb)),
                    (BVal::Int(ia), BVal::Float(fb)) => {
                        BVal::Bool(eval_float_cmp(ia as f64, *op, fb))
                    }
                    (BVal::Float(fa), BVal::Int(ib)) => {
                        BVal::Bool(eval_float_cmp(fa, *op, ib as f64))
                    }
                    _ => match cmp_bvals(lv, rv) {
                        Some(ord) => BVal::Bool(ord_matches(ord, *op)),
                        None => BVal::Null,
                    },
                }
            }
            JoinExpr::Between {
                expr,
                low,
                high,
                negated,
            } => {
                let v = expr.eval(tuple);
                let lv = low.eval(tuple);
                let hv = high.eval(tuple);
                let (Some(c1), Some(c2)) = (cmp_bvals(v, lv), cmp_bvals(v, hv)) else {
                    return BVal::Null;
                };
                let inside = c1 != Ordering::Less && c2 != Ordering::Greater;
                BVal::Bool(if *negated { !inside } else { inside })
            }
            JoinExpr::InList {
                expr,
                list,
                negated,
            } => {
                let v = expr.eval(tuple);
                if matches!(v, BVal::Null) {
                    return BVal::Null;
                }
                let mut found = false;
                for item in list {
                    if cmp_bvals(v, item.eval(tuple)) == Some(Ordering::Equal) {
                        found = true;
                        break;
                    }
                }
                BVal::Bool(if *negated { !found } else { found })
            }
            JoinExpr::Like { expr, pat, negated } => match expr.eval(tuple) {
                BVal::Str(s) => BVal::Bool(pat.matches(s) != *negated),
                _ => BVal::Null,
            },
            JoinExpr::Substr {
                expr,
                start_1based,
                len,
            } => match expr.eval(tuple) {
                BVal::Str(s) => BVal::Str(substr_ascii(s, *start_1based, *len)),
                _ => BVal::Null,
            },
            JoinExpr::ExtractYear(x) => match x.eval(tuple) {
                BVal::Str(s) => {
                    parse_iso_ymd_fast(s).map_or(BVal::Null, |(y, _, _)| BVal::Int(y as i64))
                }
                BVal::Int(ts) => BVal::Int(epoch_secs_to_ymd(ts).0 as i64),
                _ => BVal::Null,
            },
            JoinExpr::ExtractMonth(x) => match x.eval(tuple) {
                BVal::Str(s) => {
                    parse_iso_ymd_fast(s).map_or(BVal::Null, |(_, m, _)| BVal::Int(m as i64))
                }
                BVal::Int(ts) => BVal::Int(epoch_secs_to_ymd(ts).1 as i64),
                _ => BVal::Null,
            },
            JoinExpr::ExtractDay(x) => match x.eval(tuple) {
                BVal::Str(s) => {
                    parse_iso_ymd_fast(s).map_or(BVal::Null, |(_, _, d)| BVal::Int(d as i64))
                }
                BVal::Int(ts) => BVal::Int(epoch_secs_to_ymd(ts).2 as i64),
                _ => BVal::Null,
            },
            JoinExpr::Case {
                operand,
                whens,
                else_expr,
            } => {
                if let Some(op_e) = operand {
                    let target = op_e.eval(tuple);
                    for (w, t) in whens {
                        if cmp_bvals(target, w.eval(tuple)) == Some(Ordering::Equal) {
                            return t.eval(tuple);
                        }
                    }
                } else {
                    for (w, t) in whens {
                        if matches!(w.eval(tuple), BVal::Bool(true)) {
                            return t.eval(tuple);
                        }
                    }
                }
                else_expr.as_ref().map_or(BVal::Null, |el| el.eval(tuple))
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AggOp {
    CountStar,
    Count,
    CountDistinctInt,
    Sum,
    Avg,
    Min,
    Max,
}

#[derive(Clone)]
struct AggSpec {
    op: AggOp,
    arg: Option<JoinExpr>,
    raw_expr: Expression,
}

#[derive(Clone)]
enum PostAggExpr {
    Group(usize),
    Agg(usize),
    Lit(OwnedVal),
    Neg(Box<PostAggExpr>),
    Binary(Box<PostAggExpr>, Operator, Box<PostAggExpr>),
}

fn compile_post_agg(
    expr: &Expression,
    group_raw: &[Expression],
    rels: &[RelEntry],
    slot_map: &mut Vec<(usize, String)>,
    agg_specs: &mut Vec<AggSpec>,
) -> Option<PostAggExpr> {
    if let Some(gpos) = group_raw.iter().position(|ge| ge == expr) {
        return Some(PostAggExpr::Group(gpos));
    }
    // Also match qualified vs bare column equivalence against `group_raw`
    if let Some(rc) = resolve_rel_col(rels, expr) {
        for (gi, ge) in group_raw.iter().enumerate() {
            if resolve_rel_col(rels, ge).as_ref() == Some(&rc) {
                return Some(PostAggExpr::Group(gi));
            }
        }
    }

    match expr {
        Expression::Literal(v) => match v {
            AstValue::Null => Some(PostAggExpr::Lit(OwnedVal::Null)),
            AstValue::Bool(b) => Some(PostAggExpr::Lit(OwnedVal::Bool(*b))),
            AstValue::Int(i) => Some(PostAggExpr::Lit(OwnedVal::Int(*i))),
            AstValue::Float(f) => Some(PostAggExpr::Lit(OwnedVal::Float(*f))),
            AstValue::String(s) => Some(PostAggExpr::Lit(OwnedVal::Str(Arc::from(s.as_str())))),
            _ => None,
        },
        Expression::Unary {
            op: UnaryOperator::Neg,
            expr: inner,
        } => Some(PostAggExpr::Neg(Box::new(compile_post_agg(
            inner, group_raw, rels, slot_map, agg_specs,
        )?))),
        Expression::Binary { left, op, right } => Some(PostAggExpr::Binary(
            Box::new(compile_post_agg(
                left, group_raw, rels, slot_map, agg_specs,
            )?),
            *op,
            Box::new(compile_post_agg(
                right, group_raw, rels, slot_map, agg_specs,
            )?),
        )),
        Expression::Function { name, args } => {
            let up = name.to_ascii_uppercase();
            let (op, arg_je) = match up.as_str() {
                "COUNT"
                    if args.is_empty()
                        || (args.len() == 1 && matches!(args[0], Expression::Wildcard)) =>
                {
                    (AggOp::CountStar, None)
                }
                "COUNT" if args.len() == 1 => (
                    AggOp::Count,
                    Some(compile_join_expr(&args[0], rels, slot_map)?),
                ),
                "COUNT_DISTINCT" if args.len() == 1 => {
                    let (ri, col) = resolve_rel_col(rels, &args[0])?;
                    if !rels[ri].rel.col_is_int(&col) {
                        return None;
                    }
                    (
                        AggOp::CountDistinctInt,
                        Some(compile_join_expr(&args[0], rels, slot_map)?),
                    )
                }
                "SUM" if args.len() == 1 => (
                    AggOp::Sum,
                    Some(compile_join_expr(&args[0], rels, slot_map)?),
                ),
                "AVG" if args.len() == 1 => (
                    AggOp::Avg,
                    Some(compile_join_expr(&args[0], rels, slot_map)?),
                ),
                "MIN" if args.len() == 1 => (
                    AggOp::Min,
                    Some(compile_join_expr(&args[0], rels, slot_map)?),
                ),
                "MAX" if args.len() == 1 => (
                    AggOp::Max,
                    Some(compile_join_expr(&args[0], rels, slot_map)?),
                ),
                _ => return None,
            };
            if let Some(pos) = agg_specs
                .iter()
                .position(|s| s.op == op && &s.raw_expr == expr)
            {
                return Some(PostAggExpr::Agg(pos));
            }
            let pos = agg_specs.len();
            agg_specs.push(AggSpec {
                op,
                arg: arg_je,
                raw_expr: expr.clone(),
            });
            Some(PostAggExpr::Agg(pos))
        }
        _ => None,
    }
}

#[derive(Clone)]
struct AggState {
    cnt: u64,
    isum: i128,
    fsum: f64,
    fcomp: f64,
    saw_float: bool,
    min: Option<OwnedVal>,
    max: Option<OwnedVal>,
    distinct_ints: Option<FxSet<i64>>,
}

impl AggState {
    fn new(op: AggOp) -> Self {
        Self {
            cnt: 0,
            isum: 0,
            fsum: 0.0,
            fcomp: 0.0,
            saw_float: false,
            min: None,
            max: None,
            distinct_ints: (op == AggOp::CountDistinctInt).then(FxSet::default),
        }
    }

    #[inline]
    fn add_f64(&mut self, v: f64) {
        let t = self.fsum + v;
        if self.fsum.abs() >= v.abs() {
            self.fcomp += (self.fsum - t) + v;
        } else {
            self.fcomp += (v - t) + self.fsum;
        }
        self.fsum = t;
    }

    #[inline]
    fn update(&mut self, op: AggOp, val: BVal<'_>) {
        match op {
            AggOp::CountStar => self.cnt += 1,
            AggOp::Count => {
                if !matches!(val, BVal::Null) {
                    self.cnt += 1;
                }
            }
            AggOp::CountDistinctInt => {
                if let (BVal::Int(k), Some(set)) = (val, &mut self.distinct_ints) {
                    set.insert(k);
                }
            }
            AggOp::Sum | AggOp::Avg => match val {
                BVal::Int(i) => {
                    self.cnt += 1;
                    self.isum += i as i128;
                }
                BVal::Float(f) => {
                    self.cnt += 1;
                    self.saw_float = true;
                    self.add_f64(f);
                }
                _ => {}
            },
            AggOp::Min => {
                if !matches!(val, BVal::Null) {
                    let replace = match &self.min {
                        None => true,
                        Some(cur) => cmp_owned_vs_bval(cur, val) == Some(Ordering::Greater),
                    };
                    if replace {
                        self.min = Some(val.to_owned_val());
                    }
                }
            }
            AggOp::Max => {
                if !matches!(val, BVal::Null) {
                    let replace = match &self.max {
                        None => true,
                        Some(cur) => cmp_owned_vs_bval(cur, val) == Some(Ordering::Less),
                    };
                    if replace {
                        self.max = Some(val.to_owned_val());
                    }
                }
            }
        }
    }

    fn merge(&mut self, op: AggOp, other: Self) {
        self.cnt += other.cnt;
        self.isum += other.isum;
        self.add_f64(other.fsum);
        self.add_f64(other.fcomp);
        self.saw_float |= other.saw_float;
        if let (Some(dst), Some(src)) = (&mut self.distinct_ints, other.distinct_ints) {
            for k in src {
                dst.insert(k);
            }
        }
        if let Some(omin) = other.min {
            let replace = match &self.min {
                None => true,
                Some(cur) => cmp_owned_vals(cur, &omin) == Ordering::Greater,
            };
            if replace {
                self.min = Some(omin);
            }
        }
        if let Some(omax) = other.max {
            let replace = match &self.max {
                None => true,
                Some(cur) => cmp_owned_vals(cur, &omax) == Ordering::Less,
            };
            if replace {
                self.max = Some(omax);
            }
        }
        let _ = op;
    }

    fn finalize(&self, op: AggOp) -> OwnedVal {
        let total_f = (self.fsum + self.fcomp) + (self.isum as f64);
        match op {
            AggOp::CountStar | AggOp::Count => OwnedVal::Int(self.cnt as i64),
            AggOp::CountDistinctInt => {
                OwnedVal::Int(self.distinct_ints.as_ref().map_or(0, |s| s.len() as i64))
            }
            AggOp::Sum => {
                if self.cnt == 0 {
                    OwnedVal::Null
                } else if self.saw_float {
                    OwnedVal::Float(total_f)
                } else if let Ok(i) = i64::try_from(self.isum) {
                    OwnedVal::Int(i)
                } else {
                    OwnedVal::Float(self.isum as f64)
                }
            }
            AggOp::Avg => {
                if self.cnt == 0 {
                    OwnedVal::Null
                } else {
                    OwnedVal::Float(total_f / (self.cnt as f64))
                }
            }
            AggOp::Min => self.min.clone().unwrap_or(OwnedVal::Null),
            AggOp::Max => self.max.clone().unwrap_or(OwnedVal::Null),
        }
    }
}

fn cmp_owned_vs_bval(a: &OwnedVal, b: BVal<'_>) -> Option<Ordering> {
    let ab = match a {
        OwnedVal::Null => BVal::Null,
        OwnedVal::Bool(x) => BVal::Bool(*x),
        OwnedVal::Int(x) => BVal::Int(*x),
        OwnedVal::Float(x) => BVal::Float(*x),
        OwnedVal::Str(x) => BVal::Str(x.as_ref()),
    };
    cmp_bvals(ab, b)
}

fn cmp_owned_vals(a: &OwnedVal, b: &OwnedVal) -> Ordering {
    match (a, b) {
        (OwnedVal::Null, OwnedVal::Null) => Ordering::Equal,
        (OwnedVal::Null, _) => Ordering::Greater,
        (_, OwnedVal::Null) => Ordering::Less,
        (OwnedVal::Int(x), OwnedVal::Int(y)) => x.cmp(y),
        (OwnedVal::Float(x), OwnedVal::Float(y)) => x.total_cmp(y),
        (OwnedVal::Int(x), OwnedVal::Float(y)) => (*x as f64).total_cmp(y),
        (OwnedVal::Float(x), OwnedVal::Int(y)) => x.total_cmp(&(*y as f64)),
        (OwnedVal::Str(x), OwnedVal::Str(y)) => x.cmp(y),
        (OwnedVal::Bool(x), OwnedVal::Bool(y)) => x.cmp(y),
        _ => Ordering::Equal,
    }
}

impl PostAggExpr {
    fn eval(&self, gvals: &[OwnedVal], avals: &[OwnedVal]) -> OwnedVal {
        match self {
            PostAggExpr::Group(gi) => gvals[*gi].clone(),
            PostAggExpr::Agg(ai) => avals[*ai].clone(),
            PostAggExpr::Lit(v) => v.clone(),
            PostAggExpr::Neg(x) => match x.eval(gvals, avals) {
                OwnedVal::Int(i) => OwnedVal::Int(-i),
                OwnedVal::Float(f) => OwnedVal::Float(-f),
                _ => OwnedVal::Null,
            },
            PostAggExpr::Binary(l, op, r) => {
                let lv = l.eval(gvals, avals);
                let rv = r.eval(gvals, avals);
                match op {
                    Operator::And => match (lv, rv) {
                        (OwnedVal::Bool(a), OwnedVal::Bool(b)) => OwnedVal::Bool(a && b),
                        _ => OwnedVal::Bool(false),
                    },
                    Operator::Or => match (lv, rv) {
                        (OwnedVal::Bool(a), OwnedVal::Bool(b)) => OwnedVal::Bool(a || b),
                        _ => OwnedVal::Bool(false),
                    },
                    Operator::Add | Operator::Sub | Operator::Mul | Operator::Div => {
                        match (&lv, &rv) {
                            (OwnedVal::Null, _) | (_, OwnedVal::Null) => OwnedVal::Null,
                            (OwnedVal::Int(a), OwnedVal::Int(b)) if *op != Operator::Div => {
                                match op {
                                    Operator::Add => OwnedVal::Int(a.wrapping_add(*b)),
                                    Operator::Sub => OwnedVal::Int(a.wrapping_sub(*b)),
                                    Operator::Mul => OwnedVal::Int(a.wrapping_mul(*b)),
                                    _ => OwnedVal::Null,
                                }
                            }
                            _ => {
                                let fa = match lv {
                                    OwnedVal::Int(i) => i as f64,
                                    OwnedVal::Float(f) => f,
                                    _ => return OwnedVal::Null,
                                };
                                let fb = match rv {
                                    OwnedVal::Int(i) => i as f64,
                                    OwnedVal::Float(f) => f,
                                    _ => return OwnedVal::Null,
                                };
                                match op {
                                    Operator::Add => OwnedVal::Float(fa + fb),
                                    Operator::Sub => OwnedVal::Float(fa - fb),
                                    Operator::Mul => OwnedVal::Float(fa * fb),
                                    Operator::Div => {
                                        if fb == 0.0 {
                                            OwnedVal::Null
                                        } else {
                                            OwnedVal::Float(fa / fb)
                                        }
                                    }
                                    _ => OwnedVal::Null,
                                }
                            }
                        }
                    }
                    Operator::Eq
                    | Operator::Ne
                    | Operator::Lt
                    | Operator::Le
                    | Operator::Gt
                    | Operator::Ge => {
                        if matches!(lv, OwnedVal::Null) || matches!(rv, OwnedVal::Null) {
                            return OwnedVal::Bool(false);
                        }
                        let ord = cmp_owned_vals(&lv, &rv);
                        OwnedVal::Bool(ord_matches(ord, *op))
                    }
                    _ => OwnedVal::Null,
                }
            }
        }
    }
}

/// Hashable group key for multi-column `GROUP BY`.
#[derive(Clone, PartialEq, Eq, Hash)]
enum GKeyElem {
    Null,
    Bool(bool),
    Int(i64),
    FloatBits(u64),
    Str(Arc<str>),
}

impl GKeyElem {
    #[inline]
    fn from_bval(v: BVal<'_>) -> Self {
        match v {
            BVal::Null => GKeyElem::Null,
            BVal::Bool(b) => GKeyElem::Bool(b),
            BVal::Int(i) => GKeyElem::Int(i),
            BVal::Float(f) => GKeyElem::FloatBits(if f == 0.0 {
                0.0f64.to_bits()
            } else {
                f.to_bits()
            }),
            BVal::Str(s) => GKeyElem::Str(Arc::from(s)),
        }
    }

    fn to_owned_val(&self) -> OwnedVal {
        match self {
            GKeyElem::Null => OwnedVal::Null,
            GKeyElem::Bool(b) => OwnedVal::Bool(*b),
            GKeyElem::Int(i) => OwnedVal::Int(*i),
            GKeyElem::FloatBits(bits) => OwnedVal::Float(f64::from_bits(*bits)),
            GKeyElem::Str(s) => OwnedVal::Str(s.clone()),
        }
    }
}

/// Zero-allocation borrowed group key element for `Fast Path B` (`Q10`).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum BorrowKeyElem<'a> {
    Null,
    Bool(bool),
    Int(i64),
    FloatBits(u64),
    Str(&'a str),
}

impl<'a> BorrowKeyElem<'a> {
    #[inline]
    fn from_bval(v: BVal<'a>) -> Self {
        match v {
            BVal::Null => BorrowKeyElem::Null,
            BVal::Bool(b) => BorrowKeyElem::Bool(b),
            BVal::Int(i) => BorrowKeyElem::Int(i),
            BVal::Float(f) => BorrowKeyElem::FloatBits(if f == 0.0 {
                0.0f64.to_bits()
            } else {
                f.to_bits()
            }),
            BVal::Str(s) => BorrowKeyElem::Str(s),
        }
    }

    #[inline]
    fn to_owned_val(self) -> OwnedVal {
        match self {
            BorrowKeyElem::Null => OwnedVal::Null,
            BorrowKeyElem::Bool(b) => OwnedVal::Bool(b),
            BorrowKeyElem::Int(i) => OwnedVal::Int(i),
            BorrowKeyElem::FloatBits(bits) => OwnedVal::Float(f64::from_bits(bits)),
            BorrowKeyElem::Str(s) => OwnedVal::Str(Arc::from(s)),
        }
    }
}

/// Compact 48-byte `Copy` numeric accumulator (`0` `Drop` glue, `4.3x` smaller than `[AggState; 2]`)
/// for high-cardinality single-integer `GROUP BY` (`Q18` `15M` groups at `SF=10`).
#[derive(Clone, Copy, Default)]
struct CompactNumAgg {
    isum: i128,
    fsum: f64,
    fcomp: f64,
    cnt: u64,
    saw_float: bool,
}

impl CompactNumAgg {
    #[inline]
    fn add_f64(&mut self, v: f64) {
        let t = self.fsum + v;
        if self.fsum.abs() >= v.abs() {
            self.fcomp += (self.fsum - t) + v;
        } else {
            self.fcomp += (v - t) + self.fsum;
        }
        self.fsum = t;
    }

    #[inline]
    fn update(&mut self, op: AggOp, val: BVal<'_>) {
        match op {
            AggOp::CountStar => self.cnt += 1,
            AggOp::Count => {
                if !matches!(val, BVal::Null) {
                    self.cnt += 1;
                }
            }
            AggOp::Sum | AggOp::Avg => match val {
                BVal::Int(i) => {
                    self.cnt += 1;
                    self.isum += i as i128;
                }
                BVal::Float(f) => {
                    self.cnt += 1;
                    self.saw_float = true;
                    self.add_f64(f);
                }
                _ => {}
            },
            _ => {}
        }
    }

    #[inline]
    fn merge(&mut self, other: Self) {
        self.cnt += other.cnt;
        self.isum += other.isum;
        self.add_f64(other.fsum);
        self.add_f64(other.fcomp);
        self.saw_float |= other.saw_float;
    }

    #[inline]
    fn finalize(&self, op: AggOp) -> OwnedVal {
        let total_f = (self.fsum + self.fcomp) + (self.isum as f64);
        match op {
            AggOp::CountStar | AggOp::Count => OwnedVal::Int(self.cnt as i64),
            AggOp::Sum => {
                if self.cnt == 0 {
                    OwnedVal::Null
                } else if self.saw_float {
                    OwnedVal::Float(total_f)
                } else if let Ok(i) = i64::try_from(self.isum) {
                    OwnedVal::Int(i)
                } else {
                    OwnedVal::Float(self.isum as f64)
                }
            }
            AggOp::Avg => {
                if self.cnt == 0 {
                    OwnedVal::Null
                } else {
                    OwnedVal::Float(total_f / (self.cnt as f64))
                }
            }
            _ => OwnedVal::Null,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FlatNumOp {
    Nop,
    ColF64(usize),
    ColI64(usize),
    ConstBits(u64),
    Neg,
    Add,
    Sub,
    Mul,
    ColMulOneMinus(usize, usize),
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FlatNumProg {
    ops: [FlatNumOp; 12],
    len: u8,
    has_float: bool,
}

impl FlatNumProg {
    fn compile<'a>(
        je: &JoinExpr,
        slot_srcs: &[SlotSource],
        pcols: &[&'a Col],
        f64_cols: &mut Vec<&'a [f64]>,
        i64_cols: &mut Vec<&'a Ints>,
    ) -> Option<Self> {
        let mut prog = Self {
            ops: [FlatNumOp::Nop; 12],
            len: 0,
            has_float: false,
        };
        Self::emit(je, slot_srcs, pcols, f64_cols, i64_cols, &mut prog)?;
        Some(prog)
    }

    fn emit<'a>(
        je: &JoinExpr,
        slot_srcs: &[SlotSource],
        pcols: &[&'a Col],
        f64_cols: &mut Vec<&'a [f64]>,
        i64_cols: &mut Vec<&'a Ints>,
        prog: &mut Self,
    ) -> Option<()> {
        let push = |p: &mut Self, op: FlatNumOp| -> Option<()> {
            let idx = p.len as usize;
            if idx >= p.ops.len() {
                return None;
            }
            p.ops[idx] = op;
            p.len += 1;
            Some(())
        };
        match je {
            JoinExpr::LitInt(i) => push(prog, FlatNumOp::ConstBits((*i as f64).to_bits())),
            JoinExpr::LitFloat(f) => {
                prog.has_float = true;
                push(prog, FlatNumOp::ConstBits(f.to_bits()))
            }
            JoinExpr::Slot(si) => {
                let SlotSource::Probe(pci) = *slot_srcs.get(*si)? else {
                    return None;
                };
                match *pcols.get(pci)? {
                    Col::Float(vals, nulls) if nulls.is_empty() => {
                        prog.has_float = true;
                        let sl_ptr = vals.as_ptr();
                        let pos =
                            if let Some(p) = f64_cols.iter().position(|s| s.as_ptr() == sl_ptr) {
                                p
                            } else {
                                let p = f64_cols.len();
                                f64_cols.push(vals.as_slice());
                                p
                            };
                        push(prog, FlatNumOp::ColF64(pos))
                    }
                    Col::Int(ints, nulls) if nulls.is_empty() => {
                        let ip = ints as *const Ints;
                        let pos =
                            if let Some(p) = i64_cols.iter().position(|x| std::ptr::eq(*x, ip)) {
                                p
                            } else {
                                let p = i64_cols.len();
                                i64_cols.push(ints);
                                p
                            };
                        push(prog, FlatNumOp::ColI64(pos))
                    }
                    _ => None,
                }
            }
            JoinExpr::Neg(x) => {
                Self::emit(x, slot_srcs, pcols, f64_cols, i64_cols, prog)?;
                push(prog, FlatNumOp::Neg)
            }
            JoinExpr::Arith(l, op @ (Operator::Add | Operator::Sub | Operator::Mul), r) => {
                let probe_f64_slice = |e: &JoinExpr| -> Option<&'a [f64]> {
                    let JoinExpr::Slot(si) = e else { return None };
                    let SlotSource::Probe(pci) = *slot_srcs.get(*si)? else {
                        return None;
                    };
                    match *pcols.get(pci)? {
                        Col::Float(vals, nulls) if nulls.is_empty() => Some(vals.as_slice()),
                        _ => None,
                    }
                };
                let is_lit_one = |e: &JoinExpr| -> bool {
                    matches!(e, JoinExpr::LitInt(1))
                        || matches!(e, JoinExpr::LitFloat(f) if (*f - 1.0).abs() == 0.0)
                };
                if *op == Operator::Mul {
                    let one_minus = |e: &JoinExpr| -> Option<&'a [f64]> {
                        match e {
                            JoinExpr::Arith(ll, Operator::Sub, rr) if is_lit_one(ll) => {
                                probe_f64_slice(rr)
                            }
                            _ => None,
                        }
                    };
                    let pair = probe_f64_slice(l)
                        .zip(one_minus(r))
                        .or_else(|| one_minus(l).zip(probe_f64_slice(r)).map(|(b, a)| (a, b)));
                    if let Some((sa, sb)) = pair {
                        prog.has_float = true;
                        let mut intern = |sl: &'a [f64]| -> usize {
                            let ptr = sl.as_ptr();
                            f64_cols
                                .iter()
                                .position(|s| s.as_ptr() == ptr)
                                .unwrap_or_else(|| {
                                    let p = f64_cols.len();
                                    f64_cols.push(sl);
                                    p
                                })
                        };
                        let ca = intern(sa);
                        let cb = intern(sb);
                        return push(prog, FlatNumOp::ColMulOneMinus(ca, cb));
                    }
                }
                Self::emit(l, slot_srcs, pcols, f64_cols, i64_cols, prog)?;
                Self::emit(r, slot_srcs, pcols, f64_cols, i64_cols, prog)?;
                push(
                    prog,
                    match op {
                        Operator::Add => FlatNumOp::Add,
                        Operator::Sub => FlatNumOp::Sub,
                        _ => FlatNumOp::Mul,
                    },
                )
            }
            _ => None,
        }
    }

    #[inline(always)]
    fn eval_row(&self, f64_cols: &[&[f64]], i64_cols: &[&Ints], r_idx: usize) -> f64 {
        let mut stk = [0.0f64; 12];
        let mut sp = 0usize;
        for i in 0..(self.len as usize) {
            match self.ops[i] {
                FlatNumOp::Nop => {}
                FlatNumOp::ColF64(c) => {
                    stk[sp] = f64_cols[c][r_idx];
                    sp += 1;
                }
                FlatNumOp::ColI64(c) => {
                    stk[sp] = i64_cols[c].at(r_idx) as f64;
                    sp += 1;
                }
                FlatNumOp::ConstBits(bits) => {
                    stk[sp] = f64::from_bits(bits);
                    sp += 1;
                }
                FlatNumOp::Neg => {
                    stk[sp - 1] = -stk[sp - 1];
                }
                FlatNumOp::Add => {
                    sp -= 1;
                    stk[sp - 1] += stk[sp];
                }
                FlatNumOp::Sub => {
                    sp -= 1;
                    stk[sp - 1] -= stk[sp];
                }
                FlatNumOp::Mul => {
                    sp -= 1;
                    stk[sp - 1] *= stk[sp];
                }
                FlatNumOp::ColMulOneMinus(ca, cb) => {
                    stk[sp] = f64_cols[ca][r_idx] * (1.0 - f64_cols[cb][r_idx]);
                    sp += 1;
                }
            }
        }
        stk[0]
    }
}

struct CompiledFlatAggPlan<'a> {
    f64_cols: Vec<&'a [f64]>,
    i64_cols: Vec<&'a Ints>,
    unique_progs: Vec<FlatNumProg>,
    /// For each `agg_specs[ai]`: `None` => `CountStar`/`Count` (`cnt` only); `Some(ui)` => index into `unique_progs`.
    spec_prog_idx: Vec<Option<usize>>,
}

fn try_compile_flat_agg_plan<'a>(
    agg_specs: &[AggSpec],
    slot_srcs: &[SlotSource],
    pcols: &[&'a Col],
) -> Option<CompiledFlatAggPlan<'a>> {
    if agg_specs.is_empty() || agg_specs.len() > 10 {
        return None;
    }
    let mut f64_cols: Vec<&'a [f64]> = Vec::new();
    let mut i64_cols: Vec<&'a Ints> = Vec::new();
    let mut unique_progs: Vec<FlatNumProg> = Vec::with_capacity(agg_specs.len());
    let mut spec_prog_idx: Vec<Option<usize>> = Vec::with_capacity(agg_specs.len());

    for spec in agg_specs {
        match spec.op {
            AggOp::CountStar => spec_prog_idx.push(None),
            AggOp::Count => {
                let je = spec.arg.as_ref()?;
                let _ = FlatNumProg::compile(je, slot_srcs, pcols, &mut f64_cols, &mut i64_cols)?;
                // Non-nullable `FlatNumProg` is never NULL, so `COUNT(expr) == COUNT(*)`!
                spec_prog_idx.push(None);
            }
            AggOp::Sum | AggOp::Avg => {
                let je = spec.arg.as_ref()?;
                let prog =
                    FlatNumProg::compile(je, slot_srcs, pcols, &mut f64_cols, &mut i64_cols)?;
                if matches!(spec.op, AggOp::Sum) && !prog.has_float {
                    // Preserve exact `i128` -> `OwnedVal::Int` semantics for pure integer `SUM`.
                    return None;
                }
                let ui = if let Some(pos) = unique_progs.iter().position(|p| *p == prog) {
                    pos
                } else {
                    let pos = unique_progs.len();
                    unique_progs.push(prog);
                    pos
                };
                spec_prog_idx.push(Some(ui));
            }
            _ => return None,
        }
    }

    Some(CompiledFlatAggPlan {
        f64_cols,
        i64_cols,
        unique_progs,
        spec_prog_idx,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum JoinFlatNumOp {
    Nop,
    ProbeF64(usize),
    ProbeI64(usize),
    BranchF64(u8, usize),
    BranchI64(u8, usize),
    ConstBits(u64),
    Neg,
    Add,
    Sub,
    Mul,
    BranchSelectMask(usize),
    ProbeSelectMask(usize),
    ProbeMulOneMinus(usize, usize),
}

type BranchDictMask<'a> = (u8, &'a [u32], Vec<u8>, u8);
type ProbeDictMask<'a> = (&'a [u32], Vec<u8>, u8);

#[derive(Clone, Copy, PartialEq, Eq)]
struct JoinFlatNumProg {
    ops: [JoinFlatNumOp; 24],
    len: u8,
    has_float: bool,
    int_exact_in_f64: bool,
}

impl JoinFlatNumProg {
    #[allow(clippy::too_many_arguments)]
    fn compile<'a>(
        je: &JoinExpr,
        slot_srcs: &[SlotSource],
        pcols: &[&'a Col],
        branches: &'a [BuiltBranch],
        pf64: &mut Vec<&'a [f64]>,
        pi64: &mut Vec<&'a Ints>,
        bf64: &mut Vec<&'a [f64]>,
        bi64: &mut Vec<&'a Ints>,
        bmasks: &mut Vec<BranchDictMask<'a>>,
        pmasks: &mut Vec<ProbeDictMask<'a>>,
    ) -> Option<Self> {
        let mut prog = Self {
            ops: [JoinFlatNumOp::Nop; 24],
            len: 0,
            has_float: false,
            int_exact_in_f64: true,
        };
        Self::emit(
            je, slot_srcs, pcols, branches, pf64, pi64, bf64, bi64, bmasks, pmasks, &mut prog,
        )?;
        Some(prog)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit<'a>(
        je: &JoinExpr,
        slot_srcs: &[SlotSource],
        pcols: &[&'a Col],
        branches: &'a [BuiltBranch],
        pf64: &mut Vec<&'a [f64]>,
        pi64: &mut Vec<&'a Ints>,
        bf64: &mut Vec<&'a [f64]>,
        bi64: &mut Vec<&'a Ints>,
        bmasks: &mut Vec<BranchDictMask<'a>>,
        pmasks: &mut Vec<ProbeDictMask<'a>>,
        prog: &mut Self,
    ) -> Option<()> {
        let push = |p: &mut Self, op: JoinFlatNumOp| -> Option<()> {
            let idx = p.len as usize;
            if idx >= p.ops.len() {
                return None;
            }
            p.ops[idx] = op;
            p.len += 1;
            Some(())
        };
        match je {
            JoinExpr::LitInt(i) => {
                if i.unsigned_abs() > (1u64 << 48) {
                    prog.int_exact_in_f64 = false;
                }
                push(prog, JoinFlatNumOp::ConstBits((*i as f64).to_bits()))
            }
            JoinExpr::LitFloat(f) => {
                prog.has_float = true;
                push(prog, JoinFlatNumOp::ConstBits(f.to_bits()))
            }
            JoinExpr::Slot(si) => match *slot_srcs.get(*si)? {
                SlotSource::Probe(pci) => match *pcols.get(pci)? {
                    Col::Float(vals, nulls) if nulls.is_empty() => {
                        prog.has_float = true;
                        let ptr = vals.as_ptr();
                        let pos =
                            pf64.iter()
                                .position(|s| s.as_ptr() == ptr)
                                .unwrap_or_else(|| {
                                    let p = pf64.len();
                                    pf64.push(vals.as_slice());
                                    p
                                });
                        push(prog, JoinFlatNumOp::ProbeF64(pos))
                    }
                    Col::Int(ints, nulls) if nulls.is_empty() => {
                        prog.int_exact_in_f64 = false;
                        let ptr = ints as *const Ints;
                        let pos = pi64
                            .iter()
                            .position(|x| std::ptr::eq(*x, ptr))
                            .unwrap_or_else(|| {
                                let p = pi64.len();
                                pi64.push(ints);
                                p
                            });
                        push(prog, JoinFlatNumOp::ProbeI64(pos))
                    }
                    _ => None,
                },
                SlotSource::Branch(bi, ci) => {
                    if bi > u8::MAX as usize {
                        return None;
                    }
                    let col = &branches.get(bi)?.cols.get(ci)?.data;
                    match col {
                        Col::Float(vals, nulls) if nulls.is_empty() => {
                            prog.has_float = true;
                            let ptr = vals.as_ptr();
                            let pos =
                                bf64.iter()
                                    .position(|s| s.as_ptr() == ptr)
                                    .unwrap_or_else(|| {
                                        let p = bf64.len();
                                        bf64.push(vals.as_slice());
                                        p
                                    });
                            push(prog, JoinFlatNumOp::BranchF64(bi as u8, pos))
                        }
                        Col::Int(ints, nulls) if nulls.is_empty() => {
                            prog.int_exact_in_f64 = false;
                            let ptr = ints as *const Ints;
                            let pos = bi64
                                .iter()
                                .position(|x| std::ptr::eq(*x, ptr))
                                .unwrap_or_else(|| {
                                    let p = bi64.len();
                                    bi64.push(ints);
                                    p
                                });
                            push(prog, JoinFlatNumOp::BranchI64(bi as u8, pos))
                        }
                        _ => None,
                    }
                }
            },
            JoinExpr::Neg(x) => {
                Self::emit(
                    x, slot_srcs, pcols, branches, pf64, pi64, bf64, bi64, bmasks, pmasks, prog,
                )?;
                push(prog, JoinFlatNumOp::Neg)
            }
            JoinExpr::Arith(l, op @ (Operator::Add | Operator::Sub | Operator::Mul), r) => {
                prog.int_exact_in_f64 = false;
                let probe_f64_slice = |e: &JoinExpr| -> Option<&'a [f64]> {
                    let JoinExpr::Slot(si) = e else { return None };
                    let SlotSource::Probe(pci) = *slot_srcs.get(*si)? else {
                        return None;
                    };
                    match *pcols.get(pci)? {
                        Col::Float(vals, nulls) if nulls.is_empty() => Some(vals.as_slice()),
                        _ => None,
                    }
                };
                let is_lit_one = |e: &JoinExpr| -> bool {
                    matches!(e, JoinExpr::LitInt(1))
                        || matches!(e, JoinExpr::LitFloat(f) if (*f - 1.0).abs() == 0.0)
                };
                if *op == Operator::Mul {
                    let one_minus = |e: &JoinExpr| -> Option<&'a [f64]> {
                        match e {
                            JoinExpr::Arith(ll, Operator::Sub, rr) if is_lit_one(ll) => {
                                probe_f64_slice(rr)
                            }
                            _ => None,
                        }
                    };
                    let pair = probe_f64_slice(l)
                        .zip(one_minus(r))
                        .or_else(|| one_minus(l).zip(probe_f64_slice(r)).map(|(b, a)| (a, b)));
                    if let Some((sa, sb)) = pair {
                        prog.has_float = true;
                        let mut intern = |sl: &'a [f64]| -> usize {
                            let ptr = sl.as_ptr();
                            pf64.iter()
                                .position(|s| s.as_ptr() == ptr)
                                .unwrap_or_else(|| {
                                    let p = pf64.len();
                                    pf64.push(sl);
                                    p
                                })
                        };
                        let ca = intern(sa);
                        let cb = intern(sb);
                        return push(prog, JoinFlatNumOp::ProbeMulOneMinus(ca, cb));
                    }
                }
                Self::emit(
                    l, slot_srcs, pcols, branches, pf64, pi64, bf64, bi64, bmasks, pmasks, prog,
                )?;
                Self::emit(
                    r, slot_srcs, pcols, branches, pf64, pi64, bf64, bi64, bmasks, pmasks, prog,
                )?;
                push(
                    prog,
                    match op {
                        Operator::Add => JoinFlatNumOp::Add,
                        Operator::Sub => JoinFlatNumOp::Sub,
                        _ => JoinFlatNumOp::Mul,
                    },
                )
            }
            JoinExpr::Case {
                operand: None,
                whens,
                else_expr: Some(else_e),
            } if whens.len() == 1 => {
                let (cond, then_e) = &whens[0];
                let mut cslots = HashSet::new();
                cond.collect_slots(&mut cslots);
                if cslots.len() != 1 {
                    return None;
                }
                let &only_s = cslots.iter().next()?;
                let tup_len = only_s + 1;
                let mask_op = match *slot_srcs.get(only_s)? {
                    SlotSource::Branch(bi, ci) if bi <= u8::MAX as usize => {
                        let Col::Text(codes, dict) = &branches.get(bi)?.cols.get(ci)?.data else {
                            return None;
                        };
                        if dict.len() > 4096 {
                            return None;
                        }
                        let mut tmp_tup = vec![BVal::Null; tup_len];
                        let mut mask = Vec::with_capacity(dict.len());
                        for ds in dict {
                            tmp_tup[only_s] = BVal::Str(ds.as_ref());
                            mask.push(u8::from(matches!(cond.eval(&tmp_tup), BVal::Bool(true))));
                        }
                        tmp_tup[only_s] = BVal::Null;
                        let null_true = u8::from(matches!(cond.eval(&tmp_tup), BVal::Bool(true)));
                        let m_idx = bmasks.len();
                        bmasks.push((bi as u8, codes.as_slice(), mask, null_true));
                        JoinFlatNumOp::BranchSelectMask(m_idx)
                    }
                    SlotSource::Probe(pci) => {
                        let Col::Text(codes, dict) = *pcols.get(pci)? else {
                            return None;
                        };
                        if dict.len() > 4096 {
                            return None;
                        }
                        let mut tmp_tup = vec![BVal::Null; tup_len];
                        let mut mask = Vec::with_capacity(dict.len());
                        for ds in dict {
                            tmp_tup[only_s] = BVal::Str(ds.as_ref());
                            mask.push(u8::from(matches!(cond.eval(&tmp_tup), BVal::Bool(true))));
                        }
                        tmp_tup[only_s] = BVal::Null;
                        let null_true = u8::from(matches!(cond.eval(&tmp_tup), BVal::Bool(true)));
                        let m_idx = pmasks.len();
                        pmasks.push((codes.as_slice(), mask, null_true));
                        JoinFlatNumOp::ProbeSelectMask(m_idx)
                    }
                    _ => return None,
                };
                Self::emit(
                    then_e, slot_srcs, pcols, branches, pf64, pi64, bf64, bi64, bmasks, pmasks,
                    prog,
                )?;
                Self::emit(
                    else_e, slot_srcs, pcols, branches, pf64, pi64, bf64, bi64, bmasks, pmasks,
                    prog,
                )?;
                push(prog, mask_op)
            }
            _ => None,
        }
    }
}

struct CompiledJoinFlatAggPlan<'a> {
    pf64: Vec<&'a [f64]>,
    pi64: Vec<&'a Ints>,
    bf64: Vec<&'a [f64]>,
    bi64: Vec<&'a Ints>,
    bmasks: Vec<BranchDictMask<'a>>,
    pmasks: Vec<ProbeDictMask<'a>>,
    progs: Vec<Option<JoinFlatNumProg>>,
}

impl CompiledJoinFlatAggPlan<'_> {
    #[inline(always)]
    fn eval_prog(&self, prog: &JoinFlatNumProg, r_idx: usize, chosen_b: &[usize]) -> f64 {
        let mut stk = [0.0f64; 24];
        let mut sp = 0usize;
        let pf64 = self.pf64.as_slice();
        let pi64 = self.pi64.as_slice();
        let bf64 = self.bf64.as_slice();
        let bi64 = self.bi64.as_slice();
        let bmasks = self.bmasks.as_slice();
        let pmasks = self.pmasks.as_slice();
        for i in 0..(prog.len as usize) {
            match prog.ops[i] {
                JoinFlatNumOp::Nop => {}
                JoinFlatNumOp::ProbeF64(c) => {
                    stk[sp] = pf64[c][r_idx];
                    sp += 1;
                }
                JoinFlatNumOp::ProbeI64(c) => {
                    stk[sp] = pi64[c].at(r_idx) as f64;
                    sp += 1;
                }
                JoinFlatNumOp::BranchF64(bi, c) => {
                    stk[sp] = bf64[c][chosen_b[bi as usize]];
                    sp += 1;
                }
                JoinFlatNumOp::BranchI64(bi, c) => {
                    stk[sp] = bi64[c].at(chosen_b[bi as usize]) as f64;
                    sp += 1;
                }
                JoinFlatNumOp::ConstBits(bits) => {
                    stk[sp] = f64::from_bits(bits);
                    sp += 1;
                }
                JoinFlatNumOp::Neg => {
                    stk[sp - 1] = -stk[sp - 1];
                }
                JoinFlatNumOp::Add => {
                    sp -= 1;
                    stk[sp - 1] += stk[sp];
                }
                JoinFlatNumOp::Sub => {
                    sp -= 1;
                    stk[sp - 1] -= stk[sp];
                }
                JoinFlatNumOp::Mul => {
                    sp -= 1;
                    stk[sp - 1] *= stk[sp];
                }
                JoinFlatNumOp::ProbeMulOneMinus(ca, cb) => {
                    stk[sp] = pf64[ca][r_idx] * (1.0 - pf64[cb][r_idx]);
                    sp += 1;
                }
                JoinFlatNumOp::BranchSelectMask(mi) => {
                    sp -= 1;
                    let else_v = stk[sp];
                    let then_v = stk[sp - 1];
                    let (bi, codes, ref mask, null_true) = bmasks[mi];
                    let c = codes[chosen_b[bi as usize]];
                    let cond_ok = if c == NULL_TEXT_CODE {
                        null_true != 0
                    } else {
                        mask[c as usize] != 0
                    };
                    stk[sp - 1] = if cond_ok { then_v } else { else_v };
                }
                JoinFlatNumOp::ProbeSelectMask(mi) => {
                    sp -= 1;
                    let else_v = stk[sp];
                    let then_v = stk[sp - 1];
                    let (codes, ref mask, null_true) = pmasks[mi];
                    let c = codes[r_idx];
                    let cond_ok = if c == NULL_TEXT_CODE {
                        null_true != 0
                    } else {
                        mask[c as usize] != 0
                    };
                    stk[sp - 1] = if cond_ok { then_v } else { else_v };
                }
            }
        }
        stk[0]
    }
}

fn try_compile_join_flat_aggs<'a>(
    agg_specs: &[AggSpec],
    slot_srcs: &[SlotSource],
    pcols: &[&'a Col],
    branches: &'a [BuiltBranch],
) -> Option<CompiledJoinFlatAggPlan<'a>> {
    if agg_specs.is_empty() || agg_specs.len() > 8 {
        return None;
    }
    let mut pf64 = Vec::new();
    let mut pi64 = Vec::new();
    let mut bf64 = Vec::new();
    let mut bi64 = Vec::new();
    let mut bmasks = Vec::new();
    let mut pmasks = Vec::new();
    let mut progs = Vec::with_capacity(agg_specs.len());
    for spec in agg_specs {
        match spec.op {
            AggOp::CountStar => progs.push(None),
            AggOp::Count => {
                let je = spec.arg.as_ref()?;
                let _ = JoinFlatNumProg::compile(
                    je,
                    slot_srcs,
                    pcols,
                    branches,
                    &mut pf64,
                    &mut pi64,
                    &mut bf64,
                    &mut bi64,
                    &mut bmasks,
                    &mut pmasks,
                )?;
                progs.push(None);
            }
            AggOp::Sum | AggOp::Avg => {
                let je = spec.arg.as_ref()?;
                let p = JoinFlatNumProg::compile(
                    je,
                    slot_srcs,
                    pcols,
                    branches,
                    &mut pf64,
                    &mut pi64,
                    &mut bf64,
                    &mut bi64,
                    &mut bmasks,
                    &mut pmasks,
                )?;
                if matches!(spec.op, AggOp::Sum) && !p.has_float && !p.int_exact_in_f64 {
                    return None;
                }
                progs.push(Some(p));
            }
            _ => return None,
        }
    }
    Some(CompiledJoinFlatAggPlan {
        pf64,
        pi64,
        bf64,
        bi64,
        bmasks,
        pmasks,
        progs,
    })
}

enum FastSegProbeKey<'a> {
    Key1(&'a Ints, &'a [bool]),
    Key2(&'a Ints, &'a [bool], &'a Ints, &'a [bool]),
}

enum FastBranchResidual<'a> {
    BranchIntEq {
        b1: usize,
        ints1: &'a Ints,
        nulls1: &'a [bool],
        b2: usize,
        ints2: &'a Ints,
        nulls2: &'a [bool],
    },
    BranchTextPairOr {
        b1: usize,
        codes1: &'a [u32],
        b2: usize,
        codes2: &'a [u32],
        pair_a: Option<(u32, u32)>,
        pair_b: Option<(u32, u32)>,
    },
}

fn try_compile_fast_branch_residuals<'a>(
    residuals: &[JoinExpr],
    slot_srcs: &[SlotSource],
    branches: &'a [BuiltBranch],
) -> Option<Vec<FastBranchResidual<'a>>> {
    fn match_slot_str_eq(e: &JoinExpr) -> Option<(usize, &str)> {
        match e {
            JoinExpr::Cmp(l, Operator::Eq, r) => match (l.as_ref(), r.as_ref()) {
                (JoinExpr::Slot(s), JoinExpr::LitStr(lit))
                | (JoinExpr::LitStr(lit), JoinExpr::Slot(s)) => Some((*s, lit.as_str())),
                _ => None,
            },
            _ => None,
        }
    }

    let mut out = Vec::with_capacity(residuals.len());
    for r in residuals {
        match r {
            JoinExpr::Cmp(lhs, Operator::Eq, rhs) => {
                let (JoinExpr::Slot(s1), JoinExpr::Slot(s2)) = (lhs.as_ref(), rhs.as_ref()) else {
                    return None;
                };
                let (SlotSource::Branch(b1, c1), SlotSource::Branch(b2, c2)) =
                    (*slot_srcs.get(*s1)?, *slot_srcs.get(*s2)?)
                else {
                    return None;
                };
                let Col::Int(ref ints1, ref nulls1) = branches.get(b1)?.cols.get(c1)?.data else {
                    return None;
                };
                let Col::Int(ref ints2, ref nulls2) = branches.get(b2)?.cols.get(c2)?.data else {
                    return None;
                };
                out.push(FastBranchResidual::BranchIntEq {
                    b1,
                    ints1,
                    nulls1: nulls1.as_slice(),
                    b2,
                    ints2,
                    nulls2: nulls2.as_slice(),
                });
            }
            JoinExpr::Or(left_or, right_or) => {
                let (JoinExpr::And(la1, la2), JoinExpr::And(ra1, ra2)) =
                    (left_or.as_ref(), right_or.as_ref())
                else {
                    return None;
                };
                let ((ls1, lstr1), (ls2, lstr2)) =
                    (match_slot_str_eq(la1)?, match_slot_str_eq(la2)?);
                let ((rs1, rstr1), (rs2, rstr2)) =
                    (match_slot_str_eq(ra1)?, match_slot_str_eq(ra2)?);
                let (r_for_s1, r_for_s2) = if rs1 == ls1 && rs2 == ls2 {
                    (rstr1, rstr2)
                } else if rs1 == ls2 && rs2 == ls1 {
                    (rstr2, rstr1)
                } else {
                    return None;
                };
                let (SlotSource::Branch(b1, c1), SlotSource::Branch(b2, c2)) =
                    (*slot_srcs.get(ls1)?, *slot_srcs.get(ls2)?)
                else {
                    return None;
                };
                let Col::Text(ref codes1, ref dict1) = branches.get(b1)?.cols.get(c1)?.data else {
                    return None;
                };
                let Col::Text(ref codes2, ref dict2) = branches.get(b2)?.cols.get(c2)?.data else {
                    return None;
                };
                let find_code = |dict: &[Arc<str>], target: &str| -> Option<u32> {
                    dict.iter()
                        .position(|d| d.as_ref() == target)
                        .map(|p| p as u32)
                };
                let pair_a = match (find_code(dict1, lstr1), find_code(dict2, lstr2)) {
                    (Some(ca), Some(cb)) => Some((ca, cb)),
                    _ => None,
                };
                let pair_b = match (find_code(dict1, r_for_s1), find_code(dict2, r_for_s2)) {
                    (Some(ca), Some(cb)) => Some((ca, cb)),
                    _ => None,
                };
                out.push(FastBranchResidual::BranchTextPairOr {
                    b1,
                    codes1: codes1.as_slice(),
                    b2,
                    codes2: codes2.as_slice(),
                    pair_a,
                    pair_b,
                });
            }
            _ => return None,
        }
    }
    Some(out)
}

#[inline(always)]
fn eval_fast_branch_residuals(checks: &[FastBranchResidual<'_>], chosen_b: &[usize]) -> bool {
    for chk in checks {
        match *chk {
            FastBranchResidual::BranchIntEq {
                b1,
                ints1,
                nulls1,
                b2,
                ints2,
                nulls2,
            } => {
                let r1 = chosen_b[b1];
                let r2 = chosen_b[b2];
                if nl(nulls1, r1) || nl(nulls2, r2) || ints1.at(r1) != ints2.at(r2) {
                    return false;
                }
            }
            FastBranchResidual::BranchTextPairOr {
                b1,
                codes1,
                b2,
                codes2,
                pair_a,
                pair_b,
            } => {
                let c1 = codes1[chosen_b[b1]];
                let c2 = codes2[chosen_b[b2]];
                if c1 == NULL_TEXT_CODE || c2 == NULL_TEXT_CODE {
                    return false;
                }
                let ok_a = pair_a.is_some_and(|(a1, a2)| c1 == a1 && c2 == a2);
                let ok_b = pair_b.is_some_and(|(a1, a2)| c1 == a1 && c2 == a2);
                if !ok_a && !ok_b {
                    return false;
                }
            }
        }
    }
    true
}

#[inline(always)]
fn probe_unique_branches_preunwrapped(
    probe_row: usize,
    fast_keys: &[FastSegProbeKey<'_>],
    branches: &[BuiltBranch],
    chosen_b: &mut [usize],
) -> bool {
    for (bi, (fk, b)) in fast_keys.iter().zip(branches.iter()).enumerate() {
        match *fk {
            FastSegProbeKey::Key1(ints, nulls) => {
                if nl(nulls, probe_row) {
                    return false;
                }
                let Some(b_row) = b.probe_single_1(ints.at(probe_row)) else {
                    return false;
                };
                chosen_b[bi] = b_row as usize;
            }
            FastSegProbeKey::Key2(i1, n1, i2, n2) => {
                if nl(n1, probe_row) || nl(n2, probe_row) {
                    return false;
                }
                let Some(b_row) = b.probe_single_2(i1.at(probe_row), i2.at(probe_row)) else {
                    return false;
                };
                chosen_b[bi] = b_row as usize;
            }
        }
    }
    true
}

/// Non-recursive flat dimension probe when every Snowflake branch is `1:1`/`N:1` unique (`Q05`, `Q07`, `Q08`, `Q09`, `Q12`, `Q21`).
#[inline(always)]
fn probe_unique_branches_flat(
    probe_row: usize,
    pcols: &[&Col],
    branches: &[BuiltBranch],
    branch_probe_key_idxs: &[Vec<usize>],
    chosen_b: &mut [usize],
) -> bool {
    for (bi, b) in branches.iter().enumerate() {
        let kidxs = &branch_probe_key_idxs[bi];
        if kidxs.len() == 1 {
            let BVal::Int(k) = read_col_bval(pcols[kidxs[0]], probe_row) else {
                return false;
            };
            let Some(b_row) = b.probe_single_1(k) else {
                return false;
            };
            chosen_b[bi] = b_row as usize;
        } else if kidxs.len() == 2 {
            let (BVal::Int(k1), BVal::Int(k2)) = (
                read_col_bval(pcols[kidxs[0]], probe_row),
                read_col_bval(pcols[kidxs[1]], probe_row),
            ) else {
                return false;
            };
            let Some(b_row) = b.probe_single_2(k1, k2) else {
                return false;
            };
            chosen_b[bi] = b_row as usize;
        } else {
            return false;
        }
    }
    true
}

fn post_agg_uses_any_group(pe: &PostAggExpr) -> bool {
    match pe {
        PostAggExpr::Group(_) => true,
        PostAggExpr::Agg(_) | PostAggExpr::Lit(_) => false,
        PostAggExpr::Neg(inner) => post_agg_uses_any_group(inner),
        PostAggExpr::Binary(l, _, r) => post_agg_uses_any_group(l) || post_agg_uses_any_group(r),
    }
}

fn post_agg_uses_other_group(pe: &PostAggExpr, allowed_gi: usize) -> bool {
    match pe {
        PostAggExpr::Group(gi) => *gi != allowed_gi,
        PostAggExpr::Agg(_) | PostAggExpr::Lit(_) => false,
        PostAggExpr::Neg(inner) => post_agg_uses_other_group(inner, allowed_gi),
        PostAggExpr::Binary(l, _, r) => {
            post_agg_uses_other_group(l, allowed_gi) || post_agg_uses_other_group(r, allowed_gi)
        }
    }
}

/// Build a Snowflake branch tree rooted at `root_ri` (`root_ri != probe_ri`) post-order,
/// with top-down FK semi-join pushdown when `node` is filtered and `child` is large & unfiltered!
#[allow(clippy::too_many_arguments)]
fn build_snowflake_branch(
    root_ri: usize,
    probe_attach: &[(String, String)], // `(probe_col, root_col)` (1 or 2 keys)
    branch_nodes: &[usize],
    tree_children: &HashMap<usize, Vec<(usize, String, String)>>, // `parent -> [(child, parent_col, child_col)]`
    rels: &[RelEntry],
    local_filters: &mut [Vec<LocalFilter>],
    needed_cols_by_rel: &[HashSet<String>],
) -> Option<BuiltBranch> {
    fn collect_surviving_fk_set(
        node: usize,
        fk_col_name: &str,
        rels: &[RelEntry],
        filters: &[LocalFilter],
        child_total_rows: usize,
    ) -> Option<IntKeySet> {
        let resolved_fk = rels[node].rel.resolve_col_name(fk_col_name)?;
        if !rels[node].rel.col_is_int(&resolved_fk) {
            return None;
        }
        let n_segs = rels[node].rel.num_segments();
        let fk_refs = [resolved_fk.as_str()];
        if let Some((lo, hi)) = rels[node].rel.col_int_bounds_any(&resolved_fk) {
            let span = (hi as i128) - (lo as i128);
            if (0..=64_000_000).contains(&span) {
                let nwords = ((span as usize) + 64) / 64;
                let atomic_words: Vec<std::sync::atomic::AtomicU64> = (0..nwords)
                    .map(|_| std::sync::atomic::AtomicU64::new(0))
                    .collect();
                let total_fk = std::sync::atomic::AtomicUsize::new(0);
                let abort = std::sync::atomic::AtomicBool::new(false);
                let max_fk = 4_000_000usize.min(child_total_rows / 2);
                (0..n_segs).into_par_iter().for_each(|si| {
                    if abort.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    let Some(loaded) = rels[node]
                        .rel
                        .load_filtered_segment(si, &fk_refs, filters)
                    else {
                        abort.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    };
                    let Some((seg, sel)) = loaded else {
                        return;
                    };
                    let Some(Col::Int(ints, nulls)) = seg.tc().cols.get(&resolved_fk) else {
                        abort.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    };
                    let mut seg_cnt = 0usize;
                    if nulls.is_empty() {
                        seg_cnt = sel.len();
                        let prev_tot = total_fk.fetch_add(seg_cnt, std::sync::atomic::Ordering::Relaxed);
                        if prev_tot + seg_cnt > max_fk {
                            abort.store(true, std::sync::atomic::Ordering::Relaxed);
                            return;
                        }
                        for &r_u32 in &sel {
                            set_atomic_bit_ttas(&atomic_words, lo, ints.at(r_u32 as usize));
                        }
                    } else {
                        for &r_u32 in &sel {
                            let ri = r_u32 as usize;
                            if !nl(nulls, ri) {
                                seg_cnt += 1;
                                set_atomic_bit_ttas(&atomic_words, lo, ints.at(ri));
                            }
                        }
                        let prev_tot = total_fk.fetch_add(seg_cnt, std::sync::atomic::Ordering::Relaxed);
                        if prev_tot + seg_cnt > max_fk {
                            abort.store(true, std::sync::atomic::Ordering::Relaxed);
                            return;
                        }
                    }
                });
                if abort.load(std::sync::atomic::Ordering::Relaxed) {
                    return None;
                }
                return Some(IntKeySet::Dense(Arc::new(DenseKeyBits::from_atomic_words(
                    lo,
                    atomic_words,
                ))));
            }
        }
        let seg_keys: Vec<Vec<i64>> = (0..n_segs)
            .into_par_iter()
            .map(|si| {
                let Some((seg, sel)) = rels[node]
                    .rel
                    .load_filtered_segment(si, &fk_refs, filters)?
                else {
                    return Some(Vec::new());
                };
                let Col::Int(ref ints, ref nulls) = *seg.tc().cols.get(&resolved_fk)? else {
                    return None;
                };
                let mut out = Vec::with_capacity(sel.len());
                for &r_u32 in &sel {
                    let ri = r_u32 as usize;
                    if !nl(nulls, ri) {
                        out.push(ints.at(ri));
                    }
                }
                Some(out)
            })
            .collect::<Option<Vec<_>>>()?;
        let total_fk: usize = seg_keys.iter().map(Vec::len).sum();
        if total_fk > 4_000_000 || total_fk.saturating_mul(2) > child_total_rows {
            return None;
        }
        let mut all_fk = Vec::with_capacity(total_fk);
        for sk in seg_keys {
            all_fk.extend(sk);
        }
        Some(IntKeySet::from_vec(all_fk))
    }

    fn node_subtree_has_filter(
        start: usize,
        tree_children: &HashMap<usize, Vec<(usize, String, String)>>,
        local_filters: &[Vec<LocalFilter>],
    ) -> bool {
        if !local_filters[start].is_empty() {
            return true;
        }
        if let Some(ch) = tree_children.get(&start) {
            for &(c_ri, _, _) in ch {
                if node_subtree_has_filter(c_ri, tree_children, local_filters) {
                    return true;
                }
            }
        }
        false
    }

    // Post-order build: build every child of `node` first so its surviving PK set pushes into `node`!
    fn materialize_node(
        node: usize,
        parent_join_cols: &[String],
        tree_children: &HashMap<usize, Vec<(usize, String, String)>>,
        rels: &[RelEntry],
        local_filters: &mut [Vec<LocalFilter>],
        needed_cols_by_rel: &[HashSet<String>],
    ) -> Option<Vec<CompactCol>> {
        let children = tree_children.get(&node).cloned().unwrap_or_default();
        let mut built_children: Vec<(String, BuiltBranch)> = Vec::with_capacity(children.len());
        let node_rows = rels[node].rel.total_rows();
        for (child_ri, parent_col, child_col) in &children {
            // Top-down semi-join pushdown (`Q10`: filtered `orders` -> completely unfiltered `1.5M` `customer`).
            // Skip scanning a much larger `node` (`15M` `orders` in `Q05`/`Q07`/`Q08`) when `child_ri`'s own
            // subtree is ALREADY filtered by a small dimension (`25`-row `nation` / `region`)!
            let child_rows = rels[*child_ri].rel.total_rows();
            let skip_for_filtered_descendant = child_rows.saturating_mul(4) <= node_rows
                && node_subtree_has_filter(*child_ri, tree_children, local_filters);
            if !skip_for_filtered_descendant
                && !local_filters[node].is_empty()
                && local_filters[*child_ri].is_empty()
                && child_rows >= 10_000
                && let Some(fk_set) = collect_surviving_fk_set(
                    node,
                    parent_col,
                    rels,
                    &local_filters[node],
                    child_rows,
                )
            {
                push_intersect_key_in(&mut local_filters[*child_ri], child_col.clone(), fk_set);
            }

            let child_cols = materialize_node(
                *child_ri,
                std::slice::from_ref(child_col),
                tree_children,
                rels,
                local_filters,
                needed_cols_by_rel,
            )?;
            // Extract key vector for `(*child_ri, child_col)`
            let kc_pos = child_cols
                .iter()
                .position(|c| c.id.0 == *child_ri && c.id.1.eq_ignore_ascii_case(child_col))?;
            let Col::Int(ref k_ints, ref k_nulls) = child_cols[kc_pos].data else {
                return None;
            };
            let mut ckeys = Vec::with_capacity(k_ints.len());
            for i in 0..k_ints.len() {
                if !nl(k_nulls, i) {
                    ckeys.push(k_ints.at(i));
                } else {
                    return None;
                }
            }
            let cb = BuiltBranch::from_rows_1key(parent_col.clone(), &ckeys, child_cols);
            if let Some(ks) = cb.key_set_1() {
                push_intersect_key_in(&mut local_filters[node], parent_col.clone(), ks);
            }
            built_children.push((parent_col.clone(), cb));
        }

        // Determine columns to read from `node`
        let mut node_cols_set = needed_cols_by_rel[node].clone();
        for pc in parent_join_cols {
            if let Some(rc) = rels[node].rel.resolve_col_name(pc) {
                node_cols_set.insert(rc);
            }
        }
        let mut resolved_child_fks: Vec<String> = Vec::with_capacity(built_children.len());
        for (pcol, _) in &built_children {
            let rc = rels[node].rel.resolve_col_name(pcol)?;
            node_cols_set.insert(rc.clone());
            resolved_child_fks.push(rc);
        }
        if node_cols_set.is_empty()
            && let Some(first_c) = rels[node].rel.col_order().first()
        {
            node_cols_set.insert(first_c.clone());
        }
        let keep_node_cols: Vec<String> = node_cols_set.into_iter().collect();
        let keep_refs: Vec<&str> = keep_node_cols.iter().map(String::as_str).collect();

        // Prepare output builders for `keep_node_cols` + all `built_children` columns
        let mut out_builders: Option<(Vec<(usize, String)>, Vec<ColBuilder>)> = None;

        let n_segs = rels[node].rel.num_segments();

        // Parallel 32-way leaf AND unique-child interior Snowflake materializer (`orders ⋈ customer ⋈ nation`
        // in `Q03, Q05, Q07, Q08, Q10` and `partsupp ⋈ {part, supplier}` in `Q09, Q02, Q20`):
        // Loads + filters + probes unique children + compacts all segments in parallel across all Rayon threads,
        // and scatters both node columns and pre-indexed child columns with `0` `Vec` reallocations!
        let all_children_unique_1 = built_children.iter().all(|(_, cb)| {
            matches!(
                cb.lookup,
                BranchLookup::DenseUnique1 { .. }
                    | BranchLookup::PackedU32Unique1 { .. }
                    | BranchLookup::HashUnique1(_)
            )
        });
        if n_segs >= 1 && all_children_unique_1 {
            type SegMatEntry = (usize, Vec<Col>, Vec<Vec<u32>>);
            let build_one_seg = |si: usize| -> Option<Option<SegMatEntry>> {
                if local_filters[node].is_empty() && built_children.is_empty() {
                    let mut seg = rels[node].rel.load_segment(si, &keep_refs)?;
                    let seg_len = seg.tc().len;
                    if seg_len == 0 {
                        return Some(None);
                    }
                    let mut out_c = Vec::with_capacity(keep_node_cols.len());
                    match &mut seg {
                        SegData::Owned(tc) => {
                            for kc in &keep_node_cols {
                                out_c.push(tc.cols.remove(kc)?);
                            }
                        }
                        SegData::Borrowed(tc) => {
                            for kc in &keep_node_cols {
                                out_c.push(tc.cols.get(kc)?.clone());
                            }
                        }
                    }
                    return Some(Some((seg_len, out_c, Vec::new())));
                }
                let Some((seg, sel)) =
                    rels[node]
                        .rel
                        .load_filtered_segment(si, &keep_refs, &local_filters[node])?
                else {
                    return Some(None);
                };
                if sel.is_empty() {
                    return Some(None);
                }
                let tc = seg.tc();
                if built_children.is_empty() {
                    let mut out_c = Vec::with_capacity(keep_node_cols.len());
                    for kc in &keep_node_cols {
                        let src_col = tc.cols.get(kc)?;
                        out_c.push(compact_single_col_selected(src_col, &sel)?);
                    }
                    return Some(Some((sel.len(), out_c, Vec::new())));
                }

                let mut fk_int_cols: Vec<(&Ints, &[bool])> =
                    Vec::with_capacity(resolved_child_fks.len());
                for fk in &resolved_child_fks {
                    let Col::Int(ref ints, ref nls) = *tc.cols.get(fk)? else {
                        return None;
                    };
                    fk_int_cols.push((ints, nls.as_slice()));
                }
                let mut matched_sel: Vec<u32> = Vec::with_capacity(sel.len());
                let mut child_rows_per_branch: Vec<Vec<u32>> = (0..built_children.len())
                    .map(|_| Vec::with_capacity(sel.len()))
                    .collect();
                let mut cur_crows = [0u32; 8];
                let use_stack = built_children.len() <= 8;
                let mut heap_crows = if use_stack {
                    Vec::new()
                } else {
                    vec![0u32; built_children.len()]
                };
                'row_loop: for &r_u32 in &sel {
                    let r = r_u32 as usize;
                    for (chi, ((ints, nls), (_, cb))) in
                        fk_int_cols.iter().zip(built_children.iter()).enumerate()
                    {
                        if nl(nls, r) {
                            continue 'row_loop;
                        }
                        let Some(crow) = cb.probe_single_1(ints.at(r)) else {
                            continue 'row_loop;
                        };
                        if use_stack {
                            cur_crows[chi] = crow;
                        } else {
                            heap_crows[chi] = crow;
                        }
                    }
                    matched_sel.push(r_u32);
                    for (chi, slot) in child_rows_per_branch.iter_mut().enumerate() {
                        slot.push(if use_stack {
                            cur_crows[chi]
                        } else {
                            heap_crows[chi]
                        });
                    }
                }
                if matched_sel.is_empty() {
                    return Some(None);
                }
                let mut out_c = Vec::with_capacity(keep_node_cols.len());
                for kc in &keep_node_cols {
                    let src_col = tc.cols.get(kc)?;
                    out_c.push(compact_single_col_selected(src_col, &matched_sel)?);
                }
                Some(Some((matched_sel.len(), out_c, child_rows_per_branch)))
            };
            let seg_cols_opt: Option<Vec<Option<SegMatEntry>>> = if n_segs == 1 {
                build_one_seg(0).map(|x| vec![x])
            } else {
                (0..n_segs).into_par_iter().map(build_one_seg).collect()
            };
            let mut seg_entries: Vec<SegMatEntry> = seg_cols_opt?.into_iter().flatten().collect();
            if seg_entries.len() == 1 {
                let (slen, one_cols, crows_vec) = seg_entries.pop()?;
                let child_col_count: usize =
                    built_children.iter().map(|(_, cb)| cb.cols.len()).sum();
                let mut final_cols = Vec::with_capacity(keep_node_cols.len() + child_col_count);
                for (kc, col_data) in keep_node_cols.iter().zip(one_cols.into_iter()) {
                    final_cols.push(CompactCol {
                        id: (node, kc.clone()),
                        data: col_data,
                    });
                }
                for (chi, (_, cb)) in built_children.iter().enumerate() {
                    let crows = &crows_vec[chi];
                    for cc in &cb.cols {
                        let scattered = match &cc.data {
                            Col::Int(c_ints, c_nls) => {
                                let has_nl = !c_nls.is_empty();
                                let mut vals = Vec::with_capacity(slen);
                                let mut nulls = if has_nl {
                                    Vec::with_capacity(slen)
                                } else {
                                    Vec::new()
                                };
                                for &cr_u32 in crows {
                                    let cr = cr_u32 as usize;
                                    vals.push(c_ints.at(cr));
                                    if has_nl {
                                        nulls.push(c_nls[cr]);
                                    }
                                }
                                Col::Int(Ints::I64(vals), nulls)
                            }
                            Col::Float(c_fvals, c_nls) => {
                                let has_nl = !c_nls.is_empty();
                                let mut vals = Vec::with_capacity(slen);
                                let mut nulls = if has_nl {
                                    Vec::with_capacity(slen)
                                } else {
                                    Vec::new()
                                };
                                for &cr_u32 in crows {
                                    let cr = cr_u32 as usize;
                                    vals.push(c_fvals[cr]);
                                    if has_nl {
                                        nulls.push(c_nls[cr]);
                                    }
                                }
                                Col::Float(vals, nulls)
                            }
                            Col::Text(c_codes, c_dict) => {
                                let mut codes = Vec::with_capacity(slen);
                                for &cr_u32 in crows {
                                    codes.push(c_codes[cr_u32 as usize]);
                                                                }
                                Col::Text(codes, c_dict.clone())
                            }
                            Col::Other => return None,
                        };
                        final_cols.push(CompactCol {
                            id: cc.id.clone(),
                            data: scattered,
                        });
                    }
                }
                return Some(final_cols);
            } else if !seg_entries.is_empty() {
                let mut offsets = Vec::with_capacity(seg_entries.len());
                let mut total_rows = 0usize;
                for (slen, _, _) in &seg_entries {
                    offsets.push(total_rows);
                    total_rows += *slen;
                }
                let child_col_count: usize =
                    built_children.iter().map(|(_, cb)| cb.cols.len()).sum();
                let mut final_cols = Vec::with_capacity(keep_node_cols.len() + child_col_count);
                for (ci, kc) in keep_node_cols.iter().enumerate() {
                    let merged = match &seg_entries[0].1[ci] {
                        Col::Int(..) => {
                            let any_null = seg_entries.iter().any(|(_, cols, _)| {
                                matches!(&cols[ci], Col::Int(_, nl) if !nl.is_empty())
                            });
                            let all_fit_i32 = seg_entries.iter().all(|(_, cols, _)| {
                                matches!(
                                    &cols[ci],
                                    Col::Int(
                                        Ints::I8(_) | Ints::I16(_) | Ints::I32(_),
                                        _
                                    )
                                )
                            });
                            let atomic_nulls: Vec<std::sync::atomic::AtomicBool> = if any_null {
                                (0..total_rows)
                                    .into_par_iter()
                                    .map(|_| std::sync::atomic::AtomicBool::new(false))
                                    .collect()
                            } else {
                                Vec::new()
                            };
                            let merged_ints = if all_fit_i32 {
                                let atomic_vals: Vec<std::sync::atomic::AtomicI32> = (0..total_rows)
                                    .into_par_iter()
                                    .map(|_| std::sync::atomic::AtomicI32::new(0))
                                    .collect();
                                seg_entries.par_iter().zip(offsets.par_iter()).for_each(
                                    |((slen, cols, _), &off)| {
                                        if let Col::Int(ints, nls) = &cols[ci] {
                                            for r in 0..*slen {
                                                atomic_vals[off + r].store(
                                                    ints.at(r) as i32,
                                                    std::sync::atomic::Ordering::Relaxed,
                                                );
                                                if any_null && !nls.is_empty() && nls[r] {
                                                    atomic_nulls[off + r].store(
                                                        true,
                                                        std::sync::atomic::Ordering::Relaxed,
                                                    );
                                                }
                                            }
                                        }
                                    },
                                );
                                let vals: Vec<i32> = atomic_vals
                                    .into_iter()
                                    .map(std::sync::atomic::AtomicI32::into_inner)
                                    .collect();
                                Ints::I32(vals)
                            } else {
                                let atomic_vals: Vec<std::sync::atomic::AtomicI64> = (0..total_rows)
                                    .into_par_iter()
                                    .map(|_| std::sync::atomic::AtomicI64::new(0))
                                    .collect();
                                seg_entries.par_iter().zip(offsets.par_iter()).for_each(
                                    |((slen, cols, _), &off)| {
                                        if let Col::Int(ints, nls) = &cols[ci] {
                                            for r in 0..*slen {
                                                atomic_vals[off + r].store(
                                                    ints.at(r),
                                                    std::sync::atomic::Ordering::Relaxed,
                                                );
                                                if any_null && !nls.is_empty() && nls[r] {
                                                    atomic_nulls[off + r].store(
                                                        true,
                                                        std::sync::atomic::Ordering::Relaxed,
                                                    );
                                                }
                                            }
                                        }
                                    },
                                );
                                let vals: Vec<i64> = atomic_vals
                                    .into_iter()
                                    .map(std::sync::atomic::AtomicI64::into_inner)
                                    .collect();
                                Ints::I64(vals)
                            };
                            let nulls: Vec<bool> = atomic_nulls
                                .into_iter()
                                .map(std::sync::atomic::AtomicBool::into_inner)
                                .collect();
                            Col::Int(merged_ints, nulls)
                        }
                        Col::Float(..) => {
                            let any_null = seg_entries.iter().any(|(_, cols, _)| {
                                matches!(&cols[ci], Col::Float(_, nl) if !nl.is_empty())
                            });
                            let atomic_bits: Vec<std::sync::atomic::AtomicU64> = (0..total_rows)
                                .into_par_iter()
                                .map(|_| std::sync::atomic::AtomicU64::new(0))
                                .collect();
                            let atomic_nulls: Vec<std::sync::atomic::AtomicBool> = if any_null {
                                (0..total_rows)
                                    .into_par_iter()
                                    .map(|_| std::sync::atomic::AtomicBool::new(false))
                                    .collect()
                            } else {
                                Vec::new()
                            };
                            seg_entries.par_iter().zip(offsets.par_iter()).for_each(
                                |((slen, cols, _), &off)| {
                                    if let Col::Float(fvals, nls) = &cols[ci] {
                                        for r in 0..*slen {
                                            atomic_bits[off + r].store(
                                                fvals[r].to_bits(),
                                                std::sync::atomic::Ordering::Relaxed,
                                            );
                                            if any_null && !nls.is_empty() && nls[r] {
                                                atomic_nulls[off + r].store(
                                                    true,
                                                    std::sync::atomic::Ordering::Relaxed,
                                                );
                                            }
                                        }
                                    }
                                },
                            );
                            let vals: Vec<f64> = atomic_bits
                                .into_iter()
                                .map(|a| f64::from_bits(a.into_inner()))
                                .collect();
                            let nulls: Vec<bool> = atomic_nulls
                                .into_iter()
                                .map(std::sync::atomic::AtomicBool::into_inner)
                                .collect();
                            Col::Float(vals, nulls)
                        }
                        Col::Text(..) => {
                            let mut global_dict: Vec<Arc<str>> = Vec::new();
                            let mut global_map: FxMap<Arc<str>, u32> = FxMap::default();
                            let mut seg_luts: Vec<Vec<u32>> = Vec::with_capacity(seg_entries.len());
                            for (_, cols, _) in &seg_entries {
                                let Col::Text(_, sdict) = &cols[ci] else {
                                    return None;
                                };
                                let mut lut = Vec::with_capacity(sdict.len());
                                for ds in sdict {
                                    if let Some(&gc) = global_map.get(ds) {
                                        lut.push(gc);
                                    } else {
                                        let gc = global_dict.len() as u32;
                                        global_dict.push(ds.clone());
                                        global_map.insert(ds.clone(), gc);
                                        lut.push(gc);
                                    }
                                }
                                seg_luts.push(lut);
                            }
                            let atomic_codes: Vec<std::sync::atomic::AtomicU32> = (0..total_rows)
                                .into_par_iter()
                                .map(|_| std::sync::atomic::AtomicU32::new(NULL_TEXT_CODE))
                                .collect();
                            seg_entries
                                .par_iter()
                                .zip(offsets.par_iter())
                                .zip(seg_luts.par_iter())
                                .for_each(|(((slen, cols, _), &off), lut)| {
                                    if let Col::Text(scodes, _) = &cols[ci] {
                                        for r in 0..*slen {
                                            let sc = scodes[r];
                                            let gc = if sc == NULL_TEXT_CODE {
                                                NULL_TEXT_CODE
                                            } else {
                                                lut.get(sc as usize)
                                                    .copied()
                                                    .unwrap_or(NULL_TEXT_CODE)
                                            };
                                            atomic_codes[off + r]
                                                .store(gc, std::sync::atomic::Ordering::Relaxed);
                                        }
                                    }
                                });
                            let codes: Vec<u32> = atomic_codes
                                .into_iter()
                                .map(std::sync::atomic::AtomicU32::into_inner)
                                .collect();
                            Col::Text(codes, global_dict)
                        }
                        Col::Other => return None,
                    };
                    final_cols.push(CompactCol {
                        id: (node, kc.clone()),
                        data: merged,
                    });
                }

                // Scatter pre-indexed unique child columns in parallel across `offsets` (`0` dictionary rebuild!)
                for (chi, (_, cb)) in built_children.iter().enumerate() {
                    for cc in &cb.cols {
                        let merged_child = match &cc.data {
                            Col::Int(c_ints, c_nls) => {
                                let has_nl = !c_nls.is_empty();
                                let atomic_vals: Vec<std::sync::atomic::AtomicI64> = (0
                                    ..total_rows)
                                    .into_par_iter()
                                    .map(|_| std::sync::atomic::AtomicI64::new(0))
                                    .collect();
                                let atomic_nulls: Vec<std::sync::atomic::AtomicBool> = if has_nl {
                                    (0..total_rows)
                                        .into_par_iter()
                                        .map(|_| std::sync::atomic::AtomicBool::new(false))
                                        .collect()
                                } else {
                                    Vec::new()
                                };
                                seg_entries.par_iter().zip(offsets.par_iter()).for_each(
                                    |((slen, _, crows_vec), &off)| {
                                        let crows = &crows_vec[chi];
                                        for r in 0..*slen {
                                            let cr = crows[r] as usize;
                                            atomic_vals[off + r].store(
                                                c_ints.at(cr),
                                                std::sync::atomic::Ordering::Relaxed,
                                            );
                                            if has_nl && c_nls[cr] {
                                                atomic_nulls[off + r].store(
                                                    true,
                                                    std::sync::atomic::Ordering::Relaxed,
                                                );
                                            }
                                        }
                                    },
                                );
                                let vals: Vec<i64> = atomic_vals
                                    .into_iter()
                                    .map(std::sync::atomic::AtomicI64::into_inner)
                                    .collect();
                                let nulls: Vec<bool> = atomic_nulls
                                    .into_iter()
                                    .map(std::sync::atomic::AtomicBool::into_inner)
                                    .collect();
                                Col::Int(Ints::I64(vals), nulls)
                            }
                            Col::Float(c_fvals, c_nls) => {
                                let has_nl = !c_nls.is_empty();
                                let atomic_bits: Vec<std::sync::atomic::AtomicU64> = (0
                                    ..total_rows)
                                    .into_par_iter()
                                    .map(|_| std::sync::atomic::AtomicU64::new(0))
                                    .collect();
                                let atomic_nulls: Vec<std::sync::atomic::AtomicBool> = if has_nl {
                                    (0..total_rows)
                                        .into_par_iter()
                                        .map(|_| std::sync::atomic::AtomicBool::new(false))
                                        .collect()
                                } else {
                                    Vec::new()
                                };
                                seg_entries.par_iter().zip(offsets.par_iter()).for_each(
                                    |((slen, _, crows_vec), &off)| {
                                        let crows = &crows_vec[chi];
                                        for r in 0..*slen {
                                            let cr = crows[r] as usize;
                                            atomic_bits[off + r].store(
                                                c_fvals[cr].to_bits(),
                                                std::sync::atomic::Ordering::Relaxed,
                                            );
                                            if has_nl && c_nls[cr] {
                                                atomic_nulls[off + r].store(
                                                    true,
                                                    std::sync::atomic::Ordering::Relaxed,
                                                );
                                            }
                                        }
                                    },
                                );
                                let vals: Vec<f64> = atomic_bits
                                    .into_iter()
                                    .map(|a| f64::from_bits(a.into_inner()))
                                    .collect();
                                let nulls: Vec<bool> = atomic_nulls
                                    .into_iter()
                                    .map(std::sync::atomic::AtomicBool::into_inner)
                                    .collect();
                                Col::Float(vals, nulls)
                            }
                            Col::Text(c_codes, c_dict) => {
                                let atomic_codes: Vec<std::sync::atomic::AtomicU32> = (0
                                    ..total_rows)
                                    .into_par_iter()
                                    .map(|_| std::sync::atomic::AtomicU32::new(NULL_TEXT_CODE))
                                    .collect();
                                seg_entries.par_iter().zip(offsets.par_iter()).for_each(
                                    |((slen, _, crows_vec), &off)| {
                                        let crows = &crows_vec[chi];
                                        for r in 0..*slen {
                                            atomic_codes[off + r].store(
                                                c_codes[crows[r] as usize],
                                                std::sync::atomic::Ordering::Relaxed,
                                            );
                                        }
                                    },
                                );
                                let codes: Vec<u32> = atomic_codes
                                    .into_iter()
                                    .map(std::sync::atomic::AtomicU32::into_inner)
                                    .collect();
                                Col::Text(codes, c_dict.clone())
                            }
                            Col::Other => return None,
                        };
                        final_cols.push(CompactCol {
                            id: cc.id.clone(),
                            data: merged_child,
                        });
                    }
                }
                return Some(final_cols);
            } else if n_segs > 0 {
                // Zero surviving rows across all segments: return empty typed columns without re-scanning!
                let seg0 = rels[node].rel.load_segment(0, &keep_refs)?;
                let tc0 = seg0.tc();
                let mut empty_cols = Vec::new();
                for kc in &keep_node_cols {
                    let c = tc0.cols.get(kc)?;
                    empty_cols.push(CompactCol {
                        id: (node, kc.clone()),
                        data: ColBuilder::new_for_sample(c)?.finish(),
                    });
                }
                for (_, cb) in &built_children {
                    for cc in &cb.cols {
                        empty_cols.push(CompactCol {
                            id: cc.id.clone(),
                            data: ColBuilder::new_for_sample(&cc.data)?.finish(),
                        });
                    }
                }
                return Some(empty_cols);
            }
        }

        const PAR_BATCH_SEGS: usize = 32;
        for seg_base in (0..n_segs).step_by(PAR_BATCH_SEGS) {
            let seg_end = (seg_base + PAR_BATCH_SEGS).min(n_segs);
            let loaded_batch: Vec<Option<(SegData<'_>, Vec<u32>)>> = (seg_base..seg_end)
                .into_par_iter()
                .map(|si| {
                    rels[node]
                        .rel
                        .load_filtered_segment(si, &keep_refs, &local_filters[node])
                })
                .collect::<Option<Vec<_>>>()?;

            for entry in loaded_batch {
                let Some((seg, sel)) = entry else {
                    continue;
                };
                let tc = seg.tc();
                if out_builders.is_none() {
                    let mut ids = Vec::new();
                    let mut blds = Vec::new();
                    for kc in &keep_node_cols {
                        let c = tc.cols.get(kc)?;
                        ids.push((node, kc.clone()));
                        blds.push(ColBuilder::new_for_sample(c)?);
                    }
                    for (_, cb) in &built_children {
                        for cc in &cb.cols {
                            ids.push(cc.id.clone());
                            blds.push(ColBuilder::new_for_sample(&cc.data)?);
                        }
                    }
                    out_builders = Some((ids, blds));
                }
                if sel.is_empty() {
                    continue;
                }
                let (_, blds) = out_builders.as_mut()?;

                let node_col_refs: Vec<&Col> = keep_node_cols
                    .iter()
                    .filter_map(|kc| tc.cols.get(kc))
                    .collect();
                if node_col_refs.len() != keep_node_cols.len() {
                    return None;
                }
                let child_fk_cols: Vec<&Col> = resolved_child_fks
                    .iter()
                    .filter_map(|fk| tc.cols.get(fk))
                    .collect();
                if child_fk_cols.len() != built_children.len() {
                    return None;
                }

                // Recursive emission across `built_children` (handles both 1:1 and 1:N child matches)
                fn emit_with_children(
                    ci_idx: usize,
                    node_row: usize,
                    node_col_refs: &[&Col],
                    child_fk_cols: &[&Col],
                    built_children: &[(String, BuiltBranch)],
                    chosen_child_rows: &mut Vec<usize>,
                    blds: &mut [ColBuilder],
                ) {
                    if ci_idx == built_children.len() {
                        let mut bi = 0usize;
                        for &nc in node_col_refs {
                            blds[bi].push_from_col(nc, node_row);
                            bi += 1;
                        }
                        for (chi, (_, cb)) in built_children.iter().enumerate() {
                            let crow = chosen_child_rows[chi];
                            for cc in &cb.cols {
                                blds[bi].push_from_col(&cc.data, crow);
                                bi += 1;
                            }
                        }
                        return;
                    }
                    let BVal::Int(fk) = read_col_bval(child_fk_cols[ci_idx], node_row) else {
                        return;
                    };
                    let cb = &built_children[ci_idx].1;
                    if let Some(r_idx) = cb.probe_single_1(fk) {
                        chosen_child_rows.push(r_idx as usize);
                        emit_with_children(
                            ci_idx + 1,
                            node_row,
                            node_col_refs,
                            child_fk_cols,
                            built_children,
                            chosen_child_rows,
                            blds,
                        );
                        chosen_child_rows.pop();
                    } else if let BranchLookup::HashMulti1 { map, row_ids } = &cb.lookup
                        && let Some(&(st, ln)) = map.get(&fk)
                    {
                        for &ri_u32 in &row_ids[st as usize..(st + ln) as usize] {
                            chosen_child_rows.push(ri_u32 as usize);
                            emit_with_children(
                                ci_idx + 1,
                                node_row,
                                node_col_refs,
                                child_fk_cols,
                                built_children,
                                chosen_child_rows,
                                blds,
                            );
                            chosen_child_rows.pop();
                        }
                    }
                }

                if built_children.is_empty() {
                    for (bi, &nc) in node_col_refs.iter().enumerate() {
                        blds[bi].append_selected_from_col(nc, &sel);
                    }
                } else {
                    let mut chosen = Vec::with_capacity(built_children.len());
                    for &r_u32 in &sel {
                        emit_with_children(
                            0,
                            r_u32 as usize,
                            &node_col_refs,
                            &child_fk_cols,
                            &built_children,
                            &mut chosen,
                            blds,
                        );
                    }
                }
            }
        }

        if out_builders.is_none() && n_segs > 0 {
            // Zero surviving rows across all segments: initialize empty typed columns from segment 0
            let seg0 = rels[node].rel.load_segment(0, &keep_refs)?;
            let tc0 = seg0.tc();
            let mut ids = Vec::new();
            let mut blds = Vec::new();
            for kc in &keep_node_cols {
                let c = tc0.cols.get(kc)?;
                ids.push((node, kc.clone()));
                blds.push(ColBuilder::new_for_sample(c)?);
            }
            for (_, cb) in &built_children {
                for cc in &cb.cols {
                    ids.push(cc.id.clone());
                    blds.push(ColBuilder::new_for_sample(&cc.data)?);
                }
            }
            out_builders = Some((ids, blds));
        }

        let (ids, blds) = match out_builders {
            Some(pair) => pair,
            None => {
                // Empty 0-segment relation
                return Some(Vec::new());
            }
        };
        Some(
            ids.into_iter()
                .zip(blds)
                .map(|(id, b)| CompactCol {
                    id,
                    data: b.finish(),
                })
                .collect(),
        )
    }

    let _ = branch_nodes;
    let root_join_cols: Vec<String> = probe_attach.iter().map(|(_, rc)| rc.clone()).collect();
    let cols = materialize_node(
        root_ri,
        &root_join_cols,
        tree_children,
        rels,
        local_filters,
        needed_cols_by_rel,
    )?;

    if probe_attach.len() == 1 {
        let (ref pcol, ref rcol) = probe_attach[0];
        if cols.is_empty() {
            return Some(BuiltBranch::from_rows_1key(pcol.clone(), &[], Vec::new()));
        }
        let kpos = cols
            .iter()
            .position(|c| c.id.0 == root_ri && c.id.1.eq_ignore_ascii_case(rcol))?;
        let Col::Int(ref ints, ref nulls) = cols[kpos].data else {
            return None;
        };
        let has_any_null = !nulls.is_empty() && nulls.iter().any(|&b| b);
        if !has_any_null {
            if let Ints::I64(ref slice) = *ints {
                let keys_copy: Vec<i64> = slice.clone();
                return Some(BuiltBranch::from_rows_1key(pcol.clone(), &keys_copy, cols));
            }
            let mut keys = Vec::with_capacity(ints.len());
            for i in 0..ints.len() {
                keys.push(ints.at(i));
            }
            Some(BuiltBranch::from_rows_1key(pcol.clone(), &keys, cols))
        } else {
            let mut keys = Vec::with_capacity(ints.len());
            let mut non_null_rows = Vec::new();
            for i in 0..ints.len() {
                if !nl(nulls, i) {
                    keys.push(ints.at(i));
                    non_null_rows.push(i);
                }
            }
            let filtered_cols = filter_compact_cols(cols, &non_null_rows)?;
            Some(BuiltBranch::from_rows_1key(
                pcol.clone(),
                &keys,
                filtered_cols,
            ))
        }
    } else if probe_attach.len() == 2 {
        let (ref pk1, ref rk1) = probe_attach[0];
        let (ref pk2, ref rk2) = probe_attach[1];
        if cols.is_empty() {
            return Some(BuiltBranch::from_rows_2key(
                pk1.clone(),
                pk2.clone(),
                &[],
                Vec::new(),
            ));
        }
        let kp1 = cols
            .iter()
            .position(|c| c.id.0 == root_ri && c.id.1.eq_ignore_ascii_case(rk1))?;
        let kp2 = cols
            .iter()
            .position(|c| c.id.0 == root_ri && c.id.1.eq_ignore_ascii_case(rk2))?;
        let (Col::Int(i1, n1), Col::Int(i2, n2)) = (&cols[kp1].data, &cols[kp2].data) else {
            return None;
        };
        let mut keys = Vec::with_capacity(i1.len());
        for i in 0..i1.len() {
            if nl(n1, i) || nl(n2, i) {
                return None;
            }
            keys.push((i1.at(i), i2.at(i)));
        }
        Some(BuiltBranch::from_rows_2key(
            pk1.clone(),
            pk2.clone(),
            &keys,
            cols,
        ))
    } else {
        None
    }
}

fn filter_compact_cols(cols: Vec<CompactCol>, rows: &[usize]) -> Option<Vec<CompactCol>> {
    let mut out = Vec::with_capacity(cols.len());
    for cc in cols {
        let mut b = ColBuilder::new_for_sample(&cc.data)?;
        for &r in rows {
            b.push_from_col(&cc.data, r);
        }
        out.push(CompactCol {
            id: cc.id,
            data: b.finish(),
        });
    }
    Some(out)
}

/// Extract an `IntKeySet` from already-compacted RAM `segs` (`Step 5b` & `Step 6b`), using 24-core
/// lock-free `AtomicU64` bitset scatter when `surviving_rows >= 32_768` and key bounds fit in `<= 8 MB`.
fn extract_fk_int_key_set_from_segs(
    segs: &[TableColumns],
    resolved_pk: &str,
    surviving_rows: usize,
    target_bounds: Option<(i64, i64)>,
) -> IntKeySet {
    if surviving_rows >= 32_768
        && let Some((lo, hi)) = target_bounds
        && lo <= hi
    {
        let span = (hi as i128) - (lo as i128);
        if (0..=64_000_000).contains(&span) {
            let nwords = ((span as usize) + 64) / 64;
            let atomic_words: Vec<std::sync::atomic::AtomicU64> = (0..nwords)
                .into_par_iter()
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect();
            let out_of_range = std::sync::atomic::AtomicBool::new(false);
            segs.par_iter().for_each(|tc| {
                if out_of_range.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                let Some(kc) = tc.cols.get(resolved_pk) else {
                    return;
                };
                if let Col::Int(ints, nulls) = kc {
                    if nulls.is_empty() {
                        for r in 0..tc.len {
                            let k = ints.at(r);
                            if k < lo || k > hi {
                                out_of_range.store(true, std::sync::atomic::Ordering::Relaxed);
                                return;
                            }
                            set_atomic_bit_ttas(&atomic_words, lo, k);
                        }
                    } else {
                        for r in 0..tc.len {
                            if !nl(nulls, r) {
                                let k = ints.at(r);
                                if k < lo || k > hi {
                                    out_of_range.store(true, std::sync::atomic::Ordering::Relaxed);
                                    return;
                                }
                                set_atomic_bit_ttas(&atomic_words, lo, k);
                            }
                        }
                    }
                }
            });
            if !out_of_range.load(std::sync::atomic::Ordering::Relaxed) {
                return IntKeySet::Dense(Arc::new(DenseKeyBits::from_atomic_words(
                    lo,
                    atomic_words,
                )));
            }
        }
    }
    let mut fk_vals = Vec::with_capacity(surviving_rows);
    for tc in segs {
        if let Some(kc) = tc.cols.get(resolved_pk) {
            for r in 0..tc.len {
                if let BVal::Int(k) = read_col_bval(kc, r) {
                    fk_vals.push(k);
                }
            }
        }
    }
    IntKeySet::from_vec(fk_vals)
}

#[allow(clippy::too_many_arguments)]
fn exec_bushy_plan(
    query: &SqlQuery,
    having_opt: Option<&Expression>,
    self_sum_having: Option<&(Expression, Operator, f64)>,
    rels: &mut [RelEntry],
    equi_edges: &[((usize, String), (usize, String))],
    local_filters: &mut [Vec<LocalFilter>],
    residual_conjs: &[Expression],
) -> Option<(Vec<String>, Vec<Vec<serde_json::Value>>)> {
    let k = rels.len();

    // 1. Resolve `GROUP BY` expressions (ordinals `1..N` and `SELECT` aliases)
    let mut group_raw: Vec<Expression> = Vec::with_capacity(query.group_by.len());
    for ge in &query.group_by {
        let resolved = match ge {
            Expression::Literal(AstValue::Int(n))
                if *n >= 1 && (*n as usize) <= query.columns.len() =>
            {
                query.columns[*n as usize - 1].expr.clone()
            }
            Expression::Column(alias_c) if resolve_rel_col(rels, ge).is_none() => query
                .columns
                .iter()
                .find(|sc| {
                    sc.alias
                        .as_ref()
                        .is_some_and(|a| a.eq_ignore_ascii_case(alias_c))
                })
                .map(|sc| sc.expr.clone())?,
            other => other.clone(),
        };
        group_raw.push(resolved);
    }

    let is_agg_query = !group_raw.is_empty()
        || having_opt.is_some()
        || self_sum_having.is_some()
        || query.columns.iter().any(|c| expr_has_any_agg(&c.expr));

    // 2. Choose `probe_ri`: the largest effective relation (capping unique-PK `KeyIn` relations by `set.estimated_len()`)!
    let probe_ri = (0..k).max_by_key(|&ri| {
        let base = rels[ri].rel.total_rows();
        let eff = local_filters[ri]
            .iter()
            .filter_map(|f| match f {
                LocalFilter::KeyIn {
                    col,
                    set,
                    negated: false,
                } if rels[ri].rel.col_is_unique_nonnull_int(col) => Some(set.estimated_len()),
                _ => None,
            })
            .min()
            .map_or(base, |cap| base.min(cap));
        if local_filters[ri].is_empty() {
            eff.saturating_mul(2)
        } else {
            eff
        }
    })?;

    // 3. Build spanning Snowflake forest over `{0..k} \ {probe_ri}`!
    let mut visited = vec![false; k];
    visited[probe_ri] = true;

    // Direct attachments `(root_ri -> Vec<(probe_col, root_col)>)`
    let mut root_attachments: Vec<(usize, Vec<(String, String)>)> = Vec::new();
    let mut used_edge = vec![false; equi_edges.len()];

    for (ei, ((ra, ca), (rb, cb))) in equi_edges.iter().enumerate() {
        if *ra == probe_ri && *rb != probe_ri {
            if let Some((_, list)) = root_attachments.iter_mut().find(|(r, _)| *r == *rb) {
                if list.len() < 2 {
                    list.push((ca.clone(), cb.clone()));
                    used_edge[ei] = true;
                }
            } else {
                visited[*rb] = true;
                root_attachments.push((*rb, vec![(ca.clone(), cb.clone())]));
                used_edge[ei] = true;
            }
        } else if *rb == probe_ri && *ra != probe_ri {
            if let Some((_, list)) = root_attachments.iter_mut().find(|(r, _)| *r == *ra) {
                if list.len() < 2 {
                    list.push((cb.clone(), ca.clone()));
                    used_edge[ei] = true;
                }
            } else {
                visited[*ra] = true;
                root_attachments.push((*ra, vec![(cb.clone(), ca.clone())]));
                used_edge[ei] = true;
            }
        }
    }

    // BFS down from `root_attachments` to attach dimension chains (`orders -> customer -> nation -> region`)
    let mut tree_children: HashMap<usize, Vec<(usize, String, String)>> = HashMap::new();
    let mut branch_owner: Vec<Option<usize>> = vec![None; k];
    let mut bfs_queue: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    for &(r_ri, _) in &root_attachments {
        branch_owner[r_ri] = Some(r_ri);
        bfs_queue.push_back(r_ri);
    }
    while let Some(curr) = bfs_queue.pop_front() {
        for (ei, ((ra, ca), (rb, cb))) in equi_edges.iter().enumerate() {
            if used_edge[ei] {
                continue;
            }
            if *ra == curr && !visited[*rb] {
                visited[*rb] = true;
                used_edge[ei] = true;
                branch_owner[*rb] = branch_owner[curr];
                tree_children
                    .entry(curr)
                    .or_default()
                    .push((*rb, ca.clone(), cb.clone()));
                bfs_queue.push_back(*rb);
            } else if *rb == curr && !visited[*ra] {
                visited[*ra] = true;
                used_edge[ei] = true;
                branch_owner[*ra] = branch_owner[curr];
                tree_children
                    .entry(curr)
                    .or_default()
                    .push((*ra, cb.clone(), ca.clone()));
                bfs_queue.push_back(*ra);
            }
        }
    }

    // Reject disconnected cross joins (every build relation must reach `probe_ri`)
    if visited.iter().any(|&v| !v) {
        return None;
    }

    // Any unused equi_edge (e.g. cycle `c_nationkey = s_nationkey` in `Q05` or `p_partkey = ps_partkey` in `Q02/Q09`)
    // becomes an exact residual equality predicate so zero semantics are ever lost!
    let mut all_residuals: Vec<Expression> = residual_conjs.to_vec();
    for (ei, ((ra, ca), (rb, cb))) in equi_edges.iter().enumerate() {
        if !used_edge[ei] {
            all_residuals.push(Expression::Binary {
                left: Box::new(Expression::QualifiedColumn {
                    table: rels[*ra].alias.clone(),
                    column: ca.clone(),
                }),
                op: Operator::Eq,
                right: Box::new(Expression::QualifiedColumn {
                    table: rels[*rb].alias.clone(),
                    column: cb.clone(),
                }),
            });
        }
    }

    // 4. Compile `SELECT`, `GROUP BY`, `HAVING`, `ORDER BY`, and `all_residuals` into `slot_map`!
    let mut slot_map: Vec<(usize, String)> = Vec::new();
    let mut compiled_residuals: Vec<JoinExpr> = Vec::with_capacity(all_residuals.len());
    for rc in &all_residuals {
        compiled_residuals.push(compile_join_expr(rc, rels, &mut slot_map)?);
    }

    let mut out_names: Vec<String> = Vec::with_capacity(query.columns.len());
    for sc in &query.columns {
        let default_n = match &sc.expr {
            Expression::Column(c) => c.clone(),
            Expression::QualifiedColumn { column, .. } => column.clone(),
            Expression::Function { name, .. } => name.clone(),
            _ => "expr".to_string(),
        };
        out_names.push(sc.alias.clone().unwrap_or(default_n));
    }
    let visible_cols = out_names.len();

    let mut compiled_groups: Vec<JoinExpr> = Vec::with_capacity(group_raw.len());
    for ge in &group_raw {
        compiled_groups.push(compile_join_expr(ge, rels, &mut slot_map)?);
    }

    let mut agg_specs: Vec<AggSpec> = Vec::new();
    let mut post_selects: Vec<PostAggExpr> = Vec::new();
    let mut proj_selects: Vec<JoinExpr> = Vec::new();
    let mut having_compiled: Option<PostAggExpr> = None;
    let mut self_sum_threshold: Option<(usize, Operator, f64)> = None;

    if is_agg_query {
        for sc in &query.columns {
            post_selects.push(compile_post_agg(
                &sc.expr,
                &group_raw,
                rels,
                &mut slot_map,
                &mut agg_specs,
            )?);
        }
        if let Some(h) = having_opt {
            having_compiled = Some(compile_post_agg(
                h,
                &group_raw,
                rels,
                &mut slot_map,
                &mut agg_specs,
            )?);
        }
        if let Some((sum_expr, cmp_op, scale_f)) = self_sum_having {
            let PostAggExpr::Agg(sum_ai) = compile_post_agg(
                sum_expr,
                &group_raw,
                rels,
                &mut slot_map,
                &mut agg_specs,
            )?
            else {
                return None;
            };
            if agg_specs.get(sum_ai).map(|s| s.op) != Some(AggOp::Sum) {
                return None;
            }
            self_sum_threshold = Some((sum_ai, *cmp_op, *scale_f));
        }
    } else {
        for sc in &query.columns {
            if matches!(
                sc.expr,
                Expression::Wildcard | Expression::QualifiedWildcard(_)
            ) {
                return None;
            }
            proj_selects.push(compile_join_expr(&sc.expr, rels, &mut slot_map)?);
        }
    }

    // Compile `ORDER BY` (resolving ordinals, SELECT aliases, or extra hidden columns)
    let mut order_specs: Vec<(usize, bool, Option<bool>)> =
        Vec::with_capacity(query.order_by.len());
    for ob in &query.order_by {
        let idx = match &ob.expr {
            Expression::Literal(AstValue::Int(i)) if *i >= 1 && (*i as usize) <= visible_cols => {
                *i as usize - 1
            }
            Expression::Column(c) if out_names.iter().any(|n| n.eq_ignore_ascii_case(c)) => {
                out_names.iter().position(|n| n.eq_ignore_ascii_case(c))?
            }
            e => {
                if let Some(pos) = query.columns.iter().position(|sc| &sc.expr == e) {
                    pos
                } else if is_agg_query {
                    let hidden_idx = post_selects.len();
                    post_selects.push(compile_post_agg(
                        e,
                        &group_raw,
                        rels,
                        &mut slot_map,
                        &mut agg_specs,
                    )?);
                    hidden_idx
                } else {
                    let hidden_idx = proj_selects.len();
                    proj_selects.push(compile_join_expr(e, rels, &mut slot_map)?);
                    hidden_idx
                }
            }
        };
        order_specs.push((idx, ob.descending, ob.nulls_first));
    }

    // 4b. Detect Primary-Key Functional-Dependency (`PK-FD`) Group-By Key Compression + Top-K Late Materialization (`Q03` & `Q10`!):
    // When `GROUP BY` includes a unique non-null integer key `(det_ri, det_col)` (`customer.c_custkey` in `Q10`,
    // OR `l_orderkey = o_orderkey` resolved to `orders.o_orderkey` in `Q03`), every other `GROUP BY` expression
    // comes solely from `det_ri`'s functionally-dependent 1:1 subtree, `HAVING` is absent, and `ORDER BY ... LIMIT k`
    // (`k <= 4096`) sorts primarily (`order_specs[0]`) on aggregates and/or `pk_gi`, strip all dependent payload
    // columns during the join + aggregation scan and late-materialize them ONLY for the winning `<= k` rows!
    let pk_fd_plan: Option<(usize, usize, String, usize, bool)> = if is_agg_query
        && having_compiled.is_none()
        && self_sum_threshold.is_none()
        && compiled_groups.len() >= 2
        && !order_specs.is_empty()
        && let Some(keep_k) = query
            .limit
            .map(|lim| query.offset.unwrap_or(0).saturating_add(lim))
            .filter(|&k_lim| k_lim > 0 && k_lim <= 4096)
    {
        (0..group_raw.len()).find_map(|cand_gi| {
            let JoinExpr::Slot(_) = compiled_groups[cand_gi] else {
                return None;
            };
            let (raw_ri, raw_col) = resolve_rel_col(rels, &group_raw[cand_gi])?;
            let (det_ri, det_col) =
                if raw_ri != probe_ri && rels[raw_ri].rel.col_is_unique_nonnull_int(&raw_col) {
                    (raw_ri, raw_col)
                } else if raw_ri == probe_ri {
                    root_attachments.iter().find_map(|(r_ri, att)| {
                        if att.len() == 1
                            && att[0].0.eq_ignore_ascii_case(&raw_col)
                            && rels[*r_ri].rel.col_is_unique_nonnull_int(&att[0].1)
                        {
                            Some((*r_ri, att[0].1.clone()))
                        } else {
                            None
                        }
                    })?
                } else {
                    return None;
                };
            // Primary sort key (`order_specs[0]`) MUST depend only on aggregates and/or `cand_gi`!
            if post_agg_uses_other_group(&post_selects[order_specs[0].0], cand_gi) {
                return None;
            }
            let has_deferred_tiebreaker = order_specs[1..]
                .iter()
                .any(|&(ci, _, _)| post_agg_uses_other_group(&post_selects[ci], cand_gi));
            // Collect 1:1 functionally-dependent subtree rooted at `det_ri`
            let mut fd_subtree: HashSet<usize> = HashSet::new();
            let mut dq = std::collections::VecDeque::new();
            fd_subtree.insert(det_ri);
            dq.push_back(det_ri);
            while let Some(u) = dq.pop_front() {
                if let Some(ch_list) = tree_children.get(&u) {
                    for (v, _pcol, ccol) in ch_list {
                        if rels[*v].rel.col_is_unique_nonnull_int(ccol) && fd_subtree.insert(*v) {
                            dq.push_back(*v);
                        }
                    }
                }
            }
            for (gi, ge) in group_raw.iter().enumerate() {
                if gi == cand_gi {
                    continue;
                }
                let mut touched = HashSet::new();
                if !expr_referenced_rels(ge, rels, &mut touched)
                    || touched.is_empty()
                    || !touched.is_subset(&fd_subtree)
                {
                    return None;
                }
            }
            Some((cand_gi, det_ri, det_col, keep_k, has_deferred_tiebreaker))
        })
    } else {
        None
    };

    // 5. Collect needed columns per relation from active slots (excluding deferred `PK-FD` columns!)
    let mut active_slots: HashSet<usize> = HashSet::new();
    if let Some((pk_gi, _, _, _, _)) = &pk_fd_plan {
        for rj in &compiled_residuals {
            rj.collect_slots(&mut active_slots);
        }
        compiled_groups[*pk_gi].collect_slots(&mut active_slots);
        for sp in &agg_specs {
            if let Some(ref je) = sp.arg {
                je.collect_slots(&mut active_slots);
            }
        }
    } else {
        for si in 0..slot_map.len() {
            active_slots.insert(si);
        }
    }
    let mut needed_cols_by_rel: Vec<HashSet<String>> = vec![HashSet::new(); k];
    for (si, (ri, cn)) in slot_map.iter().enumerate() {
        if active_slots.contains(&si) {
            needed_cols_by_rel[*ri].insert(cn.clone());
        }
    }

    // 6. Build all Snowflake branches (`root_attachments`) — build selective branches (1-key AND
    // filtered 2-key subtrees like `part ⋈ partsupp` in `Q09`) BEFORE large unfiltered branches
    // (`15M`-row `orders`) so selective `KeyIn` bitsets push into `probe_ri` and sibling branches!
    root_attachments.sort_by_key(|(r_ri, attach)| {
        let subtree_filtered =
            (0..k).any(|ri| branch_owner[ri] == Some(*r_ri) && !local_filters[ri].is_empty());
        let priority = if subtree_filtered && attach.len() == 1 {
            0usize
        } else if subtree_filtered {
            1usize
        } else if attach.len() == 1 && rels[*r_ri].rel.total_rows() < 5_000_000 {
            2usize
        } else {
            3usize
        };
        (priority, rels[*r_ri].rel.total_rows())
    });

    let probe_total = rels[probe_ri].rel.total_rows();
    let any_branch_filtered = (0..k).any(|ri| ri != probe_ri && !local_filters[ri].is_empty());

    // 5b. Zero-Rescan Selective Probe Materialization (`Q12` & `Q14` on BOTH `SF=1.0` and `SF=10.0`!):
    // When `probe_ri` (`lineitem`) is a `.jcol` Disk table with selective local filters (`<= 3.5%`
    // surviving rows sampled on segment 0 in `< 0.2 ms`) and NO branch carries filters yet,
    // scan `probe_ri` ONCE into `ColRel::PreFilteredSegs`, extract surviving FK sets in RAM (`0` I/O!)
    // to prune large (`>= 100K`-row) branches (`orders` `15M -> 305K` in `Q12`, `part` `2M -> 520K` in `Q14`),
    // and let Stage 2 probe directly from RAM without ever re-scanning `60M` disk rows!
    if k >= 2
        && !any_branch_filtered
        && !local_filters[probe_ri].is_empty()
        && matches!(rels[probe_ri].rel, ColRel::Disk(_))
        && rels[probe_ri].rel.num_segments() > 0
    {
        let probe_very_selective =
            match rels[probe_ri]
                .rel
                .load_filtered_segment(0, &[], &local_filters[probe_ri])
            {
                Some(Some((seg0, sel0))) => {
                    let s0_rows = seg0.tc().len.max(1);
                    sel0.len().saturating_mul(28) <= s0_rows
                }
                Some(None) => true,
                None => false,
            };
        if probe_very_selective {
            let mut pre_cols_set = needed_cols_by_rel[probe_ri].clone();
            for (_, attach) in &root_attachments {
                for (pcol, _) in attach {
                    if let Some(rc) = rels[probe_ri].rel.resolve_col_name(pcol) {
                        pre_cols_set.insert(rc);
                    }
                }
            }
            if pre_cols_set.is_empty()
                && let Some(first_c) = rels[probe_ri].rel.col_order().first()
            {
                pre_cols_set.insert(first_c.clone());
            }
            let pre_col_vec: Vec<String> = pre_cols_set.into_iter().collect();
            let pre_col_refs: Vec<&str> = pre_col_vec.iter().map(String::as_str).collect();
            let n_segs = rels[probe_ri].rel.num_segments();
            // Compact each segment's surviving `sel` rows (`~338` rows out of `65,536` in `Q12`)
            // immediately inside the worker thread so `916` full `65,536`-row buffers (`1.16 GB`!)
            // NEVER accumulate in RAM — cutting `PreFilteredRel` RAM `~200x` (`1.16 GB -> ~5 MB`)!
            let loaded_opt: Option<Vec<Option<TableColumns>>> = (0..n_segs)
                .into_par_iter()
                .map(|si| {
                    let Some((seg, sel)) = rels[probe_ri].rel.load_filtered_segment(
                        si,
                        &pre_col_refs,
                        &local_filters[probe_ri],
                    )?
                    else {
                        return Some(None);
                    };
                    if sel.is_empty() {
                        return Some(None);
                    }
                    compact_table_columns_selected(seg.tc(), &sel, &pre_col_vec).map(Some)
                })
                .collect();
            if let Some(loaded_segs) = loaded_opt {
                let segs: Vec<TableColumns> = loaded_segs.into_iter().flatten().collect();
                let surviving_rows: usize = segs.iter().map(|tc| tc.len).sum();
                if surviving_rows == 0 {
                    if is_agg_query && group_raw.is_empty() && having_compiled.is_none() {
                        let gvals: Vec<OwnedVal> = Vec::new();
                        let avals: Vec<OwnedVal> = agg_specs
                            .iter()
                            .map(|s| AggState::new(s.op).finalize(s.op))
                            .collect();
                        let row: Vec<serde_json::Value> = post_selects[..visible_cols]
                            .iter()
                            .map(|pe| pe.eval(&gvals, &avals).to_json())
                            .collect();
                        return Some((out_names, vec![row]));
                    }
                    return Some((out_names, Vec::new()));
                }
                // Extract surviving 1-key FK sets directly from dense RAM `segs` (`0` extra disk I/O!)
                for &(root_ri, ref attach) in &root_attachments {
                    let r_tot = rels[root_ri].rel.total_rows();
                    if attach.len() == 1
                        && r_tot >= 100_000
                        && local_filters[root_ri].is_empty()
                        && let Some(resolved_pk) = rels[probe_ri].rel.resolve_col_name(&attach[0].0)
                    {
                        let target_bounds = rels[root_ri].rel.col_int_bounds_any(&attach[0].1);
                        let fk_set = extract_fk_int_key_set_from_segs(
                            &segs,
                            &resolved_pk,
                            surviving_rows,
                            target_bounds,
                        );
                        if fk_set.estimated_len().saturating_mul(2) <= r_tot {
                            push_intersect_key_in(
                                &mut local_filters[root_ri],
                                attach[0].1.clone(),
                                fk_set,
                            );
                        }
                    }
                }
                let col_order = pre_col_vec;
                let mut int_cols = HashSet::new();
                for c in &col_order {
                    if rels[probe_ri].rel.col_is_int(c) {
                        int_cols.insert(c.clone());
                    }
                }
                rels[probe_ri].rel = ColRel::PreFilteredSegs(Arc::new(PreFilteredRel {
                    total_rows: surviving_rows,
                    col_order,
                    int_cols,
                    segs,
                }));
                local_filters[probe_ri].clear();
            }
        }
    }

    let mut branches_tagged: Vec<(bool, BuiltBranch)> = Vec::with_capacity(root_attachments.len());
    for idx_ra in 0..root_attachments.len() {
        let (root_ri, ref attach) = root_attachments[idx_ra];
        let b_nodes: Vec<usize> = (0..k)
            .filter(|&ri| branch_owner[ri] == Some(root_ri))
            .collect();
        let subtree_filtered = b_nodes.iter().any(|&ri| !local_filters[ri].is_empty());
        // Before materializing a large (`>= 400K` row) 1-key branch (`orders` in `Q09` / `Q21` / `SF=1`):
        // (a) Forward any existing positive `KeyIn` on `probe_ri.(attach[0].0)` in `O(1)` (`0` I/O!)
        //     even when `local_filters[root_ri]` is non-empty (`o_orderstatus = 'F'` in `Q21`!),
        // (b) Otherwise, if `local_filters[root_ri]` is empty and `probe_ri` carries a selective
        //     `KeyIn` on another column (`KeyIn(l_partkey)` in `Q09`), extract surviving FK keys!
        let root_total = rels[root_ri].rel.total_rows();
        if attach.len() == 1 && root_total >= 400_000 {
            let mut forwarded_same_col = false;
            let mut forward_sets: Vec<IntKeySet> = Vec::new();
            for lf in &local_filters[probe_ri] {
                if let LocalFilter::KeyIn {
                    col,
                    set,
                    negated: false,
                } = lf
                    && col.eq_ignore_ascii_case(&attach[0].0)
                    && set.estimated_len().saturating_mul(2) <= root_total
                {
                    forward_sets.push(set.clone());
                }
            }
            for fset in forward_sets {
                forwarded_same_col = true;
                push_intersect_key_in(&mut local_filters[root_ri], attach[0].1.clone(), fset);
            }
            if !forwarded_same_col
                && local_filters[root_ri].is_empty()
                && !local_filters[probe_ri].is_empty()
                && rels[probe_ri].rel.num_segments() > 0
            {
                // Sample segment `0` (`< 0.4 ms`) to measure actual row selectivity on `probe_ri`!
                // Pushing distinct FK keys from a `60M`-row probe table into a `15M`-row `orders`
                // branch is a massive win when `probe_ri` selectivity is `<= 2.5%` (`Q12`: `0.5%` ->
                // `15M -> 305k` `orders` rows!), while avoiding a wasted `60M`-row pre-scan when
                // selectivity is `>= 5%` (`Q09`: `5.4%` hits `100%` of `orders` segments anyway).
                let probe_is_highly_selective =
                    match rels[probe_ri]
                        .rel
                        .load_filtered_segment(0, &[], &local_filters[probe_ri])
                    {
                        Some(Some((seg0, sel0))) => {
                            let s0_rows = seg0.tc().len.max(1);
                            sel0.len().saturating_mul(40) <= s0_rows
                        }
                        Some(None) => true,
                        None => false,
                    };
                if probe_is_highly_selective
                    && let Some(fk_set) = scan_distinct_int_keys(
                        &rels[probe_ri].rel,
                        &attach[0].0,
                        &local_filters[probe_ri],
                    )
                    && fk_set.estimated_len().saturating_mul(6) <= root_total
                {
                    push_intersect_key_in(
                        &mut local_filters[root_ri],
                        attach[0].1.clone(),
                        fk_set,
                    );
                }
            }
        }
        let built = build_snowflake_branch(
            root_ri,
            attach,
            &b_nodes,
            &tree_children,
            rels,
            local_filters,
            &needed_cols_by_rel,
        )?;
        // Short-circuit if any inner-joined branch has 0 rows!
        if built.num_rows == 0 {
            if is_agg_query && group_raw.is_empty() && having_compiled.is_none() {
                let gvals: Vec<OwnedVal> = Vec::new();
                let avals: Vec<OwnedVal> = agg_specs
                    .iter()
                    .map(|s| AggState::new(s.op).finalize(s.op))
                    .collect();
                let row: Vec<serde_json::Value> = post_selects[..visible_cols]
                    .iter()
                    .map(|pe| pe.eval(&gvals, &avals).to_json())
                    .collect();
                return Some((out_names, vec![row]));
            }
            return Some((out_names, Vec::new()));
        }
        // Push selective 1-key OR selective 2-key (`part ⋈ partsupp` in `Q09`) branch keysets into `probe_ri` and sibling branches!
        // Also elide pure 1-key `1:1` unique semi-join branches (`supplier ⋈ nation` in `Q11`, `part` in `Q08`)
        // that contribute zero active payload slots once their `KeyIn` bitset is pushed into `local_filters[probe_ri]`!
        let branch_actually_prunes = subtree_filtered || built.num_rows < root_total;
        let branch_is_unique_1 = built.probe_key_cols.len() == 1
            && matches!(
                built.lookup,
                BranchLookup::DenseUnique1 { .. }
                    | BranchLookup::PackedU32Unique1 { .. }
                    | BranchLookup::HashUnique1(_)
            );
        let branch_has_no_active_slots = b_nodes.iter().all(|&ri| needed_cols_by_rel[ri].is_empty());
        let mut elide_pure_semijoin_branch = false;
        if built.probe_key_cols.len() == 1
            && built.num_rows <= 4_000_000
            && let Some(ks) = built.key_set_1()
        {
            let probe_col_domain = rels[probe_ri]
                .rel
                .col_nonnull_int_bounds(&built.probe_key_cols[0])
                .map(|(lo, hi)| (hi as i128 - lo as i128 + 1).max(1) as usize)
                .unwrap_or(probe_total);
            let push_to_probe = (branch_is_unique_1 && branch_has_no_active_slots)
                || (built.num_rows.saturating_mul(3) <= probe_total
                    && (branch_actually_prunes
                        || ks.estimated_len().saturating_mul(3)
                            <= probe_col_domain.saturating_mul(2)));
            if push_to_probe {
                push_intersect_key_in(
                    &mut local_filters[probe_ri],
                    built.probe_key_cols[0].clone(),
                    ks.clone(),
                );
                if branch_is_unique_1 && branch_has_no_active_slots {
                    elide_pure_semijoin_branch = true;
                }
            }
            if built.num_rows <= 2_000_000 && branch_actually_prunes {
                let pcol = &built.probe_key_cols[0];
                for &(other_root, ref other_attach) in &root_attachments[idx_ra + 1..] {
                    if built.num_rows.saturating_mul(3) <= rels[other_root].rel.total_rows() {
                        for (other_pcol, other_rcol) in other_attach {
                            if other_pcol.eq_ignore_ascii_case(pcol) {
                                push_intersect_key_in(
                                    &mut local_filters[other_root],
                                    other_rcol.clone(),
                                    ks.clone(),
                                );
                            }
                        }
                    }
                }
            }
        } else if built.probe_key_cols.len() == 2
            && built.num_rows <= 2_500_000
            && built.num_rows.saturating_mul(3) <= root_total
            && let Some(ks) = built.key_set_first_of_2()
            && ks.estimated_len().saturating_mul(3) <= probe_total
        {
            push_intersect_key_in(
                &mut local_filters[probe_ri],
                built.probe_key_cols[0].clone(),
                ks,
            );
        }
        if !elide_pure_semijoin_branch {
            let branch_selective = subtree_filtered || built.num_rows.saturating_mul(2) < root_total;
            branches_tagged.push((branch_selective, built));
        }

        // 6b. Mid-Plan Selective Probe Materialization + Remaining-Branch FK Pushdown (`Q07` & `Q08`!):
        // After an early selective dimension branch (`part` `0.67%` in `Q08`, `supplier` `8%` + `l_shipdate` `30%`
        // = `2.4%` in `Q07`) pushes its `KeyIn` into `probe_ri` (`lineitem`), if a large (`>= 400K`-row) 1-key
        // branch (`15M`-row `orders`) still remains ahead and segment `0` of `probe_ri` now yields `<= 3.125%`
        // surviving rows, compact `probe_ri` ONCE into `PreFilteredSegs` and push surviving FK `IntKeySet`s into
        // all remaining `>= 100K`-row 1-key branches (even when they already carry date/customer filters)!
        if idx_ra + 1 < root_attachments.len()
            && matches!(rels[probe_ri].rel, ColRel::Disk(_))
            && !local_filters[probe_ri].is_empty()
            && rels[probe_ri].rel.num_segments() > 0
            && root_attachments[idx_ra + 1..]
                .iter()
                .any(|&(r_ri, ref att)| att.len() == 1 && rels[r_ri].rel.total_rows() >= 400_000)
        {
            let mid_probe_selective = match rels[probe_ri].rel.load_filtered_segment(
                0,
                &[],
                &local_filters[probe_ri],
            ) {
                Some(Some((seg0, sel0))) => {
                    let s0_rows = seg0.tc().len.max(1);
                    sel0.len().saturating_mul(32) <= s0_rows
                }
                Some(None) => true,
                None => false,
            };
            if mid_probe_selective {
                let mut pre_cols_set = needed_cols_by_rel[probe_ri].clone();
                for (_, attach_all) in &root_attachments {
                    for (pcol, _) in attach_all {
                        if let Some(rc) = rels[probe_ri].rel.resolve_col_name(pcol) {
                            pre_cols_set.insert(rc);
                        }
                    }
                }
                if pre_cols_set.is_empty()
                    && let Some(first_c) = rels[probe_ri].rel.col_order().first()
                {
                    pre_cols_set.insert(first_c.clone());
                }
                let pre_col_vec: Vec<String> = pre_cols_set.into_iter().collect();
                let pre_col_refs: Vec<&str> = pre_col_vec.iter().map(String::as_str).collect();
                let n_segs = rels[probe_ri].rel.num_segments();
                let loaded_opt: Option<Vec<Option<TableColumns>>> = (0..n_segs)
                    .into_par_iter()
                    .map(|si| {
                        let Some((seg, sel)) = rels[probe_ri].rel.load_filtered_segment(
                            si,
                            &pre_col_refs,
                            &local_filters[probe_ri],
                        )?
                        else {
                            return Some(None);
                        };
                        if sel.is_empty() {
                            return Some(None);
                        }
                        compact_table_columns_selected(seg.tc(), &sel, &pre_col_vec).map(Some)
                    })
                    .collect();
                if let Some(loaded_segs) = loaded_opt {
                    let segs: Vec<TableColumns> = loaded_segs.into_iter().flatten().collect();
                    let surviving_rows: usize = segs.iter().map(|tc| tc.len).sum();
                    if surviving_rows == 0 {
                        if is_agg_query && group_raw.is_empty() && having_compiled.is_none() {
                            let gvals: Vec<OwnedVal> = Vec::new();
                            let avals: Vec<OwnedVal> = agg_specs
                                .iter()
                                .map(|s| AggState::new(s.op).finalize(s.op))
                                .collect();
                            let row: Vec<serde_json::Value> = post_selects[..visible_cols]
                                .iter()
                                .map(|pe| pe.eval(&gvals, &avals).to_json())
                                .collect();
                            return Some((out_names, vec![row]));
                        }
                        return Some((out_names, Vec::new()));
                    }
                    for &(rem_root, ref rem_attach) in &root_attachments[idx_ra + 1..] {
                        let r_tot = rels[rem_root].rel.total_rows();
                        if rem_attach.len() == 1
                            && r_tot >= 100_000
                            && let Some(resolved_pk) =
                                rels[probe_ri].rel.resolve_col_name(&rem_attach[0].0)
                        {
                            let target_bounds = rels[rem_root].rel.col_int_bounds_any(&rem_attach[0].1);
                            let fk_set = extract_fk_int_key_set_from_segs(
                                &segs,
                                &resolved_pk,
                                surviving_rows,
                                target_bounds,
                            );
                            if fk_set.estimated_len().saturating_mul(3) <= r_tot {
                                push_intersect_key_in(
                                    &mut local_filters[rem_root],
                                    rem_attach[0].1.clone(),
                                    fk_set,
                                );
                            }
                        }
                    }
                    let col_order = pre_col_vec;
                    let mut int_cols = HashSet::new();
                    for c in &col_order {
                        if rels[probe_ri].rel.col_is_int(c) {
                            int_cols.insert(c.clone());
                        }
                    }
                    rels[probe_ri].rel = ColRel::PreFilteredSegs(Arc::new(PreFilteredRel {
                        total_rows: surviving_rows,
                        col_order,
                        int_cols,
                        segs,
                    }));
                    local_filters[probe_ri].clear();
                }
            }
        }
    }

    // Probe selective/filtered branches BEFORE unfiltered 100%-match FK lookup dimensions!
    branches_tagged.sort_by_key(|(sel, b)| (!*sel, b.num_rows));
    let branches: Vec<BuiltBranch> = branches_tagged.into_iter().map(|(_, b)| b).collect();

    // 7. Prepare `probe_ri` Stage-2 payload column list & fast slot lookup table!
    // Note: filter-only columns stay in `local_filters[probe_ri]` so `load_filtered_segment`
    // reads them in Stage 1 and never materializes unused payload columns on pruned segments.
    let mut probe_cols_set = needed_cols_by_rel[probe_ri].clone();
    for b in &branches {
        for pk in &b.probe_key_cols {
            if let Some(rc) = rels[probe_ri].rel.resolve_col_name(pk) {
                probe_cols_set.insert(rc);
            }
        }
    }
    if probe_cols_set.is_empty()
        && let Some(first_c) = rels[probe_ri].rel.col_order().first()
    {
        probe_cols_set.insert(first_c.clone());
    }
    let probe_col_vec: Vec<String> = probe_cols_set.into_iter().collect();
    let probe_col_refs: Vec<&str> = probe_col_vec.iter().map(String::as_str).collect();

    // Map each slot in `slot_map` to either `SlotSource::Probe(pci)` or `SlotSource::Branch(bi, ci)`!
    // Slots deferred by `pk_fd_plan` map to a dummy `SlotSource::Probe(0)` since they are never read during Stage 1.
    let mut slot_srcs: Vec<SlotSource> = Vec::with_capacity(slot_map.len());
    for (si, (s_ri, s_col)) in slot_map.iter().enumerate() {
        if !active_slots.contains(&si) {
            slot_srcs.push(SlotSource::Probe(0));
            continue;
        }
        if *s_ri == probe_ri {
            let pci = probe_col_vec
                .iter()
                .position(|c| c.eq_ignore_ascii_case(s_col))?;
            slot_srcs.push(SlotSource::Probe(pci));
        } else {
            let mut found = None;
            for (bi, b) in branches.iter().enumerate() {
                if let Some(ci) = b
                    .cols
                    .iter()
                    .position(|cc| cc.id.0 == *s_ri && cc.id.1.eq_ignore_ascii_case(s_col))
                {
                    found = Some(SlotSource::Branch(bi, ci));
                    break;
                }
            }
            slot_srcs.push(found?);
        }
    }

    // Map each branch's `probe_key_cols` to `probe_col_vec` indices
    let mut branch_probe_key_idxs: Vec<Vec<usize>> = Vec::with_capacity(branches.len());
    for b in &branches {
        let mut idxs = Vec::with_capacity(b.probe_key_cols.len());
        for pk in &b.probe_key_cols {
            idxs.push(
                probe_col_vec
                    .iter()
                    .position(|c| c.eq_ignore_ascii_case(pk))?,
            );
        }
        branch_probe_key_idxs.push(idxs);
    }

    let n_probe_segs = rels[probe_ri].rel.num_segments();
    let n_slots = slot_map.len();

    // 8. Stream `probe_ri` segments in parallel via Rayon (with ZoneMap + 2-stage late materialization)!
    if let Some((pk_gi, det_ri, ref det_col, keep_k, has_deferred_tiebreaker)) = pk_fd_plan {
        // Fast Path PK-FD (`Q03` & `Q10`): Aggregate solely by `pk_val: i64` (using flat lock-free
        // `B0-FD` atomic accumulators when `det_ri` is the `1:1` unique root of `branches[0]`, or
        // 64 radix shards otherwise), select global Top `keep_k` winners (retaining exact primary-key
        // boundary ties when `has_deferred_tiebreaker` is true, e.g. `o_orderdate` in `Q03`), and
        // late-materialize dependent `GROUP BY` attributes ONLY for those `<= keep_k` keys!
        const FD_SHARDS: usize = 64;
        let JoinExpr::Slot(pk_slot) = compiled_groups[pk_gi] else {
            return None;
        };
        let cmp_fd_full = |a: &(i64, Vec<OwnedVal>, Vec<OwnedVal>),
                           b: &(i64, Vec<OwnedVal>, Vec<OwnedVal>)|
         -> Ordering {
            let limit_oi = if has_deferred_tiebreaker {
                1usize
            } else {
                order_specs.len()
            };
            for (oi, &(_, desc, nulls_first)) in order_specs[..limit_oi].iter().enumerate() {
                let av = &a.2[oi];
                let bv = &b.2[oi];
                let a_null = matches!(av, OwnedVal::Null);
                let b_null = matches!(bv, OwnedVal::Null);
                if a_null || b_null {
                    if a_null && b_null {
                        continue;
                    }
                    let nf = nulls_first.unwrap_or(desc);
                    return if a_null {
                        if nf {
                            Ordering::Less
                        } else {
                            Ordering::Greater
                        }
                    } else if nf {
                        Ordering::Greater
                    } else {
                        Ordering::Less
                    };
                }
                let ord = cmp_owned_vals(av, bv);
                if ord != Ordering::Equal {
                    return if desc { ord.reverse() } else { ord };
                }
            }
            if has_deferred_tiebreaker {
                Ordering::Equal
            } else {
                a.0.cmp(&b.0)
            }
        };

        let prune_cands_fd = |cands: &mut Vec<(i64, Vec<OwnedVal>, Vec<OwnedVal>)>| {
            if cands.len() <= keep_k {
                return;
            }
            cands.select_nth_unstable_by(keep_k - 1, cmp_fd_full);
            if has_deferred_tiebreaker {
                let piv = cands[keep_k - 1].clone();
                cands.retain(|x| cmp_fd_full(x, &piv) != Ordering::Greater);
            } else {
                cands.truncate(keep_k);
            }
        };

        // Check if `branches[0]` is a single `1:1` unique branch rooted at `(det_ri, det_col)` (`Q03`!)
        let b0_fd_key_ci: Option<usize> = if branches.len() == 1
            && compiled_residuals.is_empty()
            && branches[0].probe_key_cols.len() == 1
            && branches[0].num_rows <= 8_000_000
            && agg_specs.len() == 1
            && matches!(
                agg_specs[0].op,
                AggOp::CountStar | AggOp::Count | AggOp::Sum | AggOp::Avg
            )
            && matches!(
                branches[0].lookup,
                BranchLookup::DenseUnique1 { .. }
                    | BranchLookup::PackedU32Unique1 { .. }
                    | BranchLookup::HashUnique1(_)
            ) {
            branches[0]
                .cols
                .iter()
                .position(|cc| cc.id.0 == det_ri && cc.id.1.eq_ignore_ascii_case(det_col))
        } else {
            None
        };

        let mut global_cands: Vec<(i64, Vec<OwnedVal>, Vec<OwnedVal>)> =
            if let Some(pk_b0_ci) = b0_fd_key_ci {
                let n_b = branches[0].num_rows;
                let atomic_cnts: Vec<std::sync::atomic::AtomicU32> = (0..n_b)
                    .into_par_iter()
                    .map(|_| std::sync::atomic::AtomicU32::new(0))
                    .collect();
                let need_sum_arr = matches!(agg_specs[0].op, AggOp::Sum | AggOp::Avg);
                let atomic_sums: Vec<std::sync::atomic::AtomicU64> = if need_sum_arr {
                    (0..n_b)
                        .into_par_iter()
                        .map(|_| std::sync::atomic::AtomicU64::new(0.0f64.to_bits()))
                        .collect()
                } else {
                    Vec::new()
                };
                let saw_float_any = std::sync::atomic::AtomicBool::new(false);
                let any_b0_err = std::sync::atomic::AtomicBool::new(false);
                let b0_key_pci = branch_probe_key_idxs[0][0];

                #[inline(always)]
                fn atomic_add_f64_fd(slot: &std::sync::atomic::AtomicU64, delta: f64) {
                    let mut cur = slot.load(std::sync::atomic::Ordering::Relaxed);
                    loop {
                        let next = (f64::from_bits(cur) + delta).to_bits();
                        match slot.compare_exchange_weak(
                            cur,
                            next,
                            std::sync::atomic::Ordering::Relaxed,
                            std::sync::atomic::Ordering::Relaxed,
                        ) {
                            Ok(_) => break,
                            Err(actual) => cur = actual,
                        }
                    }
                }

                let mut b0_agg_slots_vec: Vec<usize> = Vec::new();
                if let Some(ref je) = agg_specs[0].arg {
                    let mut aset = HashSet::new();
                    je.collect_slots(&mut aset);
                    b0_agg_slots_vec.extend(aset);
                    b0_agg_slots_vec.sort_unstable();
                }

                (0..n_probe_segs).into_par_iter().for_each(|si| {
                    if any_b0_err.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    let Some(loaded) = rels[probe_ri].rel.load_filtered_segment(
                        si,
                        &probe_col_refs,
                        &local_filters[probe_ri],
                    ) else {
                        any_b0_err.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    };
                    let Some((seg, sel)) = loaded else {
                        return;
                    };
                    if sel.is_empty() {
                        return;
                    }
                    let tc = seg.tc();
                    let pcols: Vec<&Col> = probe_col_vec
                        .iter()
                        .filter_map(|c| tc.cols.get(c))
                        .collect();
                    if pcols.len() != probe_col_vec.len() {
                        any_b0_err.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    }
                    let Col::Int(k_ints, k_nulls) = pcols[b0_key_pci] else {
                        any_b0_err.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    };
                    let flat_aggs =
                        try_compile_join_flat_aggs(&agg_specs, &slot_srcs, &pcols, &branches);
                    if let Some(ref fplan) = flat_aggs {
                        if let Some(Some(p0)) = fplan.progs.first()
                            && (p0.has_float || matches!(agg_specs[0].op, AggOp::Avg))
                        {
                            saw_float_any.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        let mut run_brow: u32 = u32::MAX;
                        let mut run_cnt: u32 = 0;
                        let mut run_sum: f64 = 0.0;
                        let k_no_null = k_nulls.is_empty();

                        // Specialized zero-interpreter inner loop (`TPC-H Q03`: `DenseUnique1` + `ProbeMulOneMinus`)!
                        if k_no_null
                            && let BranchLookup::DenseUnique1 {
                                min_key,
                                max_key,
                                slots: bslots,
                            } = &branches[0].lookup
                            && let Some(Some(p0)) = fplan.progs.first()
                            && p0.len == 1
                            && let JoinFlatNumOp::ProbeMulOneMinus(ca, cb) = p0.ops[0]
                        {
                            let min_k = *min_key;
                            let max_k = *max_key;
                            let bsl = bslots.as_slice();
                            let sa = fplan.pf64[ca];
                            let sb = fplan.pf64[cb];
                            macro_rules! run_q03_slice {
                                ($kslice:expr) => {{
                                    for &r_u32 in &sel {
                                        let r_idx = r_u32 as usize;
                                        let k = $kslice[r_idx] as i64;
                                        if k < min_k || k > max_k {
                                            continue;
                                        }
                                        let b_row = bsl[(k - min_k) as usize];
                                        if b_row == u32::MAX {
                                            continue;
                                        }
                                        let v = sa[r_idx] * (1.0 - sb[r_idx]);
                                        if b_row == run_brow {
                                            run_cnt += 1;
                                            run_sum += v;
                                        } else {
                                            if run_cnt > 0 {
                                                let dst = run_brow as usize;
                                                atomic_cnts[dst].fetch_add(
                                                    run_cnt,
                                                    std::sync::atomic::Ordering::Relaxed,
                                                );
                                                if need_sum_arr {
                                                    atomic_add_f64_fd(&atomic_sums[dst], run_sum);
                                                }
                                            }
                                            run_brow = b_row;
                                            run_cnt = 1;
                                            run_sum = v;
                                        }
                                    }
                                }};
                            }
                            match k_ints {
                                Ints::I32(ks) => run_q03_slice!(ks),
                                Ints::I64(ks) => run_q03_slice!(ks),
                                Ints::I16(ks) => run_q03_slice!(ks),
                                Ints::I8(ks) => run_q03_slice!(ks),
                            }
                            if run_cnt > 0 {
                                let dst = run_brow as usize;
                                atomic_cnts[dst]
                                    .fetch_add(run_cnt, std::sync::atomic::Ordering::Relaxed);
                                if need_sum_arr {
                                    atomic_add_f64_fd(&atomic_sums[dst], run_sum);
                                }
                            }
                            return;
                        }

                        for &r_u32 in &sel {
                            let r_idx = r_u32 as usize;
                            if !k_no_null && k_nulls[r_idx] {
                                continue;
                            }
                            let Some(b_row) = branches[0].probe_single_1(k_ints.at(r_idx)) else {
                                continue;
                            };
                            let v = match &fplan.progs[0] {
                                Some(p0) => {
                                    let chosen = [b_row as usize];
                                    fplan.eval_prog(p0, r_idx, &chosen)
                                }
                                None => 0.0,
                            };
                            if b_row == run_brow {
                                run_cnt += 1;
                                run_sum += v;
                            } else {
                                if run_cnt > 0 {
                                    let dst = run_brow as usize;
                                    atomic_cnts[dst]
                                        .fetch_add(run_cnt, std::sync::atomic::Ordering::Relaxed);
                                    if need_sum_arr {
                                        atomic_add_f64_fd(&atomic_sums[dst], run_sum);
                                    }
                                }
                                run_brow = b_row;
                                run_cnt = 1;
                                run_sum = v;
                            }
                        }
                        if run_cnt > 0 {
                            let dst = run_brow as usize;
                            atomic_cnts[dst]
                                .fetch_add(run_cnt, std::sync::atomic::Ordering::Relaxed);
                            if need_sum_arr {
                                atomic_add_f64_fd(&atomic_sums[dst], run_sum);
                            }
                        }
                        return;
                    }

                    let mut tuple = vec![BVal::Null; n_slots];
                    let mut seg_saw_float = false;
                    for &r_u32 in &sel {
                        let r_idx = r_u32 as usize;
                        if !k_nulls.is_empty() && k_nulls[r_idx] {
                            continue;
                        }
                        let Some(b_row) = branches[0].probe_single_1(k_ints.at(r_idx)) else {
                            continue;
                        };
                        let chosen = [b_row as usize];
                        for &si_slot in &b0_agg_slots_vec {
                            tuple[si_slot] =
                                slot_srcs[si_slot].read_val(r_idx, &pcols, &branches, &chosen);
                        }
                        let v = agg_specs[0]
                            .arg
                            .as_ref()
                            .map_or(BVal::Int(1), |je| je.eval(&tuple));
                        match (agg_specs[0].op, v) {
                            (AggOp::CountStar, _) => {
                                atomic_cnts[b_row as usize]
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                            (AggOp::Count, x) => {
                                if !matches!(x, BVal::Null) {
                                    atomic_cnts[b_row as usize]
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                            (AggOp::Sum | AggOp::Avg, BVal::Int(iv)) => {
                                atomic_cnts[b_row as usize]
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                atomic_add_f64_fd(&atomic_sums[b_row as usize], iv as f64);
                            }
                            (AggOp::Sum | AggOp::Avg, BVal::Float(fv)) => {
                                seg_saw_float = true;
                                atomic_cnts[b_row as usize]
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                atomic_add_f64_fd(&atomic_sums[b_row as usize], fv);
                            }
                            _ => {}
                        }
                    }
                    if seg_saw_float || matches!(agg_specs[0].op, AggOp::Avg) {
                        saw_float_any.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                });

                if any_b0_err.load(std::sync::atomic::Ordering::Relaxed) {
                    return None;
                }
                let is_float_agg = saw_float_any.load(std::sync::atomic::Ordering::Relaxed)
                    || matches!(agg_specs[0].op, AggOp::Avg);
                let Col::Int(ref pk_col_ints, ref pk_col_nulls) = branches[0].cols[pk_b0_ci].data else {
                    return None;
                };
                let b0_key_is_unique_root = root_attachments.len() == 1
                    && root_attachments[0].0 == det_ri
                    && root_attachments[0].1.len() == 1
                    && root_attachments[0].1[0].1.eq_ignore_ascii_case(det_col);
                let primary_agg0_order: Option<bool> = {
                    let (col0, desc0, _) = order_specs[0];
                    matches!(post_selects[col0], PostAggExpr::Agg(0)).then_some(desc0)
                };
                const B0_FD_CHUNK: usize = 32_768;
                let n_ch = n_b.div_ceil(B0_FD_CHUNK);
                let sort_specs_len = if has_deferred_tiebreaker {
                    1usize
                } else {
                    order_specs.len()
                };
                if b0_key_is_unique_root {
                    let ch_cands: Vec<Vec<(i64, Vec<OwnedVal>, Vec<OwnedVal>)>> = (0..n_ch)
                        .into_par_iter()
                        .map(|chi| {
                            let st_r = chi * B0_FD_CHUNK;
                            let en_r = (st_r + B0_FD_CHUNK).min(n_b);
                            let mut tmp_gvals = vec![OwnedVal::Null; compiled_groups.len()];
                            let mut out_c: Vec<(i64, Vec<OwnedVal>, Vec<OwnedVal>)> = Vec::new();
                            let mut worst_v: Option<f64> = None;
                            for br in st_r..en_r {
                                let cnt =
                                    atomic_cnts[br].load(std::sync::atomic::Ordering::Relaxed);
                                if cnt == 0 || (!pk_col_nulls.is_empty() && pk_col_nulls[br]) {
                                    continue;
                                }
                                let raw_num = match agg_specs[0].op {
                                    AggOp::CountStar | AggOp::Count => cnt as f64,
                                    AggOp::Sum => f64::from_bits(
                                        atomic_sums[br].load(std::sync::atomic::Ordering::Relaxed),
                                    ),
                                    AggOp::Avg => {
                                        f64::from_bits(
                                            atomic_sums[br]
                                                .load(std::sync::atomic::Ordering::Relaxed),
                                        ) / (cnt as f64)
                                    }
                                    _ => unreachable!(),
                                };
                                if let (Some(desc0), Some(wv)) = (primary_agg0_order, worst_v)
                                    && out_c.len() >= keep_k
                                    && ((desc0 && raw_num < wv) || (!desc0 && raw_num > wv))
                                {
                                    continue;
                                }
                                let pk_val = pk_col_ints.at(br);
                                tmp_gvals[pk_gi] = OwnedVal::Int(pk_val);
                                let av0 = match agg_specs[0].op {
                                    AggOp::CountStar | AggOp::Count => OwnedVal::Int(cnt as i64),
                                    AggOp::Sum if !is_float_agg => {
                                        OwnedVal::Int(raw_num.round() as i64)
                                    }
                                    _ => OwnedVal::Float(raw_num),
                                };
                                let avals = vec![av0];
                                let skeys: Vec<OwnedVal> = order_specs[..sort_specs_len]
                                    .iter()
                                    .map(|&(ci, _, _)| post_selects[ci].eval(&tmp_gvals, &avals))
                                    .collect();
                                out_c.push((pk_val, avals, skeys));
                                if out_c.len() >= keep_k.saturating_mul(2).max(32) {
                                    prune_cands_fd(&mut out_c);
                                    if primary_agg0_order.is_some()
                                        && out_c.len() >= keep_k
                                        && let Some(min_max) = out_c.iter().fold(
                                            None::<f64>,
                                            |acc, item| {
                                                let v = match item.2[0] {
                                                    OwnedVal::Float(f) => Some(f),
                                                    OwnedVal::Int(i) => Some(i as f64),
                                                    _ => None,
                                                }?;
                                                Some(match (acc, primary_agg0_order) {
                                                    (None, _) => v,
                                                    (Some(a), Some(true)) => a.min(v),
                                                    (Some(a), _) => a.max(v),
                                                })
                                            },
                                        )
                                    {
                                        worst_v = Some(min_max);
                                    }
                                }
                            }
                            prune_cands_fd(&mut out_c);
                            out_c
                        })
                        .collect();
                    drop(branches);
                    ch_cands.into_iter().flatten().collect()
                } else {
                    // Many-to-1 branch root -> `det_ri` (`Q10`: multiple `orders` per `customer.c_custkey`!):
                    // merge non-zero `br` entries across 64 radix shards by `pk_val` before Top-K selection!
                    let worker_maps: Vec<Vec<FxMap<i64, (u64, f64)>>> = (0..n_ch)
                        .into_par_iter()
                        .map(|chi| {
                            let st_r = chi * B0_FD_CHUNK;
                            let en_r = (st_r + B0_FD_CHUNK).min(n_b);
                            let mut shards: Vec<FxMap<i64, (u64, f64)>> =
                                (0..FD_SHARDS).map(|_| FxMap::default()).collect();
                            for br in st_r..en_r {
                                let cnt =
                                    atomic_cnts[br].load(std::sync::atomic::Ordering::Relaxed);
                                if cnt == 0 || (!pk_col_nulls.is_empty() && pk_col_nulls[br]) {
                                    continue;
                                }
                                let sum_f = if need_sum_arr {
                                    f64::from_bits(
                                        atomic_sums[br].load(std::sync::atomic::Ordering::Relaxed),
                                    )
                                } else {
                                    0.0
                                };
                                let pk_val = pk_col_ints.at(br);
                                let sh = (((pk_val as u64).wrapping_mul(0x517cc1b727220a95) >> 58)
                                    as usize)
                                    & (FD_SHARDS - 1);
                                let ent = shards[sh].entry(pk_val).or_insert((0, 0.0));
                                ent.0 += cnt as u64;
                                ent.1 += sum_f;
                            }
                            shards
                        })
                        .collect();
                    drop(branches);
                    let shard_cands: Vec<Vec<(i64, Vec<OwnedVal>, Vec<OwnedVal>)>> = (0..FD_SHARDS)
                        .into_par_iter()
                        .map(|sh| {
                            let mut merged: FxMap<i64, (u64, f64)> = FxMap::default();
                            for wm in &worker_maps {
                                for (&pk_val, &(c, s)) in &wm[sh] {
                                    let e = merged.entry(pk_val).or_insert((0, 0.0));
                                    e.0 += c;
                                    e.1 += s;
                                }
                            }
                            let mut tmp_gvals = vec![OwnedVal::Null; compiled_groups.len()];
                            let mut out_c: Vec<(i64, Vec<OwnedVal>, Vec<OwnedVal>)> =
                                Vec::with_capacity(merged.len().min(keep_k.saturating_mul(2) + 8));
                            for (pk_val, (cnt_u64, sum_f)) in merged {
                                let raw_num = match agg_specs[0].op {
                                    AggOp::CountStar | AggOp::Count => cnt_u64 as f64,
                                    AggOp::Sum => sum_f,
                                    AggOp::Avg => sum_f / (cnt_u64 as f64),
                                    _ => unreachable!(),
                                };
                                tmp_gvals[pk_gi] = OwnedVal::Int(pk_val);
                                let av0 = match agg_specs[0].op {
                                    AggOp::CountStar | AggOp::Count => {
                                        OwnedVal::Int(cnt_u64 as i64)
                                    }
                                    AggOp::Sum if !is_float_agg => {
                                        OwnedVal::Int(raw_num.round() as i64)
                                    }
                                    _ => OwnedVal::Float(raw_num),
                                };
                                let avals = vec![av0];
                                let skeys: Vec<OwnedVal> = order_specs[..sort_specs_len]
                                    .iter()
                                    .map(|&(ci, _, _)| post_selects[ci].eval(&tmp_gvals, &avals))
                                    .collect();
                                out_c.push((pk_val, avals, skeys));
                                if out_c.len() >= keep_k.saturating_mul(2).max(32) {
                                    prune_cands_fd(&mut out_c);
                                }
                            }
                            prune_cands_fd(&mut out_c);
                            out_c
                        })
                        .collect();
                    shard_cands.into_iter().flatten().collect()
                }
            } else {
                let mut stage1_slots_vec: Vec<usize> = active_slots.iter().copied().collect();
                stage1_slots_vec.sort_unstable();
                let sort_specs_len = if has_deferred_tiebreaker {
                    1usize
                } else {
                    order_specs.len()
                };

                let any_fd_err = std::sync::atomic::AtomicBool::new(false);
                let mut worker_fd: Vec<Vec<FxMap<i64, Vec<AggState>>>> = (0..n_probe_segs)
                    .into_par_iter()
                    .fold(
                        || {
                            (0..FD_SHARDS)
                                .map(|_| FxMap::<i64, Vec<AggState>>::default())
                                .collect::<Vec<_>>()
                        },
                        |mut fshards: Vec<FxMap<i64, Vec<AggState>>>, si| {
                            if any_fd_err.load(std::sync::atomic::Ordering::Relaxed) {
                                return fshards;
                            }
                            let Some(loaded) = rels[probe_ri].rel.load_filtered_segment(
                                si,
                                &probe_col_refs,
                                &local_filters[probe_ri],
                            ) else {
                                any_fd_err.store(true, std::sync::atomic::Ordering::Relaxed);
                                return fshards;
                            };
                            let Some((seg, sel)) = loaded else {
                                return fshards;
                            };
                            let tc = seg.tc();
                            let pcols: Vec<&Col> = probe_col_vec
                                .iter()
                                .filter_map(|c| tc.cols.get(c))
                                .collect();
                            if pcols.len() != probe_col_vec.len() {
                                any_fd_err.store(true, std::sync::atomic::Ordering::Relaxed);
                                return fshards;
                            }
                            let mut chosen_b = vec![0usize; branches.len()];
                            let mut tuple = vec![BVal::Null; n_slots];

                            for &r_u32 in &sel {
                                probe_row_recursive_sparse(
                                    0,
                                    r_u32 as usize,
                                    &pcols,
                                    &branches,
                                    &branch_probe_key_idxs,
                                    &slot_srcs,
                                    &stage1_slots_vec,
                                    &mut chosen_b,
                                    &mut tuple,
                                    &mut |_cb, tup| {
                                        for res in &compiled_residuals {
                                            if !matches!(res.eval(tup), BVal::Bool(true)) {
                                                return;
                                            }
                                        }
                                        let BVal::Int(pk_val) = tup[pk_slot] else {
                                            return;
                                        };
                                        let sh =
                                            (((pk_val as u64).wrapping_mul(0x517cc1b727220a95))
                                                >> 58)
                                                as usize;
                                        if let Some(accs) = fshards[sh].get_mut(&pk_val) {
                                            for (ai, spec) in agg_specs.iter().enumerate() {
                                                let v = spec
                                                    .arg
                                                    .as_ref()
                                                    .map_or(BVal::Int(1), |je| je.eval(tup));
                                                accs[ai].update(spec.op, v);
                                            }
                                        } else {
                                            let mut accs: Vec<AggState> = agg_specs
                                                .iter()
                                                .map(|s| AggState::new(s.op))
                                                .collect();
                                            for (ai, spec) in agg_specs.iter().enumerate() {
                                                let v = spec
                                                    .arg
                                                    .as_ref()
                                                    .map_or(BVal::Int(1), |je| je.eval(tup));
                                                accs[ai].update(spec.op, v);
                                            }
                                            fshards[sh].insert(pk_val, accs);
                                        }
                                    },
                                );
                            }
                            fshards
                        },
                    )
                    .collect();
                if any_fd_err.load(std::sync::atomic::Ordering::Relaxed) {
                    return None;
                }
                drop(branches);

                let mut fd_by_shard: Vec<Vec<FxMap<i64, Vec<AggState>>>> = (0..FD_SHARDS)
                    .map(|_| Vec::with_capacity(worker_fd.len()))
                    .collect();
                for wv in &mut worker_fd {
                    for (sh, m) in wv.iter_mut().enumerate() {
                        fd_by_shard[sh].push(std::mem::take(m));
                    }
                }
                drop(worker_fd);

                let shard_top: Vec<Vec<(i64, Vec<OwnedVal>, Vec<OwnedVal>)>> = fd_by_shard
                    .into_par_iter()
                    .map(|mut parts| {
                        let mut merged = parts.pop().unwrap_or_default();
                        for pm in parts {
                            for (pk_val, saccs) in pm {
                                if let Some(dst) = merged.get_mut(&pk_val) {
                                    for (ai, part) in saccs.into_iter().enumerate() {
                                        dst[ai].merge(agg_specs[ai].op, part);
                                    }
                                } else {
                                    merged.insert(pk_val, saccs);
                                }
                            }
                        }
                        let mut tmp_gvals = vec![OwnedVal::Null; compiled_groups.len()];
                        let mut cands: Vec<(i64, Vec<OwnedVal>, Vec<OwnedVal>)> =
                            Vec::with_capacity(merged.len());
                        for (pk_val, st_vec) in merged {
                            tmp_gvals[pk_gi] = OwnedVal::Int(pk_val);
                            let avals: Vec<OwnedVal> = st_vec
                                .iter()
                                .enumerate()
                                .map(|(ai, st)| st.finalize(agg_specs[ai].op))
                                .collect();
                            let sort_keys: Vec<OwnedVal> = order_specs[..sort_specs_len]
                                .iter()
                                .map(|&(ci, _, _)| post_selects[ci].eval(&tmp_gvals, &avals))
                                .collect();
                            cands.push((pk_val, avals, sort_keys));
                        }
                        prune_cands_fd(&mut cands);
                        cands
                    })
                    .collect();
                shard_top.into_iter().flatten().collect()
            };

        prune_cands_fd(&mut global_cands);
        if !has_deferred_tiebreaker {
            global_cands.sort_by(cmp_fd_full);
        }

        let winners_slice = if has_deferred_tiebreaker {
            if global_cands.is_empty() {
                return Some((out_names, Vec::new()));
            }
            &global_cands[..]
        } else {
            let off = query.offset.unwrap_or(0);
            if off >= global_cands.len() {
                return Some((out_names, Vec::new()));
            }
            let end = query.limit.map_or(global_cands.len(), |l| {
                off.saturating_add(l).min(global_cands.len())
            });
            let w = &global_cands[off..end];
            if w.is_empty() {
                return Some((out_names, Vec::new()));
            }
            w
        };

        // Late-materialize `det_ri` subtree ONLY for the winning primary keys!
        let winner_keys: Vec<i64> = winners_slice.iter().map(|(k_val, _, _)| *k_val).collect();
        let mut fd_filters: Vec<Vec<LocalFilter>> = vec![Vec::new(); k];
        fd_filters[det_ri].push(LocalFilter::KeyIn {
            col: det_col.clone(),
            set: IntKeySet::from_vec(winner_keys),
            negated: false,
        });
        let mut fd_slot_map: Vec<(usize, String)> = Vec::new();
        let mut fd_compiled_groups: Vec<Option<JoinExpr>> = Vec::with_capacity(group_raw.len());
        for (gi, ge) in group_raw.iter().enumerate() {
            if gi == pk_gi {
                fd_compiled_groups.push(None);
            } else {
                fd_compiled_groups.push(Some(compile_join_expr(ge, rels, &mut fd_slot_map)?));
            }
        }
        let mut fd_needed: Vec<HashSet<String>> = vec![HashSet::new(); k];
        for (ri, cn) in &fd_slot_map {
            fd_needed[*ri].insert(cn.clone());
        }
        let det_b_nodes: Vec<usize> = (0..k)
            .filter(|&ri| ri == det_ri || branch_owner[ri] == branch_owner[det_ri])
            .collect();
        let det_branch = build_snowflake_branch(
            det_ri,
            &[(det_col.clone(), det_col.clone())],
            &det_b_nodes,
            &tree_children,
            rels,
            &mut fd_filters,
            &fd_needed,
        )?;
        let mut fd_col_idxs: Vec<usize> = Vec::with_capacity(fd_slot_map.len());
        for (s_ri, s_col) in &fd_slot_map {
            let ci = det_branch
                .cols
                .iter()
                .position(|cc| cc.id.0 == *s_ri && cc.id.1.eq_ignore_ascii_case(s_col))?;
            fd_col_idxs.push(ci);
        }

        let mut fd_tuple = vec![BVal::Null; fd_slot_map.len()];
        if has_deferred_tiebreaker {
            let mut full_owned: Vec<Vec<OwnedVal>> = Vec::with_capacity(winners_slice.len());
            for (pk_val, avals, _) in winners_slice {
                let d_row = det_branch.probe_single_1(*pk_val)? as usize;
                for (si, &ci) in fd_col_idxs.iter().enumerate() {
                    fd_tuple[si] = read_col_bval(&det_branch.cols[ci].data, d_row);
                }
                let gvals: Vec<OwnedVal> = fd_compiled_groups
                    .iter()
                    .map(|opt_ge| match opt_ge {
                        None => OwnedVal::Int(*pk_val),
                        Some(ge) => ge.eval(&fd_tuple).to_owned_val(),
                    })
                    .collect();
                let row_owned: Vec<OwnedVal> = post_selects
                    .iter()
                    .map(|pe| pe.eval(&gvals, avals))
                    .collect();
                full_owned.push(row_owned);
            }
            sort_and_slice_owned(&mut full_owned, &order_specs, query.offset, query.limit);
            let final_rows: Vec<Vec<serde_json::Value>> = full_owned
                .into_iter()
                .map(|r| {
                    r.into_iter()
                        .take(visible_cols)
                        .map(|v| v.to_json())
                        .collect()
                })
                .collect();
            return Some((out_names, final_rows));
        }

        let mut final_rows: Vec<Vec<serde_json::Value>> = Vec::with_capacity(winners_slice.len());
        for (pk_val, avals, _) in winners_slice {
            let d_row = det_branch.probe_single_1(*pk_val)? as usize;
            for (si, &ci) in fd_col_idxs.iter().enumerate() {
                fd_tuple[si] = read_col_bval(&det_branch.cols[ci].data, d_row);
            }
            let gvals: Vec<OwnedVal> = fd_compiled_groups
                .iter()
                .map(|opt_ge| match opt_ge {
                    None => OwnedVal::Int(*pk_val),
                    Some(ge) => ge.eval(&fd_tuple).to_owned_val(),
                })
                .collect();
            let row: Vec<serde_json::Value> = post_selects[..visible_cols]
                .iter()
                .map(|pe| pe.eval(&gvals, avals).to_json())
                .collect();
            final_rows.push(row);
        }
        return Some((out_names, final_rows));
    }

    if is_agg_query {
        if compiled_groups.is_empty() {
            // Ungrouped aggregate (`Q06`, `Q14`, `Q17`, `Q19`)
            let ungrouped_all_unique = !branches.is_empty()
                && branches.iter().all(|b| {
                    matches!(
                        b.lookup,
                        BranchLookup::DenseUnique1 { .. }
                            | BranchLookup::PackedU32Unique1 { .. }
                            | BranchLookup::HashUnique1(_)
                            | BranchLookup::PackedU32Unique2 { .. }
                            | BranchLookup::HashUnique2(_)
                    )
                });
            let mut ungrouped_res_slots: Vec<usize> = Vec::new();
            let mut ungrouped_agg_slots: Vec<usize> = Vec::new();
            if ungrouped_all_unique {
                let mut rset = HashSet::new();
                for rj in &compiled_residuals {
                    rj.collect_slots(&mut rset);
                }
                ungrouped_res_slots.extend(rset.iter().copied());
                ungrouped_res_slots.sort_unstable();
                let mut aset = HashSet::new();
                for sp in &agg_specs {
                    if let Some(ref je) = sp.arg {
                        je.collect_slots(&mut aset);
                    }
                }
                for s in aset {
                    if !rset.contains(&s) {
                        ungrouped_agg_slots.push(s);
                    }
                }
                ungrouped_agg_slots.sort_unstable();
            }

            let seg_accs: Option<Vec<Vec<AggState>>> = (0..n_probe_segs)
                .into_par_iter()
                .map(|si| {
                    let Some((seg, sel)) = rels[probe_ri].rel.load_filtered_segment(
                        si,
                        &probe_col_refs,
                        &local_filters[probe_ri],
                    )?
                    else {
                        return Some(agg_specs.iter().map(|s| AggState::new(s.op)).collect());
                    };
                    let tc = seg.tc();
                    let pcols: Vec<&Col> = probe_col_vec
                        .iter()
                        .filter_map(|c| tc.cols.get(c))
                        .collect();
                    if pcols.len() != probe_col_vec.len() {
                        return None;
                    }
                    let mut accs: Vec<AggState> =
                        agg_specs.iter().map(|s| AggState::new(s.op)).collect();
                    if branches.is_empty()
                        && compiled_residuals.is_empty()
                        && let Some(fplan) =
                            try_compile_flat_agg_plan(&agg_specs, &slot_srcs, &pcols)
                    {
                        let nu = fplan.unique_progs.len();
                        let mut usums = [0.0f64; 10];
                        let f64s = fplan.f64_cols.as_slice();
                        let i64s = fplan.i64_cols.as_slice();
                        for &r_u32 in &sel {
                            let r_idx = r_u32 as usize;
                            for ui in 0..nu {
                                usums[ui] += fplan.unique_progs[ui].eval_row(f64s, i64s, r_idx);
                            }
                        }
                        let seg_cnt = sel.len() as u64;
                        if seg_cnt > 0 {
                            for (ai, spec) in agg_specs.iter().enumerate() {
                                match fplan.spec_prog_idx[ai] {
                                    None => accs[ai].cnt = seg_cnt,
                                    Some(ui) => {
                                        accs[ai].cnt = seg_cnt;
                                        accs[ai].saw_float = true;
                                        accs[ai].add_f64(usums[ui]);
                                    }
                                }
                                let _ = spec;
                            }
                        }
                        return Some(accs);
                    }
                    let mut chosen_b = vec![0usize; branches.len()];
                    let mut tuple = vec![BVal::Null; n_slots];

                    if ungrouped_all_unique {
                        let fast_branch_res = if !compiled_residuals.is_empty() {
                            try_compile_fast_branch_residuals(
                                &compiled_residuals,
                                &slot_srcs,
                                &branches,
                            )
                        } else {
                            Some(Vec::new())
                        };
                        let flat_aggs =
                            try_compile_join_flat_aggs(&agg_specs, &slot_srcs, &pcols, &branches);
                        'uflat: for &r_u32 in &sel {
                            let r_idx = r_u32 as usize;
                            if !probe_unique_branches_flat(
                                r_idx,
                                &pcols,
                                &branches,
                                &branch_probe_key_idxs,
                                &mut chosen_b,
                            ) {
                                continue;
                            }
                            if !compiled_residuals.is_empty() {
                                if let Some(ref fbr) = fast_branch_res {
                                    if !eval_fast_branch_residuals(fbr, &chosen_b) {
                                        continue 'uflat;
                                    }
                                } else {
                                    for &si_slot in &ungrouped_res_slots {
                                        tuple[si_slot] = slot_srcs[si_slot]
                                            .read_val(r_idx, &pcols, &branches, &chosen_b);
                                    }
                                    for res in &compiled_residuals {
                                        if !matches!(res.eval(&tuple), BVal::Bool(true)) {
                                            continue 'uflat;
                                        }
                                    }
                                }
                            }
                            if let Some(ref fplan) = flat_aggs {
                                for (ai, p_opt) in fplan.progs.iter().enumerate() {
                                    accs[ai].cnt += 1;
                                    if let Some(p) = p_opt {
                                        let v = fplan.eval_prog(p, r_idx, &chosen_b);
                                        if p.has_float || matches!(agg_specs[ai].op, AggOp::Avg) {
                                            accs[ai].saw_float = true;
                                            accs[ai].add_f64(v);
                                        } else {
                                            accs[ai].isum += v as i128;
                                        }
                                    }
                                }
                            } else {
                                for &si_slot in &ungrouped_agg_slots {
                                    tuple[si_slot] = slot_srcs[si_slot]
                                        .read_val(r_idx, &pcols, &branches, &chosen_b);
                                }
                                for (ai, spec) in agg_specs.iter().enumerate() {
                                    let v = spec
                                        .arg
                                        .as_ref()
                                        .map_or(BVal::Int(1), |je| je.eval(&tuple));
                                    accs[ai].update(spec.op, v);
                                }
                            }
                        }
                        return Some(accs);
                    }

                    for &r_u32 in &sel {
                        probe_row_recursive(
                            0,
                            r_u32 as usize,
                            &pcols,
                            &branches,
                            &branch_probe_key_idxs,
                            &slot_srcs,
                            &compiled_residuals,
                            &mut chosen_b,
                            &mut tuple,
                            &mut |tup| {
                                for (ai, spec) in agg_specs.iter().enumerate() {
                                    let v =
                                        spec.arg.as_ref().map_or(BVal::Int(1), |je| je.eval(tup));
                                    accs[ai].update(spec.op, v);
                                }
                            },
                        );
                    }
                    Some(accs)
                })
                .collect();

            let mut final_accs: Vec<AggState> =
                agg_specs.iter().map(|s| AggState::new(s.op)).collect();
            for sa in seg_accs? {
                for (ai, part) in sa.into_iter().enumerate() {
                    final_accs[ai].merge(agg_specs[ai].op, part);
                }
            }
            let gvals: Vec<OwnedVal> = Vec::new();
            let avals: Vec<OwnedVal> = final_accs
                .iter()
                .enumerate()
                .map(|(ai, st)| st.finalize(agg_specs[ai].op))
                .collect();
            if let Some(ref hc) = having_compiled
                && !matches!(hc.eval(&gvals, &avals), OwnedVal::Bool(true))
            {
                return Some((out_names, Vec::new()));
            }
            let row: Vec<serde_json::Value> = post_selects[..visible_cols]
                .iter()
                .map(|pe| pe.eval(&gvals, &avals).to_json())
                .collect();
            return Some((out_names, vec![row]));
        } else {
            // Fast Path A-MM: Single-`i64` `GROUP BY` Numeric `MIN` / `MAX` (`Q02` correlated `MIN(ps_supplycost)`)
            if compiled_residuals.is_empty()
                && compiled_groups.len() == 1
                && agg_specs.len() == 1
                && matches!(agg_specs[0].op, AggOp::Min | AggOp::Max)
                && let JoinExpr::Slot(gs) = compiled_groups[0]
                && let SlotSource::Probe(grp_pci) = slot_srcs[gs]
                && rels[probe_ri].rel.col_is_int(&probe_col_vec[grp_pci])
                && let Some(ref val_je) = agg_specs[0].arg
            {
                let is_min = agg_specs[0].op == AggOp::Min;
                let any_mm_err = std::sync::atomic::AtomicBool::new(false);

                // Zero-recursion flat unique-branch slice fast path (`Q02`: `MIN(ps_supplycost) GROUP BY ps_partkey`)!
                let all_mm_unique_1 = branches.iter().all(|b| {
                    b.probe_key_cols.len() == 1
                        && matches!(
                            b.lookup,
                            BranchLookup::DenseUnique1 { .. }
                                | BranchLookup::PackedU32Unique1 { .. }
                                | BranchLookup::HashUnique1(_)
                        )
                });
                if all_mm_unique_1
                    && let JoinExpr::Slot(vs) = *val_je
                    && let SlotSource::Probe(val_pci) = slot_srcs[vs]
                {
                    let flat_maps: Option<Vec<FxMap<i64, f64>>> = (0..n_probe_segs)
                        .into_par_iter()
                        .map(|si| {
                            let Some((seg, sel)) = rels[probe_ri].rel.load_filtered_segment(
                                si,
                                &probe_col_refs,
                                &local_filters[probe_ri],
                            )?
                            else {
                                return Some(FxMap::default());
                            };
                            if sel.is_empty() {
                                return Some(FxMap::default());
                            }
                            let tc = seg.tc();
                            let pcols: Vec<&Col> = probe_col_vec
                                .iter()
                                .filter_map(|c| tc.cols.get(c))
                                .collect();
                            if pcols.len() != probe_col_vec.len() {
                                return None;
                            }
                            let (Col::Int(grp_ints, grp_nls), Col::Float(val_f64, val_nls)) =
                                (pcols[grp_pci], pcols[val_pci])
                            else {
                                return None;
                            };
                            if !grp_nls.is_empty() || !val_nls.is_empty() {
                                return None;
                            }
                            let mut fk_cols: Vec<(&Ints, &[bool])> =
                                Vec::with_capacity(branches.len());
                            for kidxs in &branch_probe_key_idxs {
                                let Col::Int(fki, fkn) = pcols[kidxs[0]] else {
                                    return None;
                                };
                                fk_cols.push((fki, fkn.as_slice()));
                            }
                            let mut m: FxMap<i64, f64> = FxMap::default();
                            'r_loop: for &r_u32 in &sel {
                                let r = r_u32 as usize;
                                for ((fki, fkn), b) in fk_cols.iter().zip(branches.iter()) {
                                    if nl(fkn, r) || b.probe_single_1(fki.at(r)).is_none() {
                                        continue 'r_loop;
                                    }
                                }
                                let gk = grp_ints.at(r);
                                let v = val_f64[r];
                                m.entry(gk)
                                    .and_modify(|cur| {
                                        if is_min {
                                            if v.total_cmp(cur) == Ordering::Less {
                                                *cur = v;
                                            }
                                        } else if v.total_cmp(cur) == Ordering::Greater {
                                            *cur = v;
                                        }
                                    })
                                    .or_insert(v);
                            }
                            Some(m)
                        })
                        .collect();
                    if let Some(seg_fmaps) = flat_maps {
                        let mut merged: FxMap<i64, f64> = FxMap::default();
                        for sm in seg_fmaps {
                            for (gk, v) in sm {
                                merged
                                    .entry(gk)
                                    .and_modify(|cur| {
                                        if is_min {
                                            if v.total_cmp(cur) == Ordering::Less {
                                                *cur = v;
                                            }
                                        } else if v.total_cmp(cur) == Ordering::Greater {
                                            *cur = v;
                                        }
                                    })
                                    .or_insert(v);
                            }
                        }
                        let mut out_owned: Vec<Vec<OwnedVal>> = Vec::with_capacity(merged.len());
                        let mut gvals = vec![OwnedVal::Null; 1];
                        let mut avals = vec![OwnedVal::Null; 1];
                        for (gk, v) in merged {
                            gvals[0] = OwnedVal::Int(gk);
                            avals[0] = OwnedVal::Float(v);
                            if let Some(ref hc) = having_compiled
                                && !matches!(hc.eval(&gvals, &avals), OwnedVal::Bool(true))
                            {
                                continue;
                            }
                            let row: Vec<OwnedVal> = post_selects
                                .iter()
                                .map(|pe| pe.eval(&gvals, &avals))
                                .collect();
                            out_owned.push(row);
                        }
                        sort_and_slice_owned(&mut out_owned, &order_specs, query.offset, query.limit);
                        let final_rows: Vec<Vec<serde_json::Value>> = out_owned
                            .into_iter()
                            .map(|r| {
                                r.into_iter()
                                    .take(visible_cols)
                                    .map(|v| v.to_json())
                                    .collect()
                            })
                            .collect();
                        return Some((out_names, final_rows));
                    }
                }
                #[derive(Clone, Copy)]
                enum NumExt {
                    Empty,
                    Int(i64),
                    Float(f64),
                }
                impl NumExt {
                    #[inline]
                    fn feed(&mut self, is_min: bool, v: BVal<'_>) -> bool {
                        match (*self, v) {
                            (_, BVal::Null) => true,
                            (NumExt::Empty, BVal::Int(i)) => {
                                *self = NumExt::Int(i);
                                true
                            }
                            (NumExt::Empty, BVal::Float(f)) => {
                                *self = NumExt::Float(f);
                                true
                            }
                            (NumExt::Int(a), BVal::Int(b)) => {
                                *self = NumExt::Int(if is_min { a.min(b) } else { a.max(b) });
                                true
                            }
                            (NumExt::Float(a), BVal::Float(b)) => {
                                let ord = a.total_cmp(&b);
                                let pick_b = if is_min {
                                    ord == Ordering::Greater
                                } else {
                                    ord == Ordering::Less
                                };
                                if pick_b {
                                    *self = NumExt::Float(b);
                                }
                                true
                            }
                            (NumExt::Int(a), BVal::Float(b)) => {
                                let af = a as f64;
                                let ord = af.total_cmp(&b);
                                let pick_b = if is_min {
                                    ord == Ordering::Greater
                                } else {
                                    ord == Ordering::Less
                                };
                                *self = NumExt::Float(if pick_b { b } else { af });
                                true
                            }
                            (NumExt::Float(a), BVal::Int(b)) => {
                                let bf = b as f64;
                                let ord = a.total_cmp(&bf);
                                let pick_b = if is_min {
                                    ord == Ordering::Greater
                                } else {
                                    ord == Ordering::Less
                                };
                                if pick_b {
                                    *self = NumExt::Float(bf);
                                }
                                true
                            }
                            _ => false,
                        }
                    }
                    #[inline]
                    fn merge(&mut self, is_min: bool, other: Self) {
                        match other {
                            NumExt::Empty => {}
                            NumExt::Int(i) => {
                                let _ = self.feed(is_min, BVal::Int(i));
                            }
                            NumExt::Float(f) => {
                                let _ = self.feed(is_min, BVal::Float(f));
                            }
                        }
                    }
                    #[inline]
                    fn to_owned(self) -> OwnedVal {
                        match self {
                            NumExt::Empty => OwnedVal::Null,
                            NumExt::Int(i) => OwnedVal::Int(i),
                            NumExt::Float(f) => OwnedVal::Float(f),
                        }
                    }
                }

                let seg_maps: Vec<FxMap<Option<i64>, NumExt>> = (0..n_probe_segs)
                    .into_par_iter()
                    .map(|si| {
                        let mut m: FxMap<Option<i64>, NumExt> = FxMap::default();
                        if any_mm_err.load(std::sync::atomic::Ordering::Relaxed) {
                            return m;
                        }
                        let Some(loaded) = rels[probe_ri].rel.load_filtered_segment(
                            si,
                            &probe_col_refs,
                            &local_filters[probe_ri],
                        ) else {
                            any_mm_err.store(true, std::sync::atomic::Ordering::Relaxed);
                            return m;
                        };
                        let Some((seg, sel)) = loaded else {
                            return m;
                        };
                        if sel.is_empty() {
                            return m;
                        }
                        let tc = seg.tc();
                        let pcols: Vec<&Col> = probe_col_vec
                            .iter()
                            .filter_map(|c| tc.cols.get(c))
                            .collect();
                        if pcols.len() != probe_col_vec.len() {
                            any_mm_err.store(true, std::sync::atomic::Ordering::Relaxed);
                            return m;
                        }
                        let mut chosen_b = vec![0usize; branches.len()];
                        let mut tuple = vec![BVal::Null; n_slots];
                        for &r_u32 in &sel {
                            probe_row_recursive(
                                0,
                                r_u32 as usize,
                                &pcols,
                                &branches,
                                &branch_probe_key_idxs,
                                &slot_srcs,
                                &compiled_residuals,
                                &mut chosen_b,
                                &mut tuple,
                                &mut |tup| {
                                    let gk = match tup[gs] {
                                        BVal::Int(k) => Some(k),
                                        BVal::Null => None,
                                        _ => {
                                            any_mm_err
                                                .store(true, std::sync::atomic::Ordering::Relaxed);
                                            return;
                                        }
                                    };
                                    let v = val_je.eval(tup);
                                    let ent = m.entry(gk).or_insert(NumExt::Empty);
                                    if !ent.feed(is_min, v) {
                                        any_mm_err
                                            .store(true, std::sync::atomic::Ordering::Relaxed);
                                    }
                                },
                            );
                        }
                        m
                    })
                    .collect();

                if !any_mm_err.load(std::sync::atomic::Ordering::Relaxed) {
                    let mut merged: FxMap<Option<i64>, NumExt> = FxMap::default();
                    for sm in seg_maps {
                        for (gk, ext) in sm {
                            merged
                                .entry(gk)
                                .and_modify(|dst| dst.merge(is_min, ext))
                                .or_insert(ext);
                        }
                    }
                    let mut out_owned: Vec<Vec<OwnedVal>> = Vec::with_capacity(merged.len());
                    let mut gvals = vec![OwnedVal::Null; 1];
                    let mut avals = vec![OwnedVal::Null; 1];
                    for (gk, ext) in merged {
                        gvals[0] = gk.map_or(OwnedVal::Null, OwnedVal::Int);
                        avals[0] = ext.to_owned();
                        if let Some(ref hc) = having_compiled
                            && !matches!(hc.eval(&gvals, &avals), OwnedVal::Bool(true))
                        {
                            continue;
                        }
                        let row: Vec<OwnedVal> = post_selects
                            .iter()
                            .map(|pe| pe.eval(&gvals, &avals))
                            .collect();
                        out_owned.push(row);
                    }
                    sort_and_slice_owned(&mut out_owned, &order_specs, query.offset, query.limit);
                    let final_rows: Vec<Vec<serde_json::Value>> = out_owned
                        .into_iter()
                        .map(|r| {
                            r.into_iter()
                                .take(visible_cols)
                                .map(|v| v.to_json())
                                .collect()
                        })
                        .collect();
                    return Some((out_names, final_rows));
                }
            }

            // Fast Path A: 64-Shard Radix-Partitioned Single-`i64` `GROUP BY` (`Q18` `lineitem` 15M groups!)
            let single_int_group_pci: Option<usize> = if compiled_residuals.is_empty()
                && compiled_groups.len() == 1
                && agg_specs.len() <= 2
                && !agg_specs
                    .iter()
                    .any(|s| matches!(s.op, AggOp::CountDistinctInt | AggOp::Min | AggOp::Max))
                && let JoinExpr::Slot(gs) = compiled_groups[0]
                && let SlotSource::Probe(pci) = slot_srcs[gs]
                && rels[probe_ri].rel.col_is_int(&probe_col_vec[pci])
            {
                Some(pci)
            } else {
                None
            };

            if let Some(grp_pci) = single_int_group_pci {
                const RADIX_SHARDS: usize = 64;
                let op0 = agg_specs.first().map_or(AggOp::CountStar, |s| s.op);
                let op1 = agg_specs.get(1).map_or(AggOp::CountStar, |s| s.op);
                let check_self_sum = |st_arr: &[CompactNumAgg; 2],
                                      total_agg: &CompactNumAgg,
                                      sum_ai: usize,
                                      cmp_op: Operator,
                                      scale_f: f64|
                 -> bool {
                    let g_st = &st_arr[sum_ai];
                    if total_agg.cnt == 0 || g_st.cnt == 0 {
                        return false;
                    }
                    let g_val = (g_st.fsum + g_st.fcomp) + (g_st.isum as f64);
                    let total_val =
                        (total_agg.fsum + total_agg.fcomp) + (total_agg.isum as f64);
                    eval_float_cmp(g_val, cmp_op, total_val * scale_f)
                };

                // Fast Path A0: Disjoint / Boundary-Stitched Segment ZoneMap Local Aggregation (`Q18` & `Q11`: 60M / 8M rows -> L2-resident flat slice instead of 64-shard `FxMap`!)
                if branches.is_empty()
                    && let Some(seg_bounds) = rels[probe_ri]
                        .rel
                        .col_disjoint_segment_bounds(&probe_col_vec[grp_pci])
                {
                    type SegAggPart = (
                        Vec<Vec<OwnedVal>>,
                        Vec<(i64, [CompactNumAgg; 2])>,
                        Vec<(i64, [CompactNumAgg; 2])>,
                    );
                    let defer_for_self_sum = self_sum_threshold.is_some();
                    let seg_parts: Option<Vec<SegAggPart>> = (0..n_probe_segs)
                        .into_par_iter()
                        .map(|si| {
                            let Some((lo, hi, inner_lo, inner_hi)) = seg_bounds[si] else {
                                return Some((Vec::new(), Vec::new(), Vec::new()));
                            };
                            let Some((seg, sel)) = rels[probe_ri].rel.load_filtered_segment(
                                si,
                                &probe_col_refs,
                                &local_filters[probe_ri],
                            )?
                            else {
                                return Some((Vec::new(), Vec::new(), Vec::new()));
                            };
                            let tc = seg.tc();
                            let pcols: Vec<&Col> = probe_col_vec
                                .iter()
                                .filter_map(|c| tc.cols.get(c))
                                .collect();
                            if pcols.len() != probe_col_vec.len() {
                                return None;
                            }
                            let mut out_seg: Vec<Vec<OwnedVal>> = Vec::new();
                            let mut deferred_int: Vec<(i64, [CompactNumAgg; 2])> = Vec::new();
                            let mut boundary: Vec<(i64, [CompactNumAgg; 2])> = Vec::new();
                            let mut gvals = vec![OwnedVal::Null; 1];
                            let mut avals = vec![OwnedVal::Null; agg_specs.len()];
                            let mut tuple = vec![BVal::Null; n_slots];

                            let span_i128 = (hi as i128) - (lo as i128) + 1;
                            if span_i128 > 0 && span_i128 <= 2_097_152 && agg_specs.len() <= 1 {
                                let span = span_i128 as usize;
                                let mut flat = vec![CompactNumAgg::default(); span];
                                let mut seen = if agg_specs.is_empty() {
                                    vec![false; span]
                                } else {
                                    Vec::new()
                                };
                                let fast_grp_nonnull = match pcols[grp_pci] {
                                    Col::Int(g_ints, g_nulls)
                                        if g_nulls.is_empty()
                                            || !g_nulls.iter().any(|&b| b) =>
                                    {
                                        Some(g_ints)
                                    }
                                    _ => None,
                                };
                                if let (Some(g_ints), Some(fplan)) = (
                                    fast_grp_nonnull,
                                    try_compile_flat_agg_plan(&agg_specs, &slot_srcs, &pcols),
                                ) {
                                    let f64s = fplan.f64_cols.as_slice();
                                    let i64s = fplan.i64_cols.as_slice();
                                    let p0_opt = fplan.spec_prog_idx.first().copied().flatten();
                                    for &r_u32 in &sel {
                                        let r_idx = r_u32 as usize;
                                        let k = g_ints.at(r_idx);
                                        if k < lo || k > hi {
                                            return None;
                                        }
                                        let idx = (k - lo) as usize;
                                        let dst = &mut flat[idx];
                                        dst.cnt += 1;
                                        if let Some(ui) = p0_opt {
                                            let v =
                                                fplan.unique_progs[ui].eval_row(f64s, i64s, r_idx);
                                            dst.saw_float = true;
                                            dst.add_f64(v);
                                        }
                                    }
                                } else {
                                    for &r_u32 in &sel {
                                        let r_idx = r_u32 as usize;
                                        for (si_slot, src) in slot_srcs.iter().enumerate() {
                                            if let SlotSource::Probe(pci) = *src {
                                                tuple[si_slot] = read_col_bval(pcols[pci], r_idx);
                                            }
                                        }
                                        let BVal::Int(k) = tuple[match compiled_groups[0] {
                                            JoinExpr::Slot(s) => s,
                                            _ => return None,
                                        }] else {
                                            return None;
                                        };
                                        if k < lo || k > hi {
                                            return None;
                                        }
                                        let idx = (k - lo) as usize;
                                        if agg_specs.is_empty() {
                                            seen[idx] = true;
                                        } else {
                                            let v0 = agg_specs[0]
                                                .arg
                                                .as_ref()
                                                .map_or(BVal::Int(1), |je| je.eval(&tuple));
                                            flat[idx].update(op0, v0);
                                            if matches!(op0, AggOp::Count | AggOp::Sum | AggOp::Avg)
                                                && flat[idx].cnt == 0
                                            {
                                                if seen.is_empty() {
                                                    seen = vec![false; span];
                                                }
                                                seen[idx] = true;
                                            }
                                        }
                                    }
                                }
                                for (idx, st0) in flat.into_iter().enumerate() {
                                    let present = st0.cnt > 0 || (!seen.is_empty() && seen[idx]);
                                    if !present {
                                        continue;
                                    }
                                    let k = lo + idx as i64;
                                    if inner_lo <= inner_hi && k >= inner_lo && k <= inner_hi {
                                        if defer_for_self_sum {
                                            deferred_int
                                                .push((k, [st0, CompactNumAgg::default()]));
                                        } else {
                                            gvals[0] = OwnedVal::Int(k);
                                            if !agg_specs.is_empty() {
                                                avals[0] = st0.finalize(op0);
                                            }
                                            if let Some(ref hc) = having_compiled
                                                && !matches!(
                                                    hc.eval(&gvals, &avals),
                                                    OwnedVal::Bool(true)
                                                )
                                            {
                                                continue;
                                            }
                                            let row: Vec<OwnedVal> = post_selects
                                                .iter()
                                                .map(|pe| pe.eval(&gvals, &avals))
                                                .collect();
                                            out_seg.push(row);
                                        }
                                    } else {
                                        boundary.push((k, [st0, CompactNumAgg::default()]));
                                    }
                                }
                            } else {
                                let mut lmap: FxMap<i64, [CompactNumAgg; 2]> = FxMap::default();
                                for &r_u32 in &sel {
                                    let r_idx = r_u32 as usize;
                                    for (si_slot, src) in slot_srcs.iter().enumerate() {
                                        if let SlotSource::Probe(pci) = *src {
                                            tuple[si_slot] = read_col_bval(pcols[pci], r_idx);
                                        }
                                    }
                                    let BVal::Int(k) = compiled_groups[0].eval(&tuple) else {
                                        return None;
                                    };
                                    let entry = lmap.entry(k).or_default();
                                    if !agg_specs.is_empty() {
                                        let v0 = agg_specs[0]
                                            .arg
                                            .as_ref()
                                            .map_or(BVal::Int(1), |je| je.eval(&tuple));
                                        entry[0].update(op0, v0);
                                    }
                                    if agg_specs.len() == 2 {
                                        let v1 = agg_specs[1]
                                            .arg
                                            .as_ref()
                                            .map_or(BVal::Int(1), |je| je.eval(&tuple));
                                        entry[1].update(op1, v1);
                                    }
                                }
                                for (k, st_arr) in lmap {
                                    if inner_lo <= inner_hi && k >= inner_lo && k <= inner_hi {
                                        if defer_for_self_sum {
                                            deferred_int.push((k, st_arr));
                                        } else {
                                            gvals[0] = OwnedVal::Int(k);
                                            if !agg_specs.is_empty() {
                                                avals[0] = st_arr[0].finalize(op0);
                                            }
                                            if agg_specs.len() == 2 {
                                                avals[1] = st_arr[1].finalize(op1);
                                            }
                                            if let Some(ref hc) = having_compiled
                                                && !matches!(
                                                    hc.eval(&gvals, &avals),
                                                    OwnedVal::Bool(true)
                                                )
                                            {
                                                continue;
                                            }
                                            let row: Vec<OwnedVal> = post_selects
                                                .iter()
                                                .map(|pe| pe.eval(&gvals, &avals))
                                                .collect();
                                            out_seg.push(row);
                                        }
                                    } else {
                                        boundary.push((k, st_arr));
                                    }
                                }
                            }
                            Some((out_seg, deferred_int, boundary))
                        })
                        .collect();

                    let seg_parts = seg_parts?;
                    let mut bmap: FxMap<i64, [CompactNumAgg; 2]> = FxMap::default();
                    let mut total_out: usize = 0;
                    for (sr, _, _) in &seg_parts {
                        total_out += sr.len();
                    }
                    let mut out_owned: Vec<Vec<OwnedVal>> = Vec::with_capacity(total_out + 64);
                    let mut all_deferred: Vec<Vec<(i64, [CompactNumAgg; 2])>> =
                        Vec::with_capacity(if defer_for_self_sum {
                            seg_parts.len()
                        } else {
                            0
                        });
                    for (sr, dvec, bvec) in seg_parts {
                        out_owned.extend(sr);
                        if !dvec.is_empty() {
                            all_deferred.push(dvec);
                        }
                        for (k, st_arr) in bvec {
                            let dst = bmap.entry(k).or_default();
                            if !agg_specs.is_empty() {
                                dst[0].merge(st_arr[0]);
                            }
                            if agg_specs.len() == 2 {
                                dst[1].merge(st_arr[1]);
                            }
                        }
                    }
                    if let Some((sum_ai, cmp_op, scale_f)) = self_sum_threshold {
                        let mut total_agg = CompactNumAgg::default();
                        for dvec in &all_deferred {
                            for &(_, ref st_arr) in dvec {
                                total_agg.merge(st_arr[sum_ai]);
                            }
                        }
                        for st_arr in bmap.values() {
                            total_agg.merge(st_arr[sum_ai]);
                        }
                        if total_agg.cnt > 0 {
                            let mut gvals = vec![OwnedVal::Null; 1];
                            let mut avals = vec![OwnedVal::Null; agg_specs.len()];
                            for dvec in all_deferred {
                                for (k, st_arr) in dvec {
                                    if !check_self_sum(&st_arr, &total_agg, sum_ai, cmp_op, scale_f)
                                    {
                                        continue;
                                    }
                                    gvals[0] = OwnedVal::Int(k);
                                    if !agg_specs.is_empty() {
                                        avals[0] = st_arr[0].finalize(op0);
                                    }
                                    if agg_specs.len() == 2 {
                                        avals[1] = st_arr[1].finalize(op1);
                                    }
                                    let row: Vec<OwnedVal> = post_selects
                                        .iter()
                                        .map(|pe| pe.eval(&gvals, &avals))
                                        .collect();
                                    out_owned.push(row);
                                }
                            }
                            for (k, st_arr) in bmap {
                                if !check_self_sum(&st_arr, &total_agg, sum_ai, cmp_op, scale_f) {
                                    continue;
                                }
                                gvals[0] = OwnedVal::Int(k);
                                if !agg_specs.is_empty() {
                                    avals[0] = st_arr[0].finalize(op0);
                                }
                                if agg_specs.len() == 2 {
                                    avals[1] = st_arr[1].finalize(op1);
                                }
                                let row: Vec<OwnedVal> = post_selects
                                    .iter()
                                    .map(|pe| pe.eval(&gvals, &avals))
                                    .collect();
                                out_owned.push(row);
                            }
                        }
                    } else if !bmap.is_empty() {
                        let mut gvals = vec![OwnedVal::Null; 1];
                        let mut avals = vec![OwnedVal::Null; agg_specs.len()];
                        for (k, st_arr) in bmap {
                            gvals[0] = OwnedVal::Int(k);
                            if !agg_specs.is_empty() {
                                avals[0] = st_arr[0].finalize(op0);
                            }
                            if agg_specs.len() == 2 {
                                avals[1] = st_arr[1].finalize(op1);
                            }
                            if let Some(ref hc) = having_compiled
                                && !matches!(hc.eval(&gvals, &avals), OwnedVal::Bool(true))
                            {
                                continue;
                            }
                            let row: Vec<OwnedVal> = post_selects
                                .iter()
                                .map(|pe| pe.eval(&gvals, &avals))
                                .collect();
                            out_owned.push(row);
                        }
                    }
                    sort_and_slice_owned(&mut out_owned, &order_specs, query.offset, query.limit);
                    let final_rows: Vec<Vec<serde_json::Value>> = out_owned
                        .into_iter()
                        .map(|r| {
                            r.into_iter()
                                .take(visible_cols)
                                .map(|v| v.to_json())
                                .collect()
                        })
                        .collect();
                    return Some((out_names, final_rows));
                }

                // Fast Path A0b: Small-Bounded Integer Domain Flat-Array `GROUP BY` (`Q15` `revenue0` & `Q11` `SF=1.0`: `1..200,000` -> `0` `FxMap`s, `0` 64-shard merges!)
                if branches.is_empty()
                    && let Some((lo_k, hi_k)) =
                        rels[probe_ri].rel.col_nonnull_int_bounds(&probe_col_vec[grp_pci])
                    && hi_k >= lo_k
                    && ((hi_k as i128 - lo_k as i128 + 1) <= 262_144)
                {
                    let span = (hi_k - lo_k + 1) as usize;
                    let any_a0b_err = std::sync::atomic::AtomicBool::new(false);
                    let seg_indices: Vec<usize> = (0..n_probe_segs).collect();
                    let n_workers = rayon::current_num_threads()
                        .clamp(1, 16)
                        .min(n_probe_segs.max(1));
                    let chunk_len = n_probe_segs.div_ceil(n_workers.max(1)).max(1);
                    let mut agg_slots_a0b = Vec::new();
                    for sp in &agg_specs {
                        if let Some(ref je) = sp.arg {
                            let mut sset = HashSet::new();
                            je.collect_slots(&mut sset);
                            for s in sset {
                                if !agg_slots_a0b.contains(&s) {
                                    agg_slots_a0b.push(s);
                                }
                            }
                        }
                    }
                    type A0bPart = (Vec<[CompactNumAgg; 2]>, Vec<bool>);
                    let parts: Vec<A0bPart> = seg_indices
                        .par_chunks(chunk_len)
                        .map(|seg_ch| {
                            let mut flat: Vec<[CompactNumAgg; 2]> = Vec::new();
                            let mut seen: Vec<bool> = Vec::new();
                            for &si in seg_ch {
                                if any_a0b_err.load(std::sync::atomic::Ordering::Relaxed) {
                                    break;
                                }
                                let Some(loaded) = rels[probe_ri].rel.load_filtered_segment(
                                    si,
                                    &probe_col_refs,
                                    &local_filters[probe_ri],
                                ) else {
                                    any_a0b_err.store(true, std::sync::atomic::Ordering::Relaxed);
                                    break;
                                };
                                let Some((seg, sel)) = loaded else {
                                    continue;
                                };
                                if sel.is_empty() {
                                    continue;
                                }
                                let tc = seg.tc();
                                let pcols: Vec<&Col> = probe_col_vec
                                    .iter()
                                    .filter_map(|c| tc.cols.get(c))
                                    .collect();
                                if pcols.len() != probe_col_vec.len() {
                                    any_a0b_err.store(true, std::sync::atomic::Ordering::Relaxed);
                                    break;
                                }
                                let Col::Int(g_ints, g_nulls) = pcols[grp_pci] else {
                                    any_a0b_err.store(true, std::sync::atomic::Ordering::Relaxed);
                                    break;
                                };
                                if !g_nulls.is_empty() && g_nulls.iter().any(|&b| b) {
                                    any_a0b_err.store(true, std::sync::atomic::Ordering::Relaxed);
                                    break;
                                }
                                if flat.is_empty() {
                                    flat.resize(span, [CompactNumAgg::default(); 2]);
                                    seen.resize(span, false);
                                }
                                if let Some(fplan) =
                                    try_compile_flat_agg_plan(&agg_specs, &slot_srcs, &pcols)
                                {
                                    let f64s = fplan.f64_cols.as_slice();
                                    let i64s = fplan.i64_cols.as_slice();
                                    let nu = fplan.unique_progs.len();
                                    for &r_u32 in &sel {
                                        let r_idx = r_u32 as usize;
                                        let k = g_ints.at(r_idx);
                                        if k < lo_k || k > hi_k {
                                            any_a0b_err
                                                .store(true, std::sync::atomic::Ordering::Relaxed);
                                            break;
                                        }
                                        let b = (k - lo_k) as usize;
                                        seen[b] = true;
                                        let mut uvals = [0.0f64; 10];
                                        for ui in 0..nu {
                                            uvals[ui] =
                                                fplan.unique_progs[ui].eval_row(f64s, i64s, r_idx);
                                        }
                                        let dst = &mut flat[b];
                                        for (ai, p_opt) in fplan.spec_prog_idx.iter().enumerate() {
                                            dst[ai].cnt += 1;
                                            if let Some(ui) = *p_opt {
                                                dst[ai].saw_float = true;
                                                dst[ai].add_f64(uvals[ui]);
                                            }
                                        }
                                    }
                                } else {
                                    let mut tuple = vec![BVal::Null; n_slots];
                                    for &r_u32 in &sel {
                                        let r_idx = r_u32 as usize;
                                        let k = g_ints.at(r_idx);
                                        if k < lo_k || k > hi_k {
                                            any_a0b_err
                                                .store(true, std::sync::atomic::Ordering::Relaxed);
                                            break;
                                        }
                                        let b = (k - lo_k) as usize;
                                        seen[b] = true;
                                        for &s_slot in &agg_slots_a0b {
                                            if let SlotSource::Probe(pci) = slot_srcs[s_slot] {
                                                tuple[s_slot] = read_col_bval(pcols[pci], r_idx);
                                            }
                                        }
                                        let dst = &mut flat[b];
                                        if !agg_specs.is_empty() {
                                            let v0 = agg_specs[0]
                                                .arg
                                                .as_ref()
                                                .map_or(BVal::Int(1), |je| je.eval(&tuple));
                                            dst[0].update(op0, v0);
                                        }
                                        if agg_specs.len() == 2 {
                                            let v1 = agg_specs[1]
                                                .arg
                                                .as_ref()
                                                .map_or(BVal::Int(1), |je| je.eval(&tuple));
                                            dst[1].update(op1, v1);
                                        }
                                    }
                                }
                            }
                            (flat, seen)
                        })
                        .collect();

                    if !any_a0b_err.load(std::sync::atomic::Ordering::Relaxed) {
                        let mut merged_flat = vec![[CompactNumAgg::default(); 2]; span];
                        let mut merged_seen = vec![false; span];
                        for (p_flat, p_seen) in parts {
                            if p_flat.is_empty() {
                                continue;
                            }
                            for idx in 0..span {
                                if p_seen[idx] {
                                    merged_seen[idx] = true;
                                    if !agg_specs.is_empty() {
                                        merged_flat[idx][0].merge(p_flat[idx][0]);
                                    }
                                    if agg_specs.len() == 2 {
                                        merged_flat[idx][1].merge(p_flat[idx][1]);
                                    }
                                }
                            }
                        }
                        let a0b_total_agg = self_sum_threshold.map(|(sum_ai, _, _)| {
                            let mut tot = CompactNumAgg::default();
                            for (idx, &is_seen) in merged_seen.iter().enumerate() {
                                if is_seen {
                                    tot.merge(merged_flat[idx][sum_ai]);
                                }
                            }
                            tot
                        });
                        let mut out_owned: Vec<Vec<OwnedVal>> = Vec::new();
                        let mut gvals = vec![OwnedVal::Null; 1];
                        let mut avals = vec![OwnedVal::Null; agg_specs.len()];
                        for (idx, is_seen) in merged_seen.into_iter().enumerate() {
                            if !is_seen {
                                continue;
                            }
                            if let (Some((sum_ai, cmp_op, scale_f)), Some(tot_agg)) =
                                (self_sum_threshold, &a0b_total_agg)
                                && !check_self_sum(
                                    &merged_flat[idx],
                                    tot_agg,
                                    sum_ai,
                                    cmp_op,
                                    scale_f,
                                )
                            {
                                continue;
                            }
                            gvals[0] = OwnedVal::Int(lo_k + idx as i64);
                            if !agg_specs.is_empty() {
                                avals[0] = merged_flat[idx][0].finalize(op0);
                            }
                            if agg_specs.len() == 2 {
                                avals[1] = merged_flat[idx][1].finalize(op1);
                            }
                            if let Some(ref hc) = having_compiled
                                && !matches!(hc.eval(&gvals, &avals), OwnedVal::Bool(true))
                            {
                                continue;
                            }
                            let row: Vec<OwnedVal> = post_selects
                                .iter()
                                .map(|pe| pe.eval(&gvals, &avals))
                                .collect();
                            out_owned.push(row);
                        }
                        sort_and_slice_owned(&mut out_owned, &order_specs, query.offset, query.limit);
                        let final_rows: Vec<Vec<serde_json::Value>> = out_owned
                            .into_iter()
                            .map(|r| {
                                r.into_iter()
                                    .take(visible_cols)
                                    .map(|v| v.to_json())
                                    .collect()
                            })
                            .collect();
                        return Some((out_names, final_rows));
                    }
                }

                // Fast Path A1: 64-shard worker-folded `CompactNumAgg` single-`i64` `GROUP BY` (with or without `branches`, covering `Q11`!)
                let any_err = std::sync::atomic::AtomicBool::new(false);
                let mut worker_shards: Vec<Vec<FxMap<Option<i64>, [CompactNumAgg; 2]>>> = (0
                    ..n_probe_segs)
                    .into_par_iter()
                    .fold(
                        || {
                            (0..RADIX_SHARDS)
                                .map(|_| FxMap::<Option<i64>, [CompactNumAgg; 2]>::default())
                                .collect::<Vec<_>>()
                        },
                        |mut shards: Vec<FxMap<Option<i64>, [CompactNumAgg; 2]>>, si| {
                            if any_err.load(std::sync::atomic::Ordering::Relaxed) {
                                return shards;
                            }
                            let Some(loaded) = rels[probe_ri].rel.load_filtered_segment(
                                si,
                                &probe_col_refs,
                                &local_filters[probe_ri],
                            ) else {
                                any_err.store(true, std::sync::atomic::Ordering::Relaxed);
                                return shards;
                            };
                            let Some((seg, sel)) = loaded else {
                                return shards;
                            };
                            let tc = seg.tc();
                            let pcols: Vec<&Col> = probe_col_vec
                                .iter()
                                .filter_map(|c| tc.cols.get(c))
                                .collect();
                            if pcols.len() != probe_col_vec.len() {
                                any_err.store(true, std::sync::atomic::Ordering::Relaxed);
                                return shards;
                            }
                            let mut chosen_b = vec![0usize; branches.len()];
                            let mut tuple = vec![BVal::Null; n_slots];
                            for &r_u32 in &sel {
                                probe_row_recursive(
                                    0,
                                    r_u32 as usize,
                                    &pcols,
                                    &branches,
                                    &branch_probe_key_idxs,
                                    &slot_srcs,
                                    &compiled_residuals,
                                    &mut chosen_b,
                                    &mut tuple,
                                    &mut |tup| {
                                        let gk = match compiled_groups[0].eval(tup) {
                                            BVal::Int(k) => Some(k),
                                            BVal::Null => None,
                                            _ => {
                                                any_err.store(
                                                    true,
                                                    std::sync::atomic::Ordering::Relaxed,
                                                );
                                                return;
                                            }
                                        };
                                        let sh = match gk {
                                            Some(k) => {
                                                (((k as u64).wrapping_mul(0x517cc1b727220a95))
                                                    >> 58)
                                                    as usize
                                            }
                                            None => 0,
                                        };
                                        let accs = shards[sh].entry(gk).or_default();
                                        if !agg_specs.is_empty() {
                                            let v0 = agg_specs[0]
                                                .arg
                                                .as_ref()
                                                .map_or(BVal::Int(1), |je| je.eval(tup));
                                            accs[0].update(op0, v0);
                                        }
                                        if agg_specs.len() == 2 {
                                            let v1 = agg_specs[1]
                                                .arg
                                                .as_ref()
                                                .map_or(BVal::Int(1), |je| je.eval(tup));
                                            accs[1].update(op1, v1);
                                        }
                                    },
                                );
                            }
                            shards
                        },
                    )
                    .collect();
                if any_err.load(std::sync::atomic::Ordering::Relaxed) {
                    return None;
                }
                let mut by_shard: Vec<Vec<FxMap<Option<i64>, [CompactNumAgg; 2]>>> = (0
                    ..RADIX_SHARDS)
                    .map(|_| Vec::with_capacity(worker_shards.len()))
                    .collect();
                for wvec in &mut worker_shards {
                    for (sh, m) in wvec.iter_mut().enumerate() {
                        by_shard[sh].push(std::mem::take(m));
                    }
                }
                drop(worker_shards);

                let merged_shards: Vec<FxMap<Option<i64>, [CompactNumAgg; 2]>> = by_shard
                    .into_par_iter()
                    .map(|mut part_maps| {
                        let mut merged: FxMap<Option<i64>, [CompactNumAgg; 2]> =
                            part_maps.pop().unwrap_or_default();
                        for pm in part_maps {
                            for (gk, part) in pm {
                                let dst = merged.entry(gk).or_default();
                                if !agg_specs.is_empty() {
                                    dst[0].merge(part[0]);
                                }
                                if agg_specs.len() == 2 {
                                    dst[1].merge(part[1]);
                                }
                            }
                        }
                        merged
                    })
                    .collect();

                let a1_total_agg = self_sum_threshold.map(|(sum_ai, _, _)| {
                    let mut tot = CompactNumAgg::default();
                    for m in &merged_shards {
                        for st_arr in m.values() {
                            tot.merge(st_arr[sum_ai]);
                        }
                    }
                    tot
                });

                let shard_rows: Vec<Vec<Vec<OwnedVal>>> = merged_shards
                    .into_par_iter()
                    .map(|merged| {
                        let mut out_sh: Vec<Vec<OwnedVal>> = Vec::new();
                        let mut gvals = vec![OwnedVal::Null; 1];
                        let mut avals = vec![OwnedVal::Null; agg_specs.len()];
                        for (gk, st_arr) in merged {
                            if let (Some((sum_ai, cmp_op, scale_f)), Some(tot_agg)) =
                                (self_sum_threshold, &a1_total_agg)
                                && !check_self_sum(&st_arr, tot_agg, sum_ai, cmp_op, scale_f)
                            {
                                continue;
                            }
                            gvals[0] = gk.map_or(OwnedVal::Null, OwnedVal::Int);
                            if !agg_specs.is_empty() {
                                avals[0] = st_arr[0].finalize(op0);
                            }
                            if agg_specs.len() == 2 {
                                avals[1] = st_arr[1].finalize(op1);
                            }
                            if let Some(ref hc) = having_compiled
                                && !matches!(hc.eval(&gvals, &avals), OwnedVal::Bool(true))
                            {
                                continue;
                            }
                            let row: Vec<OwnedVal> = post_selects
                                .iter()
                                .map(|pe| pe.eval(&gvals, &avals))
                                .collect();
                            out_sh.push(row);
                        }
                        out_sh
                    })
                    .collect();

                let total_out: usize = shard_rows.iter().map(Vec::len).sum();
                let mut out_owned: Vec<Vec<OwnedVal>> = Vec::with_capacity(total_out);
                for sr in shard_rows {
                    out_owned.extend(sr);
                }
                sort_and_slice_owned(&mut out_owned, &order_specs, query.offset, query.limit);
                let final_rows: Vec<Vec<serde_json::Value>> = out_owned
                    .into_iter()
                    .map(|r| {
                        r.into_iter()
                            .take(visible_cols)
                            .map(|v| v.to_json())
                            .collect()
                    })
                    .collect();
                return Some((out_names, final_rows));
            }
            if self_sum_threshold.is_some() {
                return None;
            }

            // Fast Path A2: Low-Cardinality Dictionary Flat-Table `GROUP BY` (`Q01`: 60M rows, 2 char dict cols, 8 numeric aggs -> 0 `Arc<str>` allocations & 0 hashing!)
            let text_grp_pcis: Option<Vec<usize>> = if branches.is_empty()
                && compiled_residuals.is_empty()
                && (1..=2).contains(&compiled_groups.len())
                && agg_specs.len() <= 10
                && !agg_specs
                    .iter()
                    .any(|s| matches!(s.op, AggOp::CountDistinctInt | AggOp::Min | AggOp::Max))
            {
                let mut pcis = Vec::with_capacity(compiled_groups.len());
                let mut ok = true;
                for ge in &compiled_groups {
                    if let JoinExpr::Slot(gs) = *ge
                        && let SlotSource::Probe(pci) = slot_srcs[gs]
                        && !rels[probe_ri].rel.col_is_int(&probe_col_vec[pci])
                    {
                        pcis.push(pci);
                    } else {
                        ok = false;
                        break;
                    }
                }
                ok.then_some(pcis)
            } else {
                None
            };

            if let Some(ref tg_pcis) = text_grp_pcis {
                type DictGrpKey = (Option<Arc<str>>, Option<Arc<str>>);
                let n_aggs = agg_specs.len();
                let mut agg_slots_vec = Vec::new();
                {
                    let mut aset = HashSet::new();
                    for sp in &agg_specs {
                        if let Some(ref je) = sp.arg {
                            je.collect_slots(&mut aset);
                        }
                    }
                    agg_slots_vec.extend(aset);
                }
                let seg_parts: Option<Vec<Vec<(DictGrpKey, [CompactNumAgg; 10])>>> = (0
                    ..n_probe_segs)
                    .into_par_iter()
                    .map(|si| {
                        let Some((seg, sel)) = rels[probe_ri].rel.load_filtered_segment(
                            si,
                            &probe_col_refs,
                            &local_filters[probe_ri],
                        )?
                        else {
                            return Some(Vec::new());
                        };
                        let tc = seg.tc();
                        let pcols: Vec<&Col> = probe_col_vec
                            .iter()
                            .filter_map(|c| tc.cols.get(c))
                            .collect();
                        if pcols.len() != probe_col_vec.len() {
                            return None;
                        }
                        let Col::Text(codes0, dict0) = pcols[tg_pcis[0]] else {
                            return None;
                        };
                        let opt_c1 = if tg_pcis.len() == 2 {
                            let Col::Text(codes1, dict1) = pcols[tg_pcis[1]] else {
                                return None;
                            };
                            Some((codes1, dict1))
                        } else {
                            None
                        };
                        let d0_len = dict0.len();
                        let d1_len = opt_c1.map_or(0, |(_, d1)| d1.len());
                        let mut tuple = vec![BVal::Null; n_slots];

                        if d0_len <= 128 && d1_len <= 128 {
                            let rad1 = d1_len + 1;
                            let n_buckets = (d0_len + 1) * rad1;
                            if let Some(fplan) =
                                try_compile_flat_agg_plan(&agg_specs, &slot_srcs, &pcols)
                            {
                                let nu = fplan.unique_progs.len();
                                let mut b_sums = vec![[0.0f64; 10]; n_buckets];
                                let mut b_cnts = vec![0u64; n_buckets];
                                let f64s = fplan.f64_cols.as_slice();
                                let i64s = fplan.i64_cols.as_slice();
                                if let Some((codes1, _)) = opt_c1 {
                                    for &r_u32 in &sel {
                                        let r_idx = r_u32 as usize;
                                        let c0 = codes0[r_idx];
                                        let i0 = if c0 == NULL_TEXT_CODE {
                                            d0_len
                                        } else {
                                            (c0 as usize).min(d0_len)
                                        };
                                        let c1 = codes1[r_idx];
                                        let i1 = if c1 == NULL_TEXT_CODE {
                                            d1_len
                                        } else {
                                            (c1 as usize).min(d1_len)
                                        };
                                        let b = i0 * rad1 + i1;
                                        b_cnts[b] += 1;
                                        let bs = &mut b_sums[b];
                                        for ui in 0..nu {
                                            bs[ui] +=
                                                fplan.unique_progs[ui].eval_row(f64s, i64s, r_idx);
                                        }
                                    }
                                } else {
                                    for &r_u32 in &sel {
                                        let r_idx = r_u32 as usize;
                                        let c0 = codes0[r_idx];
                                        let b = if c0 == NULL_TEXT_CODE {
                                            d0_len
                                        } else {
                                            (c0 as usize).min(d0_len)
                                        };
                                        b_cnts[b] += 1;
                                        let bs = &mut b_sums[b];
                                        for ui in 0..nu {
                                            bs[ui] +=
                                                fplan.unique_progs[ui].eval_row(f64s, i64s, r_idx);
                                        }
                                    }
                                }
                                let mut out_v = Vec::new();
                                for (b, &cnt) in b_cnts.iter().enumerate() {
                                    if cnt == 0 {
                                        continue;
                                    }
                                    let i0 = b / rad1;
                                    let i1 = b % rad1;
                                    let k0 = (i0 < d0_len).then(|| dict0[i0].clone());
                                    let k1 = opt_c1
                                        .and_then(|(_, d1)| (i1 < d1_len).then(|| d1[i1].clone()));
                                    let mut accs = [CompactNumAgg::default(); 10];
                                    for (ai, p_opt) in fplan.spec_prog_idx.iter().enumerate() {
                                        accs[ai].cnt = cnt;
                                        if let Some(ui) = *p_opt {
                                            accs[ai].saw_float = true;
                                            accs[ai].add_f64(b_sums[b][ui]);
                                        }
                                    }
                                    out_v.push(((k0, k1), accs));
                                }
                                return Some(out_v);
                            }

                            let mut flat = vec![[CompactNumAgg::default(); 10]; n_buckets];
                            let mut used = vec![false; n_buckets];

                            for &r_u32 in &sel {
                                let r_idx = r_u32 as usize;
                                let c0 = codes0[r_idx];
                                let i0 = if c0 == NULL_TEXT_CODE {
                                    d0_len
                                } else {
                                    (c0 as usize).min(d0_len)
                                };
                                let i1 = if let Some((codes1, _)) = opt_c1 {
                                    let c1 = codes1[r_idx];
                                    if c1 == NULL_TEXT_CODE {
                                        d1_len
                                    } else {
                                        (c1 as usize).min(d1_len)
                                    }
                                } else {
                                    0
                                };
                                let b = i0 * rad1 + i1;
                                used[b] = true;
                                for &si_slot in &agg_slots_vec {
                                    if let SlotSource::Probe(pci) = slot_srcs[si_slot] {
                                        tuple[si_slot] = read_col_bval(pcols[pci], r_idx);
                                    }
                                }
                                let accs = &mut flat[b];
                                for (ai, spec) in agg_specs.iter().enumerate() {
                                    let v = spec
                                        .arg
                                        .as_ref()
                                        .map_or(BVal::Int(1), |je| je.eval(&tuple));
                                    accs[ai].update(spec.op, v);
                                }
                            }
                            let mut out_v = Vec::new();
                            for (b, is_used) in used.into_iter().enumerate() {
                                if !is_used {
                                    continue;
                                }
                                let i0 = b / rad1;
                                let i1 = b % rad1;
                                let k0 = (i0 < d0_len).then(|| dict0[i0].clone());
                                let k1 = opt_c1
                                    .and_then(|(_, d1)| (i1 < d1_len).then(|| d1[i1].clone()));
                                out_v.push(((k0, k1), flat[b]));
                            }
                            Some(out_v)
                        } else {
                            let mut fmap: FxMap<DictGrpKey, [CompactNumAgg; 10]> = FxMap::default();
                            for &r_u32 in &sel {
                                let r_idx = r_u32 as usize;
                                let c0 = codes0[r_idx];
                                let k0 = (c0 != NULL_TEXT_CODE)
                                    .then(|| dict0.get(c0 as usize).cloned())
                                    .flatten();
                                let k1 = opt_c1.and_then(|(codes1, dict1)| {
                                    let c1 = codes1[r_idx];
                                    (c1 != NULL_TEXT_CODE)
                                        .then(|| dict1.get(c1 as usize).cloned())
                                        .flatten()
                                });
                                for &si_slot in &agg_slots_vec {
                                    if let SlotSource::Probe(pci) = slot_srcs[si_slot] {
                                        tuple[si_slot] = read_col_bval(pcols[pci], r_idx);
                                    }
                                }
                                let accs = fmap.entry((k0, k1)).or_default();
                                for (ai, spec) in agg_specs.iter().enumerate() {
                                    let v = spec
                                        .arg
                                        .as_ref()
                                        .map_or(BVal::Int(1), |je| je.eval(&tuple));
                                    accs[ai].update(spec.op, v);
                                }
                            }
                            Some(fmap.into_iter().collect())
                        }
                    })
                    .collect();

                if let Some(parts) = seg_parts {
                    let mut merged: FxMap<DictGrpKey, [CompactNumAgg; 10]> = FxMap::default();
                    for seg_v in parts {
                        for (gk, part) in seg_v {
                            let dst = merged.entry(gk).or_default();
                            for ai in 0..n_aggs {
                                dst[ai].merge(part[ai]);
                            }
                        }
                    }
                    let mut out_owned: Vec<Vec<OwnedVal>> = Vec::with_capacity(merged.len());
                    let mut gvals = vec![OwnedVal::Null; compiled_groups.len()];
                    let mut avals = vec![OwnedVal::Null; n_aggs];
                    for ((k0, k1), st_arr) in merged {
                        gvals[0] = k0.map_or(OwnedVal::Null, OwnedVal::Str);
                        if compiled_groups.len() == 2 {
                            gvals[1] = k1.map_or(OwnedVal::Null, OwnedVal::Str);
                        }
                        for (ai, spec) in agg_specs.iter().enumerate() {
                            avals[ai] = st_arr[ai].finalize(spec.op);
                        }
                        if let Some(ref hc) = having_compiled
                            && !matches!(hc.eval(&gvals, &avals), OwnedVal::Bool(true))
                        {
                            continue;
                        }
                        let row: Vec<OwnedVal> = post_selects
                            .iter()
                            .map(|pe| pe.eval(&gvals, &avals))
                            .collect();
                        out_owned.push(row);
                    }
                    sort_and_slice_owned(&mut out_owned, &order_specs, query.offset, query.limit);
                    let final_rows: Vec<Vec<serde_json::Value>> = out_owned
                        .into_iter()
                        .map(|r| {
                            r.into_iter()
                                .take(visible_cols)
                                .map(|v| v.to_json())
                                .collect()
                        })
                        .collect();
                    return Some((out_names, final_rows));
                }
            }

            // Fast Path B: Branch-Row-Indexed `u32` Pre-Aggregation (`Q03`, `Q10`: pre-aggregate by `b_row: u32` during `probe_ri` scan!)
            // Also redirects a `Probe` group-by key equal to `Branch(0)`'s join key (`l_orderkey = o_orderkey` in `Q03`) to `Branch(0)`!
            let mut grp_slots_set = HashSet::new();
            for ge in &compiled_groups {
                ge.collect_slots(&mut grp_slots_set);
            }
            let grp_branch_map: Option<Vec<(usize, usize)>> = if branches.len() == 1
                && compiled_residuals.is_empty()
                && !grp_slots_set.is_empty()
            {
                let mut pairs = Vec::with_capacity(grp_slots_set.len());
                let mut all_ok = true;
                for &si in &grp_slots_set {
                    match slot_srcs[si] {
                        SlotSource::Branch(0, ci) => pairs.push((si, ci)),
                        SlotSource::Probe(pci)
                            if branches[0].probe_key_cols.len() == 1
                                && probe_col_vec[pci]
                                    .eq_ignore_ascii_case(&branches[0].probe_key_cols[0]) =>
                        {
                            let (b_root_ri, ref b_attach) = root_attachments[0];
                            if let Some((_, root_col)) = b_attach.first()
                                && let Some(ci) = branches[0].cols.iter().position(|cc| {
                                    cc.id.0 == b_root_ri && cc.id.1.eq_ignore_ascii_case(root_col)
                                })
                            {
                                pairs.push((si, ci));
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                        _ => {
                            all_ok = false;
                            break;
                        }
                    }
                }
                all_ok.then_some(pairs)
            } else {
                None
            };

            if let Some(ref grp_slot_cis) = grp_branch_map {
                // Fast Path B0: Direct Unique-Branch-Row Flat Atomic Accumulator + Threshold Top-K (`Q03`!)
                // When `branches[0]` is `1:1` unique on its 1-key join column AND a `GROUP BY` slot is that
                // join key (`l_orderkey` or `o_orderkey`), `b_row` (`0..n_b`) is ALREADY `1:1` with groups!
                // Eliminates `100%` of `FxMap`s, 64-shard repartitions, `BorrowKeyElem`s, and `99.99%` of `OwnedVal`s!
                let b0_is_unique_1 = branches[0].probe_key_cols.len() == 1
                    && matches!(
                        branches[0].lookup,
                        BranchLookup::DenseUnique1 { .. }
                            | BranchLookup::PackedU32Unique1 { .. }
                            | BranchLookup::HashUnique1(_)
                    );
                let grp_has_b0_unique_key = b0_is_unique_1 && {
                    let (b_root_ri, ref b_attach) = root_attachments[0];
                    b_attach.first().is_some_and(|(p_kcol, r_kcol)| {
                        compiled_groups.iter().any(|ge| {
                            if let JoinExpr::Slot(si) = *ge {
                                match slot_srcs[si] {
                                    SlotSource::Probe(pci) => {
                                        probe_col_vec[pci].eq_ignore_ascii_case(p_kcol)
                                    }
                                    SlotSource::Branch(0, ci) => {
                                        branches[0].cols[ci].id.0 == b_root_ri
                                            && branches[0].cols[ci].id.1.eq_ignore_ascii_case(r_kcol)
                                    }
                                    _ => false,
                                }
                            } else {
                                false
                            }
                        })
                    })
                };

                if grp_has_b0_unique_key
                    && branches[0].num_rows <= 8_000_000
                    && agg_specs.len() == 1
                    && matches!(
                        agg_specs[0].op,
                        AggOp::CountStar | AggOp::Count | AggOp::Sum | AggOp::Avg
                    )
                {
                    let n_b = branches[0].num_rows;
                    let atomic_cnts: Vec<std::sync::atomic::AtomicU32> = (0..n_b)
                        .into_par_iter()
                        .map(|_| std::sync::atomic::AtomicU32::new(0))
                        .collect();
                    let need_sum_arr = matches!(agg_specs[0].op, AggOp::Sum | AggOp::Avg);
                    let atomic_sums: Vec<std::sync::atomic::AtomicU64> = if need_sum_arr {
                        (0..n_b)
                            .into_par_iter()
                            .map(|_| std::sync::atomic::AtomicU64::new(0.0f64.to_bits()))
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let saw_float_any = std::sync::atomic::AtomicBool::new(false);
                    let any_b0_err = std::sync::atomic::AtomicBool::new(false);
                    let b0_key_pci = branch_probe_key_idxs[0][0];

                    #[inline(always)]
                    fn atomic_add_f64(slot: &std::sync::atomic::AtomicU64, delta: f64) {
                        let mut cur = slot.load(std::sync::atomic::Ordering::Relaxed);
                        loop {
                            let next = (f64::from_bits(cur) + delta).to_bits();
                            match slot.compare_exchange_weak(
                                cur,
                                next,
                                std::sync::atomic::Ordering::Relaxed,
                                std::sync::atomic::Ordering::Relaxed,
                            ) {
                                Ok(_) => break,
                                Err(actual) => cur = actual,
                            }
                        }
                    }

                    let mut b0_agg_slots_vec: Vec<usize> = Vec::new();
                    if let Some(ref je) = agg_specs[0].arg {
                        let mut aset = HashSet::new();
                        je.collect_slots(&mut aset);
                        b0_agg_slots_vec.extend(aset);
                        b0_agg_slots_vec.sort_unstable();
                    }

                    (0..n_probe_segs).into_par_iter().for_each(|si| {
                        if any_b0_err.load(std::sync::atomic::Ordering::Relaxed) {
                            return;
                        }
                        let Some(loaded) = rels[probe_ri].rel.load_filtered_segment(
                            si,
                            &probe_col_refs,
                            &local_filters[probe_ri],
                        ) else {
                            any_b0_err.store(true, std::sync::atomic::Ordering::Relaxed);
                            return;
                        };
                        let Some((seg, sel)) = loaded else {
                            return;
                        };
                        if sel.is_empty() {
                            return;
                        }
                        let tc = seg.tc();
                        let pcols: Vec<&Col> = probe_col_vec
                            .iter()
                            .filter_map(|c| tc.cols.get(c))
                            .collect();
                        if pcols.len() != probe_col_vec.len() {
                            any_b0_err.store(true, std::sync::atomic::Ordering::Relaxed);
                            return;
                        }
                        let Col::Int(k_ints, k_nulls) = pcols[b0_key_pci] else {
                            any_b0_err.store(true, std::sync::atomic::Ordering::Relaxed);
                            return;
                        };
                        let flat_aggs =
                            try_compile_join_flat_aggs(&agg_specs, &slot_srcs, &pcols, &branches);
                        if let Some(ref fplan) = flat_aggs {
                            if let Some(Some(p0)) = fplan.progs.first()
                                && (p0.has_float || matches!(agg_specs[0].op, AggOp::Avg))
                            {
                                saw_float_any.store(true, std::sync::atomic::Ordering::Relaxed);
                            }
                            // Coalesce consecutive rows sharing the same `b_row` (clustered `l_orderkey` in `lineitem`!)
                            let mut run_brow: u32 = u32::MAX;
                            let mut run_cnt: u32 = 0;
                            let mut run_sum: f64 = 0.0;
                            let k_no_null = k_nulls.is_empty();
                            for &r_u32 in &sel {
                                let r_idx = r_u32 as usize;
                                if !k_no_null && k_nulls[r_idx] {
                                    continue;
                                }
                                let Some(b_row) = branches[0].probe_single_1(k_ints.at(r_idx))
                                else {
                                    continue;
                                };
                                let v = match &fplan.progs[0] {
                                    Some(p0) => {
                                        let chosen = [b_row as usize];
                                        fplan.eval_prog(p0, r_idx, &chosen)
                                    }
                                    None => 0.0,
                                };
                                if b_row == run_brow {
                                    run_cnt += 1;
                                    run_sum += v;
                                } else {
                                    if run_cnt > 0 {
                                        let dst = run_brow as usize;
                                        atomic_cnts[dst].fetch_add(
                                            run_cnt,
                                            std::sync::atomic::Ordering::Relaxed,
                                        );
                                        if need_sum_arr {
                                            atomic_add_f64(&atomic_sums[dst], run_sum);
                                        }
                                    }
                                    run_brow = b_row;
                                    run_cnt = 1;
                                    run_sum = v;
                                }
                            }
                            if run_cnt > 0 {
                                let dst = run_brow as usize;
                                atomic_cnts[dst]
                                    .fetch_add(run_cnt, std::sync::atomic::Ordering::Relaxed);
                                if need_sum_arr {
                                    atomic_add_f64(&atomic_sums[dst], run_sum);
                                }
                            }
                            return;
                        }

                        let mut tuple = vec![BVal::Null; n_slots];
                        let mut seg_saw_float = false;
                        for &r_u32 in &sel {
                            let r_idx = r_u32 as usize;
                            if !k_nulls.is_empty() && k_nulls[r_idx] {
                                continue;
                            }
                            let Some(b_row) = branches[0].probe_single_1(k_ints.at(r_idx)) else {
                                continue;
                            };
                            let chosen = [b_row as usize];
                            for &si_slot in &b0_agg_slots_vec {
                                tuple[si_slot] =
                                    slot_srcs[si_slot].read_val(r_idx, &pcols, &branches, &chosen);
                            }
                            let v = agg_specs[0]
                                .arg
                                .as_ref()
                                .map_or(BVal::Int(1), |je| je.eval(&tuple));
                            match (agg_specs[0].op, v) {
                                (AggOp::CountStar, _) => {
                                    atomic_cnts[b_row as usize]
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                }
                                (AggOp::Count, x) => {
                                    if !matches!(x, BVal::Null) {
                                        atomic_cnts[b_row as usize]
                                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    }
                                }
                                (AggOp::Sum | AggOp::Avg, BVal::Int(iv)) => {
                                    atomic_cnts[b_row as usize]
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    atomic_add_f64(&atomic_sums[b_row as usize], iv as f64);
                                }
                                (AggOp::Sum | AggOp::Avg, BVal::Float(fv)) => {
                                    seg_saw_float = true;
                                    atomic_cnts[b_row as usize]
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    atomic_add_f64(&atomic_sums[b_row as usize], fv);
                                }
                                _ => {}
                            }
                        }
                        if seg_saw_float || matches!(agg_specs[0].op, AggOp::Avg) {
                            saw_float_any.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                    });

                    if !any_b0_err.load(std::sync::atomic::Ordering::Relaxed) {
                        let is_float_agg = saw_float_any.load(std::sync::atomic::Ordering::Relaxed)
                            || matches!(agg_specs[0].op, AggOp::Avg);
                        let top_k_lim: Option<usize> = query
                            .limit
                            .map(|lim| query.offset.unwrap_or(0).saturating_add(lim))
                            .filter(|&k_lim| k_lim > 0 && k_lim <= 4096 && !order_specs.is_empty());
                        let primary_agg0_order: Option<bool> = top_k_lim.and_then(|_| {
                            if having_compiled.is_none()
                                && let Some(&(col0, desc0, _)) = order_specs.first()
                                && matches!(post_selects[col0], PostAggExpr::Agg(0))
                            {
                                Some(desc0)
                            } else {
                                None
                            }
                        });

                        const B0_ROW_CHUNK: usize = 32_768;
                        let n_chunks = n_b.div_ceil(B0_ROW_CHUNK);
                        let chunk_rows: Vec<Vec<Vec<OwnedVal>>> = (0..n_chunks)
                            .into_par_iter()
                            .map(|chi| {
                                let start_r = chi * B0_ROW_CHUNK;
                                let end_r = (start_r + B0_ROW_CHUNK).min(n_b);
                                let mut tuple = vec![BVal::Null; n_slots];
                                let mut gvals = vec![OwnedVal::Null; compiled_groups.len()];
                                let mut avals = vec![OwnedVal::Null; 1];
                                let mut out_ch: Vec<Vec<OwnedVal>> = Vec::new();
                                let mut worst_val: Option<f64> = None;

                                for br in start_r..end_r {
                                    let cnt =
                                        atomic_cnts[br].load(std::sync::atomic::Ordering::Relaxed);
                                    if cnt == 0 {
                                        continue;
                                    }
                                    let raw_num = match agg_specs[0].op {
                                        AggOp::CountStar | AggOp::Count => cnt as f64,
                                        AggOp::Sum => f64::from_bits(
                                            atomic_sums[br]
                                                .load(std::sync::atomic::Ordering::Relaxed),
                                        ),
                                        AggOp::Avg => {
                                            f64::from_bits(
                                                atomic_sums[br]
                                                    .load(std::sync::atomic::Ordering::Relaxed),
                                            ) / (cnt as f64)
                                        }
                                        _ => unreachable!(),
                                    };
                                    // Fast 1-register Top-K bound filter BEFORE reading `o_orderdate` or allocating `OwnedVal`s!
                                    if let (Some(keep_k), Some(desc0), Some(w_val)) =
                                        (top_k_lim, primary_agg0_order, worst_val)
                                        && out_ch.len() >= keep_k
                                    {
                                        if (desc0 && raw_num < w_val) || (!desc0 && raw_num > w_val)
                                        {
                                            continue;
                                        }
                                    }

                                    avals[0] = match agg_specs[0].op {
                                        AggOp::CountStar | AggOp::Count => {
                                            OwnedVal::Int(cnt as i64)
                                        }
                                        AggOp::Sum if !is_float_agg => {
                                            OwnedVal::Int(raw_num.round() as i64)
                                        }
                                        _ => OwnedVal::Float(raw_num),
                                    };
                                    for &(si_slot, ci) in grp_slot_cis {
                                        tuple[si_slot] =
                                            read_col_bval(&branches[0].cols[ci].data, br);
                                    }
                                    for (gi, ge) in compiled_groups.iter().enumerate() {
                                        gvals[gi] = ge.eval(&tuple).to_owned_val();
                                    }
                                    if let Some(ref hc) = having_compiled
                                        && !matches!(hc.eval(&gvals, &avals), OwnedVal::Bool(true))
                                    {
                                        continue;
                                    }
                                    let row: Vec<OwnedVal> = post_selects
                                        .iter()
                                        .map(|pe| pe.eval(&gvals, &avals))
                                        .collect();
                                    out_ch.push(row);

                                    if let Some(keep_k) = top_k_lim
                                        && out_ch.len() >= keep_k.saturating_mul(2).max(32)
                                    {
                                        sort_and_slice_owned(
                                            &mut out_ch,
                                            &order_specs,
                                            None,
                                            Some(keep_k),
                                        );
                                        if primary_agg0_order.is_some()
                                            && let Some(last_r) = out_ch.last()
                                        {
                                            let col0 = order_specs[0].0;
                                            worst_val = match &last_r[col0] {
                                                OwnedVal::Float(f) => Some(*f),
                                                OwnedVal::Int(i) => Some(*i as f64),
                                                _ => None,
                                            };
                                        }
                                    }
                                }
                                if let Some(keep_k) = top_k_lim
                                    && out_ch.len() > keep_k
                                {
                                    sort_and_slice_owned(
                                        &mut out_ch,
                                        &order_specs,
                                        None,
                                        Some(keep_k),
                                    );
                                }
                                out_ch
                            })
                            .collect();

                        let total_out: usize = chunk_rows.iter().map(Vec::len).sum();
                        let mut out_owned: Vec<Vec<OwnedVal>> = Vec::with_capacity(total_out);
                        for ch_v in chunk_rows {
                            out_owned.extend(ch_v);
                        }
                        sort_and_slice_owned(
                            &mut out_owned,
                            &order_specs,
                            query.offset,
                            query.limit,
                        );
                        let final_rows: Vec<Vec<serde_json::Value>> = out_owned
                            .into_iter()
                            .map(|r| {
                                r.into_iter()
                                    .take(visible_cols)
                                    .map(|v| v.to_json())
                                    .collect()
                            })
                            .collect();
                        return Some((out_names, final_rows));
                    }
                }

                // Fast Path B-CD: Branch-Pre-Grouped Parallel `u64` / `(u32, i64)` Sort-Dedup `COUNT(DISTINCT int_col)` (`Q16`!):
                // Eliminates `500,000+` per-worker per-`b_row` `FxHashSet<i64>` heap allocations & 64-shard merges!
                if b0_is_unique_1
                    && branches[0].num_rows <= 4_000_000
                    && having_compiled.is_none()
                    && agg_specs.len() == 1
                    && agg_specs[0].op == AggOp::CountDistinctInt
                    && let Some(JoinExpr::Slot(dist_slot)) = agg_specs[0].arg.as_ref()
                    && let SlotSource::Probe(dist_pci) = slot_srcs[*dist_slot]
                    && rels[probe_ri].rel.col_is_int(&probe_col_vec[dist_pci])
                {
                    let n_b = branches[0].num_rows;
                    let mut b_row_to_gid: Vec<u32> = Vec::with_capacity(n_b);
                    let mut group_rep_brow: Vec<usize> = Vec::new();

                    // Zero-hash dense radix pre-grouping when all `compiled_groups` are pure `Branch(0, ci)`
                    // Text dictionary or small non-negative integer columns (`25 * 150 * 50 = 187,500` in `Q16`!)
                    enum BcdAxis<'a> {
                        TextDict { codes: &'a [u32], radix: usize },
                        SmallInt {
                            ints: &'a Ints,
                            nulls: &'a [bool],
                            lo: i64,
                            radix: usize,
                        },
                    }
                    let mut bcd_axes: Vec<BcdAxis<'_>> = Vec::with_capacity(compiled_groups.len());
                    let mut total_radix = 1usize;
                    let mut bcd_axes_ok = !compiled_groups.is_empty();
                    for ge in &compiled_groups {
                        if !bcd_axes_ok {
                            break;
                        }
                        let JoinExpr::Slot(gs) = *ge else {
                            bcd_axes_ok = false;
                            break;
                        };
                        let SlotSource::Branch(0, ci) = slot_srcs[gs] else {
                            bcd_axes_ok = false;
                            break;
                        };
                        match &branches[0].cols[ci].data {
                            Col::Text(codes, dict) if dict.len() < 4096 => {
                                let rad = dict.len() + 1;
                                if let Some(nt) = total_radix.checked_mul(rad)
                                    && nt <= 1_048_576
                                {
                                    total_radix = nt;
                                    bcd_axes.push(BcdAxis::TextDict {
                                        codes: codes.as_slice(),
                                        radix: rad,
                                    });
                                } else {
                                    bcd_axes_ok = false;
                                }
                            }
                            Col::Int(ints, nulls) => {
                                let mut lo = i64::MAX;
                                let mut hi = i64::MIN;
                                let no_n = nulls.is_empty();
                                for r in 0..n_b {
                                    if no_n || !nulls[r] {
                                        let v = ints.at(r);
                                        if v < lo {
                                            lo = v;
                                        }
                                        if v > hi {
                                            hi = v;
                                        }
                                    }
                                }
                                let span = if lo <= hi {
                                    lo.abs_diff(hi)
                                } else {
                                    0
                                };
                                if span < 4096 {
                                    let rad = (span as usize) + 2;
                                    if let Some(nt) = total_radix.checked_mul(rad)
                                    && nt <= 1_048_576
                                    {
                                        total_radix = nt;
                                        bcd_axes.push(BcdAxis::SmallInt {
                                            ints,
                                            nulls: nulls.as_slice(),
                                            lo: if lo <= hi { lo } else { 0 },
                                            radix: rad,
                                        });
                                    } else {
                                        bcd_axes_ok = false;
                                    }
                                } else {
                                    bcd_axes_ok = false;
                                }
                            }
                            _ => {
                                bcd_axes_ok = false;
                            }
                        }
                    }

                    if bcd_axes_ok {
                        let mut dense_gid = vec![u32::MAX; total_radix];
                        for br in 0..n_b {
                            let mut idx = 0usize;
                            for ax in &bcd_axes {
                                match *ax {
                                    BcdAxis::TextDict { codes, radix } => {
                                        let c = codes[br];
                                        let code_u = if (c as usize) >= radix - 1 {
                                            radix - 1
                                        } else {
                                            c as usize
                                        };
                                        idx = idx * radix + code_u;
                                    }
                                    BcdAxis::SmallInt {
                                        ints,
                                        nulls,
                                        lo,
                                        radix,
                                    } => {
                                        let code_u = if !nulls.is_empty() && nulls[br] {
                                            radix - 1
                                        } else {
                                            (ints.at(br) - lo) as usize
                                        };
                                        idx = idx * radix + code_u;
                                    }
                                }
                            }
                            let g_cached = dense_gid[idx];
                            let gid = if g_cached != u32::MAX {
                                g_cached
                            } else {
                                let id = group_rep_brow.len() as u32;
                                group_rep_brow.push(br);
                                dense_gid[idx] = id;
                                id
                            };
                            b_row_to_gid.push(gid);
                        }
                    } else {
                        let mut gmap_pre: FxMap<Vec<BorrowKeyElem<'_>>, u32> =
                            FxMap::with_capacity_and_hasher(n_b.min(65_536), Default::default());
                        let mut pre_tuple = vec![BVal::Null; n_slots];
                        let mut key_buf: Vec<BorrowKeyElem<'_>> =
                            Vec::with_capacity(compiled_groups.len());
                        for br in 0..n_b {
                            for &(si_slot, ci) in grp_slot_cis {
                                pre_tuple[si_slot] = read_col_bval(&branches[0].cols[ci].data, br);
                            }
                            key_buf.clear();
                            for ge in &compiled_groups {
                                key_buf.push(BorrowKeyElem::from_bval(ge.eval(&pre_tuple)));
                            }
                            let gid = if let Some(&id) = gmap_pre.get(&key_buf) {
                                id
                            } else {
                                let id = group_rep_brow.len() as u32;
                                group_rep_brow.push(br);
                                gmap_pre.insert(key_buf.clone(), id);
                                id
                            };
                            b_row_to_gid.push(gid);
                        }
                    }
                    let n_groups = group_rep_brow.len();
                    let saw_group: Vec<std::sync::atomic::AtomicBool> = (0..n_groups)
                        .map(|_| std::sync::atomic::AtomicBool::new(false))
                        .collect();
                    let b0_key_pci = branch_probe_key_idxs[0][0];
                    let use_packed_u64 = rels[probe_ri]
                        .rel
                        .col_nonnull_int_bounds(&probe_col_vec[dist_pci])
                        .is_some_and(|(lo, hi)| lo >= 0 && hi <= u32::MAX as i64);

                    if use_packed_u64 {
                        const BCD_SHARDS: usize = 64;
                        let seg_sharded: Option<Vec<[Vec<u64>; BCD_SHARDS]>> = (0..n_probe_segs)
                            .into_par_iter()
                            .map(|si| {
                                let empty_shards = || std::array::from_fn(|_| Vec::new());
                                let Some((seg, sel)) = rels[probe_ri].rel.load_filtered_segment(
                                    si,
                                    &probe_col_refs,
                                    &local_filters[probe_ri],
                                )?
                                else {
                                    return Some(empty_shards());
                                };
                                if sel.is_empty() {
                                    return Some(empty_shards());
                                };
                                let tc = seg.tc();
                                let pcols: Vec<&Col> = probe_col_vec
                                    .iter()
                                    .filter_map(|c| tc.cols.get(c))
                                    .collect();
                                if pcols.len() != probe_col_vec.len() {
                                    return None;
                                }
                                let (Col::Int(k_ints, k_nulls), Col::Int(d_ints, d_nulls)) =
                                    (pcols[b0_key_pci], pcols[dist_pci])
                                else {
                                    return None;
                                };
                                let cap_per = (sel.len() / BCD_SHARDS).max(4);
                                let mut out_s: [Vec<u64>; BCD_SHARDS] =
                                    std::array::from_fn(|_| Vec::with_capacity(cap_per));
                                let k_no_null = k_nulls.is_empty();
                                let d_no_null = d_nulls.is_empty();
                                for &r_u32 in &sel {
                                    let r_idx = r_u32 as usize;
                                    if !k_no_null && k_nulls[r_idx] {
                                        continue;
                                    }
                                    let Some(b_row) = branches[0].probe_single_1(k_ints.at(r_idx))
                                    else {
                                        continue;
                                    };
                                    let gid = b_row_to_gid[b_row as usize];
                                    if !d_no_null && d_nulls[r_idx] {
                                        saw_group[gid as usize]
                                            .store(true, std::sync::atomic::Ordering::Relaxed);
                                        continue;
                                    }
                                    let dv = d_ints.at(r_idx);
                                    if dv < 0 || dv > u32::MAX as i64 {
                                        return None;
                                    }
                                    let sh = (gid as usize) & (BCD_SHARDS - 1);
                                    out_s[sh].push(((gid as u64) << 32) | (dv as u32 as u64));
                                }
                                Some(out_s)
                            })
                            .collect();

                        if let Some(parts_sharded) = seg_sharded {
                            let shard_pairs: Vec<Vec<(usize, i64)>> = (0..BCD_SHARDS)
                                .into_par_iter()
                                .map(|sh| {
                                    let total_sh: usize =
                                        parts_sharded.iter().map(|arr| arr[sh].len()).sum();
                                    if total_sh == 0 {
                                        return Vec::new();
                                    }
                                    let mut buf: Vec<u64> = Vec::with_capacity(total_sh);
                                    for arr in &parts_sharded {
                                        buf.extend_from_slice(&arr[sh]);
                                    }
                                    buf.sort_unstable();
                                    let mut local_counts: Vec<(usize, i64)> = Vec::new();
                                    let mut prev = u64::MAX;
                                    let mut cur_gid = usize::MAX;
                                    let mut cur_cnt = 0i64;
                                    for (idx_p, &packed) in buf.iter().enumerate() {
                                        if idx_p == 0 || packed != prev {
                                            prev = packed;
                                            let gid = (packed >> 32) as usize;
                                            if gid == cur_gid {
                                                cur_cnt += 1;
                                            } else {
                                                if cur_gid != usize::MAX {
                                                    local_counts.push((cur_gid, cur_cnt));
                                                }
                                                cur_gid = gid;
                                                cur_cnt = 1;
                                            }
                                        }
                                    }
                                    if cur_gid != usize::MAX {
                                        local_counts.push((cur_gid, cur_cnt));
                                    }
                                    local_counts
                                })
                                .collect();
                            drop(parts_sharded);
                            let mut d_counts = vec![0i64; n_groups];
                            for sp in shard_pairs {
                                for (gid, cnt) in sp {
                                    d_counts[gid] = cnt;
                                }
                            }
                            let mut out_owned: Vec<Vec<OwnedVal>> = Vec::with_capacity(n_groups);
                            let mut gvals = vec![OwnedVal::Null; compiled_groups.len()];
                            let mut avals = vec![OwnedVal::Null; 1];
                            let mut tup_out = vec![BVal::Null; n_slots];
                            for (gid, &cnt) in d_counts.iter().enumerate() {
                                if cnt == 0
                                    && !saw_group[gid].load(std::sync::atomic::Ordering::Relaxed)
                                {
                                    continue;
                                }
                                let rep_br = group_rep_brow[gid];
                                for &(si_slot, ci) in grp_slot_cis {
                                    tup_out[si_slot] =
                                        read_col_bval(&branches[0].cols[ci].data, rep_br);
                                }
                                for (gi, ge) in compiled_groups.iter().enumerate() {
                                    gvals[gi] = ge.eval(&tup_out).to_owned_val();
                                }
                                avals[0] = OwnedVal::Int(cnt);
                                let row: Vec<OwnedVal> = post_selects
                                    .iter()
                                    .map(|pe| pe.eval(&gvals, &avals))
                                    .collect();
                                out_owned.push(row);
                            }
                            sort_and_slice_owned(
                                &mut out_owned,
                                &order_specs,
                                query.offset,
                                query.limit,
                            );
                            let final_rows: Vec<Vec<serde_json::Value>> = out_owned
                                .into_iter()
                                .map(|r| {
                                    r.into_iter()
                                        .take(visible_cols)
                                        .map(|v| v.to_json())
                                        .collect()
                                })
                                .collect();
                            return Some((out_names, final_rows));
                        }
                    }
                }

                const B_SHARDS: usize = 64;
                let mut agg_slots_set = HashSet::new();
                for sp in &agg_specs {
                    if let Some(ref je) = sp.arg {
                        je.collect_slots(&mut agg_slots_set);
                    }
                }
                let agg_slots: Vec<usize> = agg_slots_set.into_iter().collect();

                // 1. Worker-folded 64-shard `b_row` pre-aggregation during `probe_ri` scan
                let any_b_err = std::sync::atomic::AtomicBool::new(false);
                let mut worker_bmaps: Vec<Vec<FxMap<u32, Vec<AggState>>>> = (0..n_probe_segs)
                    .into_par_iter()
                    .fold(
                        || {
                            (0..B_SHARDS)
                                .map(|_| FxMap::<u32, Vec<AggState>>::default())
                                .collect::<Vec<_>>()
                        },
                        |mut bshards: Vec<FxMap<u32, Vec<AggState>>>, si| {
                            if any_b_err.load(std::sync::atomic::Ordering::Relaxed) {
                                return bshards;
                            }
                            let Some(loaded) = rels[probe_ri].rel.load_filtered_segment(
                                si,
                                &probe_col_refs,
                                &local_filters[probe_ri],
                            ) else {
                                any_b_err.store(true, std::sync::atomic::Ordering::Relaxed);
                                return bshards;
                            };
                            let Some((seg, sel)) = loaded else {
                                return bshards;
                            };
                            let tc = seg.tc();
                            let pcols: Vec<&Col> = probe_col_vec
                                .iter()
                                .filter_map(|c| tc.cols.get(c))
                                .collect();
                            if pcols.len() != probe_col_vec.len() {
                                any_b_err.store(true, std::sync::atomic::Ordering::Relaxed);
                                return bshards;
                            }
                            let mut chosen_b = [0usize; 1];
                            let mut tuple = vec![BVal::Null; n_slots];

                            for &r_u32 in &sel {
                                let r_idx = r_u32 as usize;
                                probe_row_recursive_sparse(
                                    0,
                                    r_idx,
                                    &pcols,
                                    &branches,
                                    &branch_probe_key_idxs,
                                    &slot_srcs,
                                    &agg_slots,
                                    &mut chosen_b,
                                    &mut tuple,
                                    &mut |cb, tup| {
                                        let b_row = cb[0] as u32;
                                        let sh = (((b_row as u64)
                                            .wrapping_mul(0x9E37_79B9_7F4A_7C15))
                                            >> 58)
                                            as usize;
                                        if let Some(accs) = bshards[sh].get_mut(&b_row) {
                                            for (ai, spec) in agg_specs.iter().enumerate() {
                                                let v = spec
                                                    .arg
                                                    .as_ref()
                                                    .map_or(BVal::Int(1), |je| je.eval(tup));
                                                accs[ai].update(spec.op, v);
                                            }
                                        } else {
                                            let mut accs: Vec<AggState> = agg_specs
                                                .iter()
                                                .map(|s| AggState::new(s.op))
                                                .collect();
                                            for (ai, spec) in agg_specs.iter().enumerate() {
                                                let v = spec
                                                    .arg
                                                    .as_ref()
                                                    .map_or(BVal::Int(1), |je| je.eval(tup));
                                                accs[ai].update(spec.op, v);
                                            }
                                            bshards[sh].insert(b_row, accs);
                                        }
                                    },
                                );
                            }
                            bshards
                        },
                    )
                    .collect();
                if any_b_err.load(std::sync::atomic::Ordering::Relaxed) {
                    return None;
                }

                // 2. Parallel 64-shard `b_row` merge + re-partition by `compiled_groups[0]` hash!
                let mut b_by_shard: Vec<Vec<FxMap<u32, Vec<AggState>>>> = (0..B_SHARDS)
                    .map(|_| Vec::with_capacity(worker_bmaps.len()))
                    .collect();
                for wv in &mut worker_bmaps {
                    for (sh, m) in wv.iter_mut().enumerate() {
                        b_by_shard[sh].push(std::mem::take(m));
                    }
                }
                drop(worker_bmaps);

                let g_repart: Vec<Vec<Vec<(u32, Vec<AggState>)>>> = b_by_shard
                    .into_par_iter()
                    .map(|mut parts| {
                        use std::hash::{Hash, Hasher};
                        let mut merged_b: FxMap<u32, Vec<AggState>> =
                            parts.pop().unwrap_or_default();
                        for pm in parts {
                            for (b_row, saccs) in pm {
                                if let Some(dst) = merged_b.get_mut(&b_row) {
                                    for (ai, part) in saccs.into_iter().enumerate() {
                                        dst[ai].merge(agg_specs[ai].op, part);
                                    }
                                } else {
                                    merged_b.insert(b_row, saccs);
                                }
                            }
                        }
                        let mut buckets: Vec<Vec<(u32, Vec<AggState>)>> =
                            (0..B_SHARDS).map(|_| Vec::new()).collect();
                        let mut tuple = vec![BVal::Null; n_slots];
                        for (b_row, baccs) in merged_b {
                            let br = b_row as usize;
                            for &(si_slot, ci) in grp_slot_cis {
                                tuple[si_slot] = read_col_bval(&branches[0].cols[ci].data, br);
                            }
                            let g0 = BorrowKeyElem::from_bval(compiled_groups[0].eval(&tuple));
                            let mut hasher = rustc_hash::FxHasher::default();
                            g0.hash(&mut hasher);
                            let gsh = ((hasher.finish().wrapping_mul(0x517c_c1b7_2722_0a95)) >> 58)
                                as usize;
                            buckets[gsh].push((b_row, baccs));
                        }
                        buckets
                    })
                    .collect();

                let mut g_by_shard: Vec<Vec<(u32, Vec<AggState>)>> =
                    (0..B_SHARDS).map(|_| Vec::new()).collect();
                for mut bvecs in g_repart {
                    for (gsh, chunk) in bvecs.iter_mut().enumerate() {
                        g_by_shard[gsh].append(chunk);
                    }
                }

                // 3. Parallel 64-shard zero-String-allocation grouping (`BorrowKeyElem<'b>`)
                //    + per-shard Top-K selection BEFORE `Arc<str>` allocation when `ORDER BY` is on aggregates (`Q10`)!
                let order_is_agg_only = !order_specs.is_empty()
                    && order_specs
                        .iter()
                        .all(|&(col_idx, _, _)| !post_agg_uses_any_group(&post_selects[col_idx]));
                let shard_top_k: Option<usize> = query
                    .limit
                    .map(|lim| query.offset.unwrap_or(0).saturating_add(lim))
                    .filter(|&k_lim| k_lim > 0 && k_lim <= 4096 && !order_specs.is_empty());

                let shard_outputs: Vec<Vec<Vec<OwnedVal>>> = g_by_shard
                    .into_par_iter()
                    .map(|items| {
                        let mut gmap: FxMap<Vec<BorrowKeyElem<'_>>, (u32, Vec<AggState>)> =
                            FxMap::with_capacity_and_hasher(items.len(), Default::default());
                        let mut tuple = vec![BVal::Null; n_slots];
                        let mut key_buf: Vec<BorrowKeyElem<'_>> =
                            Vec::with_capacity(compiled_groups.len());

                        for (b_row, baccs) in items {
                            let br = b_row as usize;
                            for &(si_slot, ci) in grp_slot_cis {
                                tuple[si_slot] = read_col_bval(&branches[0].cols[ci].data, br);
                            }
                            key_buf.clear();
                            for ge in &compiled_groups {
                                key_buf.push(BorrowKeyElem::from_bval(ge.eval(&tuple)));
                            }
                            if let Some((_, dst)) = gmap.get_mut(&key_buf) {
                                for (ai, part) in baccs.into_iter().enumerate() {
                                    dst[ai].merge(agg_specs[ai].op, part);
                                }
                            } else {
                                gmap.insert(key_buf.clone(), (b_row, baccs));
                            }
                        }

                        if order_is_agg_only
                            && having_compiled.is_none()
                            && let Some(keep_k) = shard_top_k
                            && gmap.len() > keep_k
                        {
                            // Deferred String Materialization (`Q10`): evaluate ONLY aggregate sort columns,
                            // select top `keep_k` per shard, and allocate `Arc<str>` ONLY for those `keep_k` winners!
                            let dummy_gvals = vec![OwnedVal::Null; compiled_groups.len()];
                            let mut cands: Vec<(
                                Vec<BorrowKeyElem<'_>>,
                                Vec<OwnedVal>,
                                Vec<OwnedVal>,
                            )> = Vec::with_capacity(gmap.len());
                            for (bk, (_, st_vec)) in gmap {
                                let avals: Vec<OwnedVal> = st_vec
                                    .iter()
                                    .enumerate()
                                    .map(|(ai, st)| st.finalize(agg_specs[ai].op))
                                    .collect();
                                let sort_keys: Vec<OwnedVal> = order_specs
                                    .iter()
                                    .map(|&(ci, _, _)| post_selects[ci].eval(&dummy_gvals, &avals))
                                    .collect();
                                cands.push((bk, avals, sort_keys));
                            }
                            let cmp_cand =
                                |a: &(Vec<BorrowKeyElem<'_>>, Vec<OwnedVal>, Vec<OwnedVal>),
                                 b: &(Vec<BorrowKeyElem<'_>>, Vec<OwnedVal>, Vec<OwnedVal>)|
                                 -> Ordering {
                                    for (oi, &(_, desc, nulls_first)) in
                                        order_specs.iter().enumerate()
                                    {
                                        let av = &a.2[oi];
                                        let bv = &b.2[oi];
                                        let a_null = matches!(av, OwnedVal::Null);
                                        let b_null = matches!(bv, OwnedVal::Null);
                                        if a_null || b_null {
                                            if a_null && b_null {
                                                continue;
                                            }
                                            let nf = nulls_first.unwrap_or(desc);
                                            return if a_null {
                                                if nf {
                                                    Ordering::Less
                                                } else {
                                                    Ordering::Greater
                                                }
                                            } else if nf {
                                                Ordering::Greater
                                            } else {
                                                Ordering::Less
                                            };
                                        }
                                        let ord = cmp_owned_vals(av, bv);
                                        if ord != Ordering::Equal {
                                            return if desc { ord.reverse() } else { ord };
                                        }
                                    }
                                    Ordering::Equal
                                };
                            cands.select_nth_unstable_by(keep_k - 1, cmp_cand);
                            cands.truncate(keep_k);
                            let mut out_sh = Vec::with_capacity(cands.len());
                            for (bk, avals, _) in cands {
                                let gvals: Vec<OwnedVal> =
                                    bk.into_iter().map(BorrowKeyElem::to_owned_val).collect();
                                let row: Vec<OwnedVal> = post_selects
                                    .iter()
                                    .map(|pe| pe.eval(&gvals, &avals))
                                    .collect();
                                out_sh.push(row);
                            }
                            return out_sh;
                        }

                        let mut out_sh = Vec::with_capacity(gmap.len());
                        for (bk, (_, st_vec)) in gmap {
                            let gvals: Vec<OwnedVal> =
                                bk.into_iter().map(BorrowKeyElem::to_owned_val).collect();
                            let avals: Vec<OwnedVal> = st_vec
                                .iter()
                                .enumerate()
                                .map(|(ai, st)| st.finalize(agg_specs[ai].op))
                                .collect();
                            if let Some(ref hc) = having_compiled
                                && !matches!(hc.eval(&gvals, &avals), OwnedVal::Bool(true))
                            {
                                continue;
                            }
                            let row: Vec<OwnedVal> = post_selects
                                .iter()
                                .map(|pe| pe.eval(&gvals, &avals))
                                .collect();
                            out_sh.push(row);
                        }
                        if let Some(keep_k) = shard_top_k
                            && out_sh.len() > keep_k
                        {
                            sort_and_slice_owned(&mut out_sh, &order_specs, None, Some(keep_k));
                        }
                        out_sh
                    })
                    .collect();

                let total_out: usize = shard_outputs.iter().map(Vec::len).sum();
                let mut out_owned: Vec<Vec<OwnedVal>> = Vec::with_capacity(total_out);
                for sh_vec in shard_outputs {
                    out_owned.extend(sh_vec);
                }
                sort_and_slice_owned(&mut out_owned, &order_specs, query.offset, query.limit);
                let final_rows: Vec<Vec<serde_json::Value>> = out_owned
                    .into_iter()
                    .map(|r| {
                        r.into_iter()
                            .take(visible_cols)
                            .map(|v| v.to_json())
                            .collect()
                    })
                    .collect();
                return Some((out_names, final_rows));
            }

            // Parallel 64-shard worker-folded general grouped aggregate (`Q04, Q05, Q07, Q08, Q09, Q12, Q16, Q21, Q22`)
            const GEN_SHARDS: usize = 64;
            let any_gen_err = std::sync::atomic::AtomicBool::new(false);
            let mut gen_by_shard: Vec<Vec<FxMap<Vec<GKeyElem>, Vec<AggState>>>> =
                (0..GEN_SHARDS).map(|_| Vec::new()).collect();
            if compiled_groups.len() <= 4 {
                #[derive(Clone, Copy, PartialEq, Eq, Hash)]
                enum InternedGVal {
                    Unused,
                    Null,
                    Bool(bool),
                    Int(i64),
                    FloatBits(u64),
                    StrId(u32),
                }
                let all_branches_unique = branches.iter().all(|b| {
                    matches!(
                        b.lookup,
                        BranchLookup::DenseUnique1 { .. }
                            | BranchLookup::PackedU32Unique1 { .. }
                            | BranchLookup::HashUnique1(_)
                            | BranchLookup::PackedU32Unique2 { .. }
                            | BranchLookup::HashUnique2(_)
                    )
                });
                let mut residual_slots_vec: Vec<usize> = Vec::new();
                let mut grp_only_slots_vec: Vec<usize> = Vec::new();
                let mut full_post_res_slots_vec: Vec<usize> = Vec::new();
                {
                    let mut rset = HashSet::new();
                    for rj in &compiled_residuals {
                        rj.collect_slots(&mut rset);
                    }
                    residual_slots_vec.extend(rset.iter().copied());
                    residual_slots_vec.sort_unstable();

                    let mut gset = HashSet::new();
                    for ge in &compiled_groups {
                        ge.collect_slots(&mut gset);
                    }
                    for &gs in &gset {
                        if !rset.contains(&gs) {
                            grp_only_slots_vec.push(gs);
                        }
                    }
                    grp_only_slots_vec.sort_unstable();

                    let mut aset = gset;
                    for sp in &agg_specs {
                        if let Some(ref je) = sp.arg {
                            je.collect_slots(&mut aset);
                        }
                    }
                    for &aslot in &aset {
                        if !rset.contains(&aslot) {
                            full_post_res_slots_vec.push(aslot);
                        }
                    }
                    full_post_res_slots_vec.sort_unstable();
                }

                // Small-Domain L1/L2 Flat-Array Join `GROUP BY` (`Q04`, `Q05`, `Q07`, `Q08`, `Q09`, `Q12`):
                // Pre-evaluates branch dictionary/year expressions ONCE (`~2,400` dates instead of `60M` rows!)
                // and indexes directly into a flat `[CompactNumAgg; 4]` array (`0` `FxMap` probes, `0` string hashes!).
                if all_branches_unique
                    && !compiled_groups.is_empty()
                    && compiled_groups.len() <= 4
                    && !agg_specs.is_empty()
                    && agg_specs.len() <= 4
                    && agg_specs.iter().all(|s| {
                        matches!(
                            s.op,
                            AggOp::CountStar | AggOp::Count | AggOp::Sum | AggOp::Avg
                        )
                    })
                {
                    enum SmallJoinAxis<'b> {
                        BranchTextDict {
                            bi: usize,
                            codes: &'b [u32],
                            null_bucket: usize,
                            domain: Vec<OwnedVal>,
                        },
                        BranchDictMapped {
                            bi: usize,
                            codes: &'b [u32],
                            code_to_bucket: Vec<u16>,
                            null_bucket: usize,
                            domain: Vec<OwnedVal>,
                        },
                        ProbeExtractYear {
                            pci: usize,
                            domain: Vec<OwnedVal>,
                        },
                        ProbeSmallText {
                            pci: usize,
                            val_to_bucket: FxMap<Arc<str>, u16>,
                            null_bucket: usize,
                            domain: Vec<OwnedVal>,
                        },
                    }
                    impl SmallJoinAxis<'_> {
                        #[inline]
                        fn radix(&self) -> usize {
                            match self {
                                Self::BranchTextDict { domain, .. }
                                | Self::BranchDictMapped { domain, .. }
                                | Self::ProbeExtractYear { domain, .. }
                                | Self::ProbeSmallText { domain, .. } => domain.len(),
                            }
                        }
                        #[inline]
                        fn domain_val(&self, idx: usize) -> OwnedVal {
                            match self {
                                Self::BranchTextDict { domain, .. }
                                | Self::BranchDictMapped { domain, .. }
                                | Self::ProbeExtractYear { domain, .. }
                                | Self::ProbeSmallText { domain, .. } => domain[idx].clone(),
                            }
                        }
                    }

                    let mut axes: Vec<SmallJoinAxis<'_>> =
                        Vec::with_capacity(compiled_groups.len());
                    let mut total_buckets = 1usize;
                    let mut axes_ok = true;
                    for ge in &compiled_groups {
                        let axis_opt: Option<SmallJoinAxis<'_>> = match ge {
                            JoinExpr::Slot(s) => match slot_srcs[*s] {
                                SlotSource::Branch(bi, ci) => match &branches[bi].cols[ci].data {
                                    Col::Text(codes, dict) if dict.len() <= 250 => {
                                        let mut dom: Vec<OwnedVal> =
                                            dict.iter().cloned().map(OwnedVal::Str).collect();
                                        let nb = dom.len();
                                        dom.push(OwnedVal::Null);
                                        Some(SmallJoinAxis::BranchTextDict {
                                            bi,
                                            codes: codes.as_slice(),
                                            null_bucket: nb,
                                            domain: dom,
                                        })
                                    }
                                    _ => None,
                                },
                                SlotSource::Probe(pci) if n_probe_segs > 0 => {
                                    let pcol_ref = [probe_col_vec[pci].as_str()];
                                    rels[probe_ri]
                                        .rel
                                        .load_segment(0, &pcol_ref)
                                        .and_then(|seg0| {
                                            let Col::Text(_, dict0) =
                                                seg0.tc().cols.get(&probe_col_vec[pci])?
                                            else {
                                                return None;
                                            };
                                            if dict0.is_empty() || dict0.len() > 64 {
                                                return None;
                                            }
                                            let mut vmap: FxMap<Arc<str>, u16> = FxMap::default();
                                            let mut dom: Vec<OwnedVal> =
                                                Vec::with_capacity(dict0.len() + 1);
                                            for s_arc in dict0 {
                                                if !vmap.contains_key(s_arc) {
                                                    let id = dom.len() as u16;
                                                    vmap.insert(s_arc.clone(), id);
                                                    dom.push(OwnedVal::Str(s_arc.clone()));
                                                }
                                            }
                                            let nb = dom.len();
                                            dom.push(OwnedVal::Null);
                                            Some(SmallJoinAxis::ProbeSmallText {
                                                pci,
                                                val_to_bucket: vmap,
                                                null_bucket: nb,
                                                domain: dom,
                                            })
                                        })
                                }
                                _ => None,
                            },
                            JoinExpr::ExtractYear(inner)
                                if matches!(
                                    inner.as_ref(),
                                    JoinExpr::Slot(s)
                                        if matches!(slot_srcs[*s], SlotSource::Probe(_))
                                ) =>
                            {
                                let JoinExpr::Slot(s) = inner.as_ref() else {
                                    unreachable!()
                                };
                                let SlotSource::Probe(pci) = slot_srcs[*s] else {
                                    unreachable!()
                                };
                                // Fixed deterministic year domain `1970..=2035` (66 years + Null = 67 buckets)
                                let mut dom: Vec<OwnedVal> =
                                    (1970i64..=2035i64).map(OwnedVal::Int).collect();
                                dom.push(OwnedVal::Null);
                                Some(SmallJoinAxis::ProbeExtractYear { pci, domain: dom })
                            }
                            other => {
                                let mut gs = HashSet::new();
                                other.collect_slots(&mut gs);
                                if gs.len() == 1
                                    && let Some(&only_s) = gs.iter().next()
                                    && let SlotSource::Branch(bi, ci) = slot_srcs[only_s]
                                    && let Col::Text(codes, dict) = &branches[bi].cols[ci].data
                                    && dict.len() <= 8192
                                {
                                    let mut tmp_tup = vec![BVal::Null; n_slots];
                                    let mut dom: Vec<OwnedVal> = Vec::new();
                                    let mut key_to_b: FxMap<GKeyElem, u16> = FxMap::default();
                                    let mut c2b: Vec<u16> = Vec::with_capacity(dict.len());
                                    for d_str in dict {
                                        tmp_tup[only_s] = BVal::Str(d_str.as_ref());
                                        let ev = other.eval(&tmp_tup);
                                        let gke = GKeyElem::from_bval(ev);
                                        let bid = if let Some(&id) = key_to_b.get(&gke) {
                                            id
                                        } else {
                                            let id = dom.len() as u16;
                                            key_to_b.insert(gke.clone(), id);
                                            dom.push(gke.to_owned_val());
                                            id
                                        };
                                        c2b.push(bid);
                                    }
                                    tmp_tup[only_s] = BVal::Null;
                                    let null_gke = GKeyElem::from_bval(other.eval(&tmp_tup));
                                    let nb = if let Some(&id) = key_to_b.get(&null_gke) {
                                        id as usize
                                    } else {
                                        let id = dom.len();
                                        dom.push(null_gke.to_owned_val());
                                        id
                                    };
                                    (dom.len() <= 250).then_some(SmallJoinAxis::BranchDictMapped {
                                        bi,
                                        codes: codes.as_slice(),
                                        code_to_bucket: c2b,
                                        null_bucket: nb,
                                        domain: dom,
                                    })
                                } else {
                                    None
                                }
                            }
                        };
                        let Some(ax) = axis_opt else {
                            axes_ok = false;
                            break;
                        };
                        total_buckets = total_buckets.saturating_mul(ax.radix());
                        if total_buckets == 0 || total_buckets > 65_536 {
                            axes_ok = false;
                            break;
                        }
                        axes.push(ax);
                    }

                    if axes_ok {
                        let mut agg_only_slots_vec: Vec<usize> = Vec::new();
                        {
                            let mut rset = HashSet::new();
                            for rj in &compiled_residuals {
                                rj.collect_slots(&mut rset);
                            }
                            let mut aset = HashSet::new();
                            for sp in &agg_specs {
                                if let Some(ref je) = sp.arg {
                                    je.collect_slots(&mut aset);
                                }
                            }
                            for s in aset {
                                if !rset.contains(&s) {
                                    agg_only_slots_vec.push(s);
                                }
                            }
                            agg_only_slots_vec.sort_unstable();
                        }

                        let fast_branch_residuals = if !compiled_residuals.is_empty() {
                            try_compile_fast_branch_residuals(
                                &compiled_residuals,
                                &slot_srcs,
                                &branches,
                            )
                        } else {
                            Some(Vec::new())
                        };

                        let any_flat_err = std::sync::atomic::AtomicBool::new(false);
                        type FlatWorkerPart = (Vec<[CompactNumAgg; 4]>, Vec<bool>);
                        let probe_seg_indices: Vec<usize> = (0..n_probe_segs).collect();
                        let max_flat_w = if total_buckets <= 2048 {
                            32
                        } else if total_buckets <= 16_384 {
                            16
                        } else {
                            8
                        };
                        let n_flat_workers = rayon::current_num_threads()
                            .clamp(1, max_flat_w)
                            .min(n_probe_segs.max(1));
                        let target_morsels = if total_buckets <= 1024 {
                            (n_flat_workers * 2).min(n_probe_segs.max(1))
                        } else {
                            n_flat_workers
                        };
                        let flat_chunk_len = n_probe_segs.div_ceil(target_morsels.max(1)).max(1);
                        let flat_parts: Vec<FlatWorkerPart> = probe_seg_indices
                            .par_chunks(flat_chunk_len)
                            .map(|seg_chunk| {
                                let mut wpart: FlatWorkerPart = (Vec::new(), Vec::new());
                                for &si in seg_chunk {
                                    if any_flat_err.load(std::sync::atomic::Ordering::Relaxed) {
                                        break;
                                    }
                                    let Some(loaded) = rels[probe_ri].rel.load_filtered_segment(
                                        si,
                                        &probe_col_refs,
                                        &local_filters[probe_ri],
                                    ) else {
                                        any_flat_err
                                            .store(true, std::sync::atomic::Ordering::Relaxed);
                                        break;
                                    };
                                    let Some((seg, sel)) = loaded else {
                                        continue;
                                    };
                                    if sel.is_empty() {
                                        continue;
                                    }
                                    let tc = seg.tc();
                                    let pcols: Vec<&Col> = probe_col_vec
                                        .iter()
                                        .filter_map(|c| tc.cols.get(c))
                                        .collect();
                                    if pcols.len() != probe_col_vec.len() {
                                        any_flat_err
                                            .store(true, std::sync::atomic::Ordering::Relaxed);
                                        break;
                                    }

                                    // Build per-segment probe code maps (`~250` dates / `<= 64` dict strings -> `< 2 µs`!)
                                    let mut seg_probe_maps: [Option<(&[u32], Vec<u16>, usize)>; 4] =
                                        [None, None, None, None];
                                    let mut map_ok = true;
                                    for (ai_ax, ax) in axes.iter().enumerate() {
                                        match ax {
                                            SmallJoinAxis::ProbeExtractYear { pci, .. } => {
                                                let Col::Text(codes, dict) = pcols[*pci] else {
                                                    map_ok = false;
                                                    break;
                                                };
                                                let mut map_v = Vec::with_capacity(dict.len());
                                                for ds in dict {
                                                    let Some((yr, _, _)) =
                                                        parse_iso_ymd_fast(ds.as_ref())
                                                    else {
                                                        map_ok = false;
                                                        break;
                                                    };
                                                    if !(1970..=2035).contains(&yr) {
                                                        map_ok = false;
                                                        break;
                                                    }
                                                    map_v.push((yr - 1970) as u16);
                                                }
                                                if !map_ok {
                                                    break;
                                                }
                                                seg_probe_maps[ai_ax] =
                                                    Some((codes.as_slice(), map_v, 66usize));
                                            }
                                            SmallJoinAxis::ProbeSmallText {
                                                pci,
                                                val_to_bucket,
                                                null_bucket,
                                                ..
                                            } => {
                                                let Col::Text(codes, dict) = pcols[*pci] else {
                                                    map_ok = false;
                                                    break;
                                                };
                                                let mut map_v = Vec::with_capacity(dict.len());
                                                for ds in dict {
                                                    let Some(&bid) = val_to_bucket.get(ds) else {
                                                        map_ok = false;
                                                        break;
                                                    };
                                                    map_v.push(bid);
                                                }
                                                if !map_ok {
                                                    break;
                                                }
                                                seg_probe_maps[ai_ax] =
                                                    Some((codes.as_slice(), map_v, *null_bucket));
                                            }
                                            _ => {}
                                        }
                                    }
                                    if !map_ok {
                                        any_flat_err
                                            .store(true, std::sync::atomic::Ordering::Relaxed);
                                        break;
                                    }

                                    if wpart.0.is_empty() {
                                        wpart
                                            .0
                                            .resize(total_buckets, [CompactNumAgg::default(); 4]);
                                        wpart.1.resize(total_buckets, false);
                                    }
                                    let (ref mut b_accs, ref mut b_used) = wpart;
                                    let mut chosen_b = vec![0usize; branches.len()];
                                    let mut tuple = vec![BVal::Null; n_slots];
                                    let flat_aggs = try_compile_join_flat_aggs(
                                        &agg_specs, &slot_srcs, &pcols, &branches,
                                    );
                                    let seg_fast_keys: Option<Vec<FastSegProbeKey<'_>>> =
                                        branch_probe_key_idxs
                                            .iter()
                                            .map(|kidxs| match kidxs.as_slice() {
                                                [k0] => match pcols[*k0] {
                                                    Col::Int(ints, nulls) => {
                                                        Some(FastSegProbeKey::Key1(
                                                            ints,
                                                            nulls.as_slice(),
                                                        ))
                                                    }
                                                    _ => None,
                                                },
                                                [k0, k1] => match (pcols[*k0], pcols[*k1]) {
                                                    (Col::Int(i1, n1), Col::Int(i2, n2)) => {
                                                        Some(FastSegProbeKey::Key2(
                                                            i1,
                                                            n1.as_slice(),
                                                            i2,
                                                            n2.as_slice(),
                                                        ))
                                                    }
                                                    _ => None,
                                                },
                                                _ => None,
                                            })
                                            .collect();

                                    'frow: for &r_u32 in &sel {
                                        let r_idx = r_u32 as usize;
                                        let matched = if let Some(ref fks) = seg_fast_keys {
                                            probe_unique_branches_preunwrapped(
                                                r_idx,
                                                fks,
                                                &branches,
                                                &mut chosen_b,
                                            )
                                        } else {
                                            probe_unique_branches_flat(
                                                r_idx,
                                                &pcols,
                                                &branches,
                                                &branch_probe_key_idxs,
                                                &mut chosen_b,
                                            )
                                        };
                                        if !matched {
                                            continue;
                                        }
                                        if let Some(ref fbr) = fast_branch_residuals {
                                            if !fbr.is_empty()
                                                && !eval_fast_branch_residuals(fbr, &chosen_b)
                                            {
                                                continue 'frow;
                                            }
                                        } else if !compiled_residuals.is_empty() {
                                            for &si_slot in &residual_slots_vec {
                                                tuple[si_slot] = slot_srcs[si_slot]
                                                    .read_val(r_idx, &pcols, &branches, &chosen_b);
                                            }
                                            for res in &compiled_residuals {
                                                if !matches!(res.eval(&tuple), BVal::Bool(true)) {
                                                    continue 'frow;
                                                }
                                            }
                                        }

                                        let mut bucket = 0usize;
                                        for (ai_ax, ax) in axes.iter().enumerate() {
                                            let coord = match ax {
                                                SmallJoinAxis::BranchTextDict {
                                                    bi,
                                                    codes,
                                                    null_bucket,
                                                    ..
                                                } => {
                                                    let c = codes[chosen_b[*bi]];
                                                    if c == NULL_TEXT_CODE {
                                                        *null_bucket
                                                    } else {
                                                        c as usize
                                                    }
                                                }
                                                SmallJoinAxis::BranchDictMapped {
                                                    bi,
                                                    codes,
                                                    code_to_bucket,
                                                    null_bucket,
                                                    ..
                                                } => {
                                                    let c = codes[chosen_b[*bi]];
                                                    if c == NULL_TEXT_CODE {
                                                        *null_bucket
                                                    } else {
                                                        code_to_bucket[c as usize] as usize
                                                    }
                                                }
                                                SmallJoinAxis::ProbeExtractYear { .. }
                                                | SmallJoinAxis::ProbeSmallText { .. } => {
                                                    let Some((codes, ref map_v, nb)) =
                                                        seg_probe_maps[ai_ax]
                                                    else {
                                                        unreachable!()
                                                    };
                                                    let c = codes[r_idx];
                                                    if c == NULL_TEXT_CODE {
                                                        nb
                                                    } else {
                                                        map_v[c as usize] as usize
                                                    }
                                                }
                                            };
                                            bucket = bucket * ax.radix() + coord;
                                        }

                                        b_used[bucket] = true;
                                        let dst = &mut b_accs[bucket];
                                        if let Some(ref fplan) = flat_aggs {
                                            for (ai, p_opt) in fplan.progs.iter().enumerate() {
                                                dst[ai].cnt += 1;
                                                if let Some(p) = p_opt {
                                                    let v = fplan.eval_prog(p, r_idx, &chosen_b);
                                                    if p.has_float
                                                        || matches!(agg_specs[ai].op, AggOp::Avg)
                                                    {
                                                        dst[ai].saw_float = true;
                                                        dst[ai].add_f64(v);
                                                    } else {
                                                        dst[ai].isum += v as i128;
                                                    }
                                                }
                                            }
                                        } else {
                                            for &si_slot in &agg_only_slots_vec {
                                                tuple[si_slot] = slot_srcs[si_slot]
                                                    .read_val(r_idx, &pcols, &branches, &chosen_b);
                                            }
                                            for (ai, spec) in agg_specs.iter().enumerate() {
                                                let v = spec
                                                    .arg
                                                    .as_ref()
                                                    .map_or(BVal::Int(1), |je| je.eval(&tuple));
                                                dst[ai].update(spec.op, v);
                                            }
                                        }
                                    }
                                }
                                wpart
                            })
                            .collect();

                        if !any_flat_err.load(std::sync::atomic::Ordering::Relaxed) {
                            let mut merged_accs =
                                vec![[CompactNumAgg::default(); 4]; total_buckets];
                            let mut merged_used = vec![false; total_buckets];
                            for (w_accs, w_used) in flat_parts {
                                if w_accs.is_empty() {
                                    continue;
                                }
                                for b in 0..total_buckets {
                                    if !w_used[b] {
                                        continue;
                                    }
                                    merged_used[b] = true;
                                    for ai in 0..agg_specs.len() {
                                        merged_accs[b][ai].merge(w_accs[b][ai]);
                                    }
                                }
                            }
                            let mut out_owned: Vec<Vec<OwnedVal>> = Vec::new();
                            let mut gvals = vec![OwnedVal::Null; axes.len()];
                            let mut avals = vec![OwnedVal::Null; agg_specs.len()];
                            for b in 0..total_buckets {
                                if !merged_used[b] {
                                    continue;
                                }
                                let mut rem = b;
                                for ax_i in (0..axes.len()).rev() {
                                    let rad = axes[ax_i].radix();
                                    let coord = rem % rad;
                                    rem /= rad;
                                    gvals[ax_i] = axes[ax_i].domain_val(coord);
                                }
                                for (ai, spec) in agg_specs.iter().enumerate() {
                                    avals[ai] = merged_accs[b][ai].finalize(spec.op);
                                }
                                if let Some(ref hc) = having_compiled
                                    && !matches!(hc.eval(&gvals, &avals), OwnedVal::Bool(true))
                                {
                                    continue;
                                }
                                let row: Vec<OwnedVal> = post_selects
                                    .iter()
                                    .map(|pe| pe.eval(&gvals, &avals))
                                    .collect();
                                out_owned.push(row);
                            }
                            sort_and_slice_owned(
                                &mut out_owned,
                                &order_specs,
                                query.offset,
                                query.limit,
                            );
                            let final_rows: Vec<Vec<serde_json::Value>> = out_owned
                                .into_iter()
                                .map(|r| {
                                    r.into_iter()
                                        .take(visible_cols)
                                        .map(|v| v.to_json())
                                        .collect()
                                })
                                .collect();
                            return Some((out_names, final_rows));
                        }
                    }
                }

                type WorkerInternState = (
                    FxMap<[InternedGVal; 4], Vec<AggState>>,
                    FxMap<Box<str>, u32>,
                    Vec<Arc<str>>,
                );
                let gen_seg_indices: Vec<usize> = (0..n_probe_segs).collect();
                let n_gen_workers = rayon::current_num_threads()
                    .clamp(1, 16)
                    .min(n_probe_segs.max(1));
                let gen_chunk_len = n_probe_segs.div_ceil(n_gen_workers).max(1);
                let worker_states: Vec<WorkerInternState> = gen_seg_indices
                    .par_chunks(gen_chunk_len)
                    .map(|seg_chunk| {
                        let mut wst: WorkerInternState =
                            (FxMap::default(), FxMap::default(), Vec::new());
                        for &si in seg_chunk {
                            if any_gen_err.load(std::sync::atomic::Ordering::Relaxed) {
                                break;
                            }
                            let Some(loaded) = rels[probe_ri].rel.load_filtered_segment(
                                si,
                                &probe_col_refs,
                                &local_filters[probe_ri],
                            ) else {
                                any_gen_err.store(true, std::sync::atomic::Ordering::Relaxed);
                                break;
                            };
                            let Some((seg, sel)) = loaded else {
                                continue;
                            };
                            let tc = seg.tc();
                            let pcols: Vec<&Col> = probe_col_vec
                                .iter()
                                .filter_map(|c| tc.cols.get(c))
                                .collect();
                            if pcols.len() != probe_col_vec.len() {
                                any_gen_err.store(true, std::sync::atomic::Ordering::Relaxed);
                                break;
                            }
                            let mut chosen_b = vec![0usize; branches.len()];
                            let mut tuple = vec![BVal::Null; n_slots];
                            let (ref mut wmap, ref mut smap, ref mut svec) = wst;

                            if all_branches_unique {
                                let flat_aggs = try_compile_join_flat_aggs(
                                    &agg_specs, &slot_srcs, &pcols, &branches,
                                );
                                let post_slots = if flat_aggs.is_some() {
                                    &grp_only_slots_vec
                                } else {
                                    &full_post_res_slots_vec
                                };

                                'urow: for &r_u32 in &sel {
                                    let r_idx = r_u32 as usize;
                                    if !probe_unique_branches_flat(
                                        r_idx,
                                        &pcols,
                                        &branches,
                                        &branch_probe_key_idxs,
                                        &mut chosen_b,
                                    ) {
                                        continue;
                                    }
                                    if !compiled_residuals.is_empty() {
                                        for &si_slot in &residual_slots_vec {
                                            tuple[si_slot] = slot_srcs[si_slot]
                                                .read_val(r_idx, &pcols, &branches, &chosen_b);
                                        }
                                        for res in &compiled_residuals {
                                            if !matches!(res.eval(&tuple), BVal::Bool(true)) {
                                                continue 'urow;
                                            }
                                        }
                                    }
                                    for &si_slot in post_slots {
                                        tuple[si_slot] = slot_srcs[si_slot]
                                            .read_val(r_idx, &pcols, &branches, &chosen_b);
                                    }
                                    let mut ikey = [InternedGVal::Unused; 4];
                                    for (gi, ge) in compiled_groups.iter().enumerate() {
                                        ikey[gi] = match ge.eval(&tuple) {
                                            BVal::Null => InternedGVal::Null,
                                            BVal::Bool(b) => InternedGVal::Bool(b),
                                            BVal::Int(i) => InternedGVal::Int(i),
                                            BVal::Float(f) => {
                                                InternedGVal::FloatBits(if f == 0.0 {
                                                    0.0f64.to_bits()
                                                } else {
                                                    f.to_bits()
                                                })
                                            }
                                            BVal::Str(s) => {
                                                let sid = if let Some(&id) = smap.get(s) {
                                                    id
                                                } else {
                                                    let id = svec.len() as u32;
                                                    smap.insert(s.into(), id);
                                                    svec.push(Arc::from(s));
                                                    id
                                                };
                                                InternedGVal::StrId(sid)
                                            }
                                        };
                                    }
                                    if let Some(ref fplan) = flat_aggs {
                                        if let Some(accs) = wmap.get_mut(&ikey) {
                                            for (ai, p_opt) in fplan.progs.iter().enumerate() {
                                                accs[ai].cnt += 1;
                                                if let Some(p) = p_opt {
                                                    let v = fplan.eval_prog(p, r_idx, &chosen_b);
                                                    if p.has_float
                                                        || matches!(agg_specs[ai].op, AggOp::Avg)
                                                    {
                                                        accs[ai].saw_float = true;
                                                        accs[ai].add_f64(v);
                                                    } else {
                                                        accs[ai].isum += v as i128;
                                                    }
                                                }
                                            }
                                        } else {
                                            let mut accs: Vec<AggState> = agg_specs
                                                .iter()
                                                .map(|s| AggState::new(s.op))
                                                .collect();
                                            for (ai, p_opt) in fplan.progs.iter().enumerate() {
                                                accs[ai].cnt = 1;
                                                if let Some(p) = p_opt {
                                                    let v = fplan.eval_prog(p, r_idx, &chosen_b);
                                                    if p.has_float
                                                        || matches!(agg_specs[ai].op, AggOp::Avg)
                                                    {
                                                        accs[ai].saw_float = true;
                                                        accs[ai].add_f64(v);
                                                    } else {
                                                        accs[ai].isum += v as i128;
                                                    }
                                                }
                                            }
                                            wmap.insert(ikey, accs);
                                        }
                                    } else if let Some(accs) = wmap.get_mut(&ikey) {
                                        for (ai, spec) in agg_specs.iter().enumerate() {
                                            let v = spec
                                                .arg
                                                .as_ref()
                                                .map_or(BVal::Int(1), |je| je.eval(&tuple));
                                            accs[ai].update(spec.op, v);
                                        }
                                    } else {
                                        let mut accs: Vec<AggState> =
                                            agg_specs.iter().map(|s| AggState::new(s.op)).collect();
                                        for (ai, spec) in agg_specs.iter().enumerate() {
                                            let v = spec
                                                .arg
                                                .as_ref()
                                                .map_or(BVal::Int(1), |je| je.eval(&tuple));
                                            accs[ai].update(spec.op, v);
                                        }
                                        wmap.insert(ikey, accs);
                                    }
                                }
                                continue;
                            }

                            for &r_u32 in &sel {
                                probe_row_recursive(
                                    0,
                                    r_u32 as usize,
                                    &pcols,
                                    &branches,
                                    &branch_probe_key_idxs,
                                    &slot_srcs,
                                    &compiled_residuals,
                                    &mut chosen_b,
                                    &mut tuple,
                                    &mut |tup| {
                                        let mut ikey = [InternedGVal::Unused; 4];
                                        for (gi, ge) in compiled_groups.iter().enumerate() {
                                            ikey[gi] = match ge.eval(tup) {
                                                BVal::Null => InternedGVal::Null,
                                                BVal::Bool(b) => InternedGVal::Bool(b),
                                                BVal::Int(i) => InternedGVal::Int(i),
                                                BVal::Float(f) => {
                                                    InternedGVal::FloatBits(if f == 0.0 {
                                                        0.0f64.to_bits()
                                                    } else {
                                                        f.to_bits()
                                                    })
                                                }
                                                BVal::Str(s) => {
                                                    let sid = if let Some(&id) = smap.get(s) {
                                                        id
                                                    } else {
                                                        let id = svec.len() as u32;
                                                        smap.insert(s.into(), id);
                                                        svec.push(Arc::from(s));
                                                        id
                                                    };
                                                    InternedGVal::StrId(sid)
                                                }
                                            };
                                        }
                                        if let Some(accs) = wmap.get_mut(&ikey) {
                                            for (ai, spec) in agg_specs.iter().enumerate() {
                                                let v = spec
                                                    .arg
                                                    .as_ref()
                                                    .map_or(BVal::Int(1), |je| je.eval(tup));
                                                accs[ai].update(spec.op, v);
                                            }
                                        } else {
                                            let mut accs: Vec<AggState> = agg_specs
                                                .iter()
                                                .map(|s| AggState::new(s.op))
                                                .collect();
                                            for (ai, spec) in agg_specs.iter().enumerate() {
                                                let v = spec
                                                    .arg
                                                    .as_ref()
                                                    .map_or(BVal::Int(1), |je| je.eval(tup));
                                                accs[ai].update(spec.op, v);
                                            }
                                            wmap.insert(ikey, accs);
                                        }
                                    },
                                );
                            }
                        }
                        wst
                    })
                    .collect();
                if any_gen_err.load(std::sync::atomic::Ordering::Relaxed) {
                    return None;
                }
                use std::hash::{Hash, Hasher};
                let ng = compiled_groups.len();
                for (wmap, _smap, svec) in worker_states {
                    let mut sh_maps: Vec<FxMap<Vec<GKeyElem>, Vec<AggState>>> =
                        (0..GEN_SHARDS).map(|_| FxMap::default()).collect();
                    for (ikey, accs) in wmap {
                        let mut gk = Vec::with_capacity(ng);
                        for item in ikey.iter().take(ng) {
                            gk.push(match *item {
                                InternedGVal::Unused | InternedGVal::Null => GKeyElem::Null,
                                InternedGVal::Bool(b) => GKeyElem::Bool(b),
                                InternedGVal::Int(i) => GKeyElem::Int(i),
                                InternedGVal::FloatBits(bits) => GKeyElem::FloatBits(bits),
                                InternedGVal::StrId(sid) => {
                                    GKeyElem::Str(svec[sid as usize].clone())
                                }
                            });
                        }
                        let mut hasher = rustc_hash::FxHasher::default();
                        gk.hash(&mut hasher);
                        let sh =
                            ((hasher.finish().wrapping_mul(0x517c_c1b7_2722_0a95)) >> 58) as usize;
                        sh_maps[sh].insert(gk, accs);
                    }
                    for (sh, m) in sh_maps.into_iter().enumerate() {
                        if !m.is_empty() {
                            gen_by_shard[sh].push(m);
                        }
                    }
                }
            } else {
                let mut worker_gmaps: Vec<Vec<FxMap<Vec<GKeyElem>, Vec<AggState>>>> = (0
                    ..n_probe_segs)
                    .into_par_iter()
                    .fold(
                        || {
                            (0..GEN_SHARDS)
                                .map(|_| FxMap::<Vec<GKeyElem>, Vec<AggState>>::default())
                                .collect::<Vec<_>>()
                        },
                        |mut gshards: Vec<FxMap<Vec<GKeyElem>, Vec<AggState>>>, si| {
                            use std::hash::{Hash, Hasher};
                            if any_gen_err.load(std::sync::atomic::Ordering::Relaxed) {
                                return gshards;
                            }
                            let Some(loaded) = rels[probe_ri].rel.load_filtered_segment(
                                si,
                                &probe_col_refs,
                                &local_filters[probe_ri],
                            ) else {
                                any_gen_err.store(true, std::sync::atomic::Ordering::Relaxed);
                                return gshards;
                            };
                            let Some((seg, sel)) = loaded else {
                                return gshards;
                            };
                            let tc = seg.tc();
                            let pcols: Vec<&Col> = probe_col_vec
                                .iter()
                                .filter_map(|c| tc.cols.get(c))
                                .collect();
                            if pcols.len() != probe_col_vec.len() {
                                any_gen_err.store(true, std::sync::atomic::Ordering::Relaxed);
                                return gshards;
                            }
                            let mut chosen_b = vec![0usize; branches.len()];
                            let mut tuple = vec![BVal::Null; n_slots];
                            let mut key_buf: Vec<GKeyElem> =
                                Vec::with_capacity(compiled_groups.len());

                            for &r_u32 in &sel {
                                probe_row_recursive(
                                    0,
                                    r_u32 as usize,
                                    &pcols,
                                    &branches,
                                    &branch_probe_key_idxs,
                                    &slot_srcs,
                                    &compiled_residuals,
                                    &mut chosen_b,
                                    &mut tuple,
                                    &mut |tup| {
                                        key_buf.clear();
                                        for ge in &compiled_groups {
                                            key_buf.push(GKeyElem::from_bval(ge.eval(tup)));
                                        }
                                        let mut hasher = rustc_hash::FxHasher::default();
                                        key_buf.hash(&mut hasher);
                                        let sh =
                                            ((hasher.finish().wrapping_mul(0x517c_c1b7_2722_0a95))
                                                >> 58)
                                                as usize;
                                        if let Some(accs) = gshards[sh].get_mut(&key_buf) {
                                            for (ai, spec) in agg_specs.iter().enumerate() {
                                                let v = spec
                                                    .arg
                                                    .as_ref()
                                                    .map_or(BVal::Int(1), |je| je.eval(tup));
                                                accs[ai].update(spec.op, v);
                                            }
                                        } else {
                                            let mut accs: Vec<AggState> = agg_specs
                                                .iter()
                                                .map(|s| AggState::new(s.op))
                                                .collect();
                                            for (ai, spec) in agg_specs.iter().enumerate() {
                                                let v = spec
                                                    .arg
                                                    .as_ref()
                                                    .map_or(BVal::Int(1), |je| je.eval(tup));
                                                accs[ai].update(spec.op, v);
                                            }
                                            gshards[sh].insert(key_buf.clone(), accs);
                                        }
                                    },
                                );
                            }
                            gshards
                        },
                    )
                    .collect();
                if any_gen_err.load(std::sync::atomic::Ordering::Relaxed) {
                    return None;
                }
                for wv in &mut worker_gmaps {
                    for (sh, m) in wv.iter_mut().enumerate() {
                        gen_by_shard[sh].push(std::mem::take(m));
                    }
                }
            }

            let shard_top_k: Option<usize> = query
                .limit
                .map(|lim| query.offset.unwrap_or(0).saturating_add(lim))
                .filter(|&k_lim| k_lim > 0 && k_lim <= 4096 && !order_specs.is_empty());

            let shard_outputs: Vec<Vec<Vec<OwnedVal>>> = gen_by_shard
                .into_par_iter()
                .map(|mut parts| {
                    let mut gm: FxMap<Vec<GKeyElem>, Vec<AggState>> =
                        parts.pop().unwrap_or_default();
                    for sm in parts {
                        for (gk, saccs) in sm {
                            if let Some(dst) = gm.get_mut(&gk) {
                                for (ai, part) in saccs.into_iter().enumerate() {
                                    dst[ai].merge(agg_specs[ai].op, part);
                                }
                            } else {
                                gm.insert(gk, saccs);
                            }
                        }
                    }
                    let mut out_sh: Vec<Vec<OwnedVal>> = Vec::with_capacity(gm.len());
                    for (gk, st_vec) in gm {
                        let gvals: Vec<OwnedVal> = gk.iter().map(GKeyElem::to_owned_val).collect();
                        let avals: Vec<OwnedVal> = st_vec
                            .iter()
                            .enumerate()
                            .map(|(ai, st)| st.finalize(agg_specs[ai].op))
                            .collect();
                        if let Some(ref hc) = having_compiled
                            && !matches!(hc.eval(&gvals, &avals), OwnedVal::Bool(true))
                        {
                            continue;
                        }
                        let row: Vec<OwnedVal> = post_selects
                            .iter()
                            .map(|pe| pe.eval(&gvals, &avals))
                            .collect();
                        out_sh.push(row);
                    }
                    if let Some(keep_k) = shard_top_k
                        && out_sh.len() > keep_k
                    {
                        sort_and_slice_owned(&mut out_sh, &order_specs, None, Some(keep_k));
                    }
                    out_sh
                })
                .collect();

            let total_out: usize = shard_outputs.iter().map(Vec::len).sum();
            let mut out_owned: Vec<Vec<OwnedVal>> = Vec::with_capacity(total_out);
            for sh_v in shard_outputs {
                out_owned.extend(sh_v);
            }

            sort_and_slice_owned(&mut out_owned, &order_specs, query.offset, query.limit);
            let final_rows: Vec<Vec<serde_json::Value>> = out_owned
                .into_iter()
                .map(|r| {
                    r.into_iter()
                        .take(visible_cols)
                        .map(|v| v.to_json())
                        .collect()
                })
                .collect();
            return Some((out_names, final_rows));
        }
    } else {
        // Non-aggregated projection + `ORDER BY` + `LIMIT` (`Q02`, `Q15`, `Q20`)
        let seg_rows: Option<Vec<Vec<Vec<OwnedVal>>>> = (0..n_probe_segs)
            .into_par_iter()
            .map(|si| {
                let Some((seg, sel)) = rels[probe_ri].rel.load_filtered_segment(
                    si,
                    &probe_col_refs,
                    &local_filters[probe_ri],
                )?
                else {
                    return Some(Vec::new());
                };
                let tc = seg.tc();
                let pcols: Vec<&Col> = probe_col_vec
                    .iter()
                    .filter_map(|c| tc.cols.get(c))
                    .collect();
                if pcols.len() != probe_col_vec.len() {
                    return None;
                }
                let mut rows_out: Vec<Vec<OwnedVal>> = Vec::new();
                let mut chosen_b = vec![0usize; branches.len()];
                let mut tuple = vec![BVal::Null; n_slots];

                for &r_u32 in &sel {
                    probe_row_recursive(
                        0,
                        r_u32 as usize,
                        &pcols,
                        &branches,
                        &branch_probe_key_idxs,
                        &slot_srcs,
                        &compiled_residuals,
                        &mut chosen_b,
                        &mut tuple,
                        &mut |tup| {
                            let prow: Vec<OwnedVal> = proj_selects
                                .iter()
                                .map(|pe| pe.eval(tup).to_owned_val())
                                .collect();
                            rows_out.push(prow);
                        },
                    );
                }
                Some(rows_out)
            })
            .collect();

        let mut all_owned: Vec<Vec<OwnedVal>> = Vec::new();
        for sr in seg_rows? {
            all_owned.extend(sr);
        }
        sort_and_slice_owned(&mut all_owned, &order_specs, query.offset, query.limit);
        let final_rows: Vec<Vec<serde_json::Value>> = all_owned
            .into_iter()
            .map(|r| {
                r.into_iter()
                    .take(visible_cols)
                    .map(|v| v.to_json())
                    .collect()
            })
            .collect();
        return Some((out_names, final_rows));
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn probe_row_recursive_sparse<'a, F>(
    bi: usize,
    probe_row: usize,
    pcols: &[&'a Col],
    branches: &'a [BuiltBranch],
    branch_probe_key_idxs: &[Vec<usize>],
    slot_srcs: &[impl ProbeSlotSrc],
    needed_slots: &[usize],
    chosen_b: &mut [usize],
    tuple: &mut [BVal<'a>],
    emit: &mut F,
) where
    F: FnMut(&[usize], &[BVal<'a>]),
{
    if bi == branches.len() {
        for &si in needed_slots {
            tuple[si] = slot_srcs[si].read_val(probe_row, pcols, branches, chosen_b);
        }
        emit(chosen_b, tuple);
        return;
    }

    let b = &branches[bi];
    let kidxs = &branch_probe_key_idxs[bi];
    if kidxs.len() == 1 {
        let BVal::Int(k) = read_col_bval(pcols[kidxs[0]], probe_row) else {
            return;
        };
        if let Some(b_row) = b.probe_single_1(k) {
            chosen_b[bi] = b_row as usize;
            probe_row_recursive_sparse(
                bi + 1,
                probe_row,
                pcols,
                branches,
                branch_probe_key_idxs,
                slot_srcs,
                needed_slots,
                chosen_b,
                tuple,
                emit,
            );
        } else if let BranchLookup::HashMulti1 { map, row_ids } = &b.lookup
            && let Some(&(st, ln)) = map.get(&k)
        {
            for &ri_u32 in &row_ids[st as usize..(st + ln) as usize] {
                chosen_b[bi] = ri_u32 as usize;
                probe_row_recursive_sparse(
                    bi + 1,
                    probe_row,
                    pcols,
                    branches,
                    branch_probe_key_idxs,
                    slot_srcs,
                    needed_slots,
                    chosen_b,
                    tuple,
                    emit,
                );
            }
        }
    } else if kidxs.len() == 2 {
        let (BVal::Int(k1), BVal::Int(k2)) = (
            read_col_bval(pcols[kidxs[0]], probe_row),
            read_col_bval(pcols[kidxs[1]], probe_row),
        ) else {
            return;
        };
        if let Some(b_row) = b.probe_single_2(k1, k2) {
            chosen_b[bi] = b_row as usize;
            probe_row_recursive_sparse(
                bi + 1,
                probe_row,
                pcols,
                branches,
                branch_probe_key_idxs,
                slot_srcs,
                needed_slots,
                chosen_b,
                tuple,
                emit,
            );
        } else if let BranchLookup::HashMulti2 { map, row_ids } = &b.lookup
            && let Some(&(st, ln)) = map.get(&(k1, k2))
        {
            for &ri_u32 in &row_ids[st as usize..(st + ln) as usize] {
                chosen_b[bi] = ri_u32 as usize;
                probe_row_recursive_sparse(
                    bi + 1,
                    probe_row,
                    pcols,
                    branches,
                    branch_probe_key_idxs,
                    slot_srcs,
                    needed_slots,
                    chosen_b,
                    tuple,
                    emit,
                );
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn probe_row_recursive<'a, F>(
    bi: usize,
    probe_row: usize,
    pcols: &[&'a Col],
    branches: &'a [BuiltBranch],
    branch_probe_key_idxs: &[Vec<usize>],
    slot_srcs: &[impl ProbeSlotSrc],
    residuals: &[JoinExpr],
    chosen_b: &mut [usize],
    tuple: &mut [BVal<'a>],
    emit: &mut F,
) where
    F: FnMut(&[BVal<'a>]),
{
    if bi == branches.len() {
        for (si, src) in slot_srcs.iter().enumerate() {
            tuple[si] = src.read_val(probe_row, pcols, branches, chosen_b);
        }
        for res in residuals {
            if !matches!(res.eval(tuple), BVal::Bool(true)) {
                return;
            }
        }
        emit(tuple);
        return;
    }

    let b = &branches[bi];
    let kidxs = &branch_probe_key_idxs[bi];
    if kidxs.len() == 1 {
        let BVal::Int(k) = read_col_bval(pcols[kidxs[0]], probe_row) else {
            return;
        };
        if let Some(b_row) = b.probe_single_1(k) {
            chosen_b[bi] = b_row as usize;
            probe_row_recursive(
                bi + 1,
                probe_row,
                pcols,
                branches,
                branch_probe_key_idxs,
                slot_srcs,
                residuals,
                chosen_b,
                tuple,
                emit,
            );
        } else if let BranchLookup::HashMulti1 { map, row_ids } = &b.lookup
            && let Some(&(st, ln)) = map.get(&k)
        {
            for &ri_u32 in &row_ids[st as usize..(st + ln) as usize] {
                chosen_b[bi] = ri_u32 as usize;
                probe_row_recursive(
                    bi + 1,
                    probe_row,
                    pcols,
                    branches,
                    branch_probe_key_idxs,
                    slot_srcs,
                    residuals,
                    chosen_b,
                    tuple,
                    emit,
                );
            }
        }
    } else if kidxs.len() == 2 {
        let (BVal::Int(k1), BVal::Int(k2)) = (
            read_col_bval(pcols[kidxs[0]], probe_row),
            read_col_bval(pcols[kidxs[1]], probe_row),
        ) else {
            return;
        };
        if let Some(b_row) = b.probe_single_2(k1, k2) {
            chosen_b[bi] = b_row as usize;
            probe_row_recursive(
                bi + 1,
                probe_row,
                pcols,
                branches,
                branch_probe_key_idxs,
                slot_srcs,
                residuals,
                chosen_b,
                tuple,
                emit,
            );
        } else if let BranchLookup::HashMulti2 { map, row_ids } = &b.lookup
            && let Some(&(st, ln)) = map.get(&(k1, k2))
        {
            for &ri_u32 in &row_ids[st as usize..(st + ln) as usize] {
                chosen_b[bi] = ri_u32 as usize;
                probe_row_recursive(
                    bi + 1,
                    probe_row,
                    pcols,
                    branches,
                    branch_probe_key_idxs,
                    slot_srcs,
                    residuals,
                    chosen_b,
                    tuple,
                    emit,
                );
            }
        }
    }
}

trait ProbeSlotSrc {
    fn read_val<'a>(
        &self,
        probe_row: usize,
        pcols: &[&'a Col],
        branches: &'a [BuiltBranch],
        chosen_b: &[usize],
    ) -> BVal<'a>;
}

// Implement `ProbeSlotSrc` on tuple/enum inside `exec_bushy_plan` via a module-level enum
#[derive(Clone, Copy)]
enum SlotSource {
    Probe(usize),
    Branch(usize, usize),
}

impl ProbeSlotSrc for SlotSource {
    #[inline]
    fn read_val<'a>(
        &self,
        probe_row: usize,
        pcols: &[&'a Col],
        branches: &'a [BuiltBranch],
        chosen_b: &[usize],
    ) -> BVal<'a> {
        match *self {
            SlotSource::Probe(pci) => read_col_bval(pcols[pci], probe_row),
            SlotSource::Branch(bi, ci) => read_col_bval(&branches[bi].cols[ci].data, chosen_b[bi]),
        }
    }
}

fn sort_and_slice_owned(
    rows: &mut Vec<Vec<OwnedVal>>,
    order_specs: &[(usize, bool, Option<bool>)],
    offset: Option<usize>,
    limit: Option<usize>,
) {
    if !order_specs.is_empty() {
        rows.sort_by(|a, b| {
            for &(col_idx, desc, nulls_first) in order_specs {
                let av = &a[col_idx];
                let bv = &b[col_idx];
                let a_null = matches!(av, OwnedVal::Null);
                let b_null = matches!(bv, OwnedVal::Null);
                if a_null || b_null {
                    if a_null && b_null {
                        continue;
                    }
                    let nf = nulls_first.unwrap_or(desc);
                    return if a_null {
                        if nf {
                            Ordering::Less
                        } else {
                            Ordering::Greater
                        }
                    } else if nf {
                        Ordering::Greater
                    } else {
                        Ordering::Less
                    };
                }
                let ord = cmp_owned_vals(av, bv);
                if ord != Ordering::Equal {
                    return if desc { ord.reverse() } else { ord };
                }
            }
            Ordering::Equal
        });
    }
    let off = offset.unwrap_or(0);
    if off > 0 {
        if off >= rows.len() {
            rows.clear();
            return;
        }
        rows.drain(0..off);
    }
    if let Some(lim) = limit
        && rows.len() > lim
    {
        rows.truncate(lim);
    }
}
