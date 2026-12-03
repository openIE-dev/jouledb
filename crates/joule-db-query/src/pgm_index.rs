//! # `PGM-Index` — Piecewise Geometric Model Learned Index (`VLDB 2020` / Dynamic `2024`)
//!
//! Pure-Rust implementation of Ferragina & Vinciguerra's **Piecewise Geometric Model (`PGM-Index`)**
//! recursive learned index over sorted 64-bit keys with optional numeric measures:
//! - **$O(N)$ Single-Pass Shrinking-Cone PLA Segmentation:** Partitions $U$ distinct sorted keys
//!   into piecewise-linear segments $S_m = (\text{key}_m, \text{slope}_m, \text{intercept}_m)$
//!   such that $|\hat{p}(k_j) - j| \le \varepsilon$ across every key in segment $m$.
//! - **Recursive Multi-Level Geometric Hierarchy:** Builds upper PLA levels ($L_1, \dots, L_{H-1}$)
//!   over segment anchor keys until the root level fits in $\le 8$ cache-resident segments,
//!   replacing $O(\log_2 N)$ branch-mispredicted B-tree pointer chases with $2..3$ FMA operations
//!   plus a tiny bounded window scan inside $[\hat{p} - \varepsilon, \hat{p} + \varepsilon]$.
//! - **$O(1)$ Exact Range `COUNT` + `SUM` via Deduplicated Prefix Arrays:** Collapses duplicate-key
//!   runs into `(unique_key, prefix_count, prefix_sum)` so arbitrary `[lo, hi]` range queries return
//!   100% exact `(count, sum, min_key, max_key)` in $O(\log_\varepsilon U + \varepsilon)$ time
//!   regardless of whether `[lo, hi]` spans `5` rows or `500,000` rows!

use serde::{Deserialize, Serialize};

const PGM_MAGIC: &[u8; 4] = b"PGM1";

/// One piecewise-linear segment $S_m$: predicts rank $\hat{p}(k) = \text{intercept} + \text{slope} \cdot (k - \text{key})$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PgmSegment {
    pub key: i64,
    pub slope: f64,
    pub intercept: u32,
}

impl PgmSegment {
    #[inline]
    pub fn predict(&self, target: i64, level_len: usize) -> usize {
        if level_len == 0 {
            return 0;
        }
        let dx = (target as f64) - (self.key as f64);
        let raw = (self.intercept as f64) + self.slope * dx;
        if raw <= 0.0 {
            0
        } else if raw >= (level_len - 1) as f64 {
            level_len - 1
        } else {
            raw.round() as usize
        }
    }
}

/// One level of the recursive `PGM-Index` hierarchy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PgmLevel {
    pub epsilon: usize,
    pub effective_radius: usize,
    pub domain_len: usize,
    pub segments: Vec<PgmSegment>,
}

/// Build/inspection statistics for a `PgmIndex`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PgmIndexStats {
    pub total_rows: usize,
    pub distinct_keys: usize,
    pub epsilon: usize,
    pub num_levels: usize,
    pub leaf_segments: usize,
    pub total_segments: usize,
    pub max_observed_leaf_error: usize,
    pub model_bytes: usize,
    pub raw_key_bytes: usize,
    pub btree_internal_est_bytes: usize,
    pub model_compression_vs_raw_keys: f64,
    pub min_key: Option<i64>,
    pub max_key: Option<i64>,
}

/// Result of an exact `[lo, hi]` range or point query on a `PgmIndex`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PgmRangeQueryResult {
    pub lo: i64,
    pub hi: i64,
    pub matched_rows: u64,
    pub distinct_keys_matched: usize,
    pub sum_values: f64,
    pub min_matched_key: Option<i64>,
    pub max_matched_key: Option<i64>,
    pub predicted_lo_pos: usize,
    pub actual_lo_pos: usize,
    pub prediction_abs_error: usize,
    pub local_window_probes: usize,
    pub levels_traversed: usize,
}

/// Multi-level `PGM-Index` with exact deduplicated prefix `COUNT` + `SUM` arrays.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PgmIndex {
    pub epsilon: usize,
    pub total_rows: usize,
    /// Distinct sorted keys $u_0 < u_1 < \dots < u_{U-1}$.
    pub unique_keys: Vec<i64>,
    /// Prefix row counts of length $U + 1$ (`prefix_counts[0] = 0`, `prefix_counts[U] = total_rows`).
    pub prefix_counts: Vec<u64>,
    /// Prefix value sums of length $U + 1$ (`prefix_sums[0] = 0.0`) accumulated with Neumaier compensation.
    pub prefix_sums: Vec<f64>,
    /// Hierarchy of PLA levels: `levels[0]` predicts positions in `unique_keys`,
    /// `levels[l]` ($l \ge 1$) predicts segment indices in `levels[l - 1]`.
    pub levels: Vec<PgmLevel>,
    pub max_observed_leaf_error: usize,
}

fn build_pla_level(keys: &[i64], epsilon: usize) -> (PgmLevel, usize) {
    let n = keys.len();
    let eps = epsilon.max(1);
    if n == 0 {
        return (
            PgmLevel {
                epsilon: eps,
                effective_radius: eps,
                domain_len: 0,
                segments: Vec::new(),
            },
            0,
        );
    }
    if n == 1 {
        return (
            PgmLevel {
                epsilon: eps,
                effective_radius: 0,
                domain_len: 1,
                segments: vec![PgmSegment {
                    key: keys[0],
                    slope: 0.0,
                    intercept: 0,
                }],
            },
            0,
        );
    }

    let eps_inner = (eps as f64) - 0.5;
    let mut segments: Vec<PgmSegment> = Vec::new();
    let mut start = 0usize;

    while start < n {
        let x0 = keys[start];
        let mut slope_lo = 0.0_f64;
        let mut slope_hi = f64::INFINITY;
        let mut end = start;

        for (j, &xj) in keys.iter().enumerate().skip(start + 1) {
            let dx = (xj as f64) - (x0 as f64);
            if dx <= 0.0 {
                end = j;
                continue;
            }
            let dy = (j - start) as f64;
            let req_lo = ((dy - eps_inner) / dx).max(0.0);
            let req_hi = (dy + eps_inner) / dx;
            let next_lo = slope_lo.max(req_lo);
            let next_hi = slope_hi.min(req_hi);
            if next_lo <= next_hi {
                slope_lo = next_lo;
                slope_hi = next_hi;
                end = j;
            } else {
                break;
            }
        }

        let chosen_slope = if end == start {
            0.0
        } else if slope_hi.is_infinite() {
            let dx = (keys[end] as f64) - (x0 as f64);
            if dx > 0.0 {
                ((end - start) as f64) / dx
            } else {
                0.0
            }
        } else {
            0.5 * (slope_lo + slope_hi)
        };

        segments.push(PgmSegment {
            key: x0,
            slope: chosen_slope,
            intercept: start as u32,
        });
        start = end + 1;
    }

    // Exact post-pass verification of maximum rank prediction error across all keys on this level
    let mut max_err = 0usize;
    let mut seg_idx = 0usize;
    for (pos, &k) in keys.iter().enumerate() {
        while seg_idx + 1 < segments.len() && segments[seg_idx + 1].key <= k {
            seg_idx += 1;
        }
        let pred = segments[seg_idx].predict(k, n);
        let err = pred.abs_diff(pos);
        if err > max_err {
            max_err = err;
        }
    }

    let effective_radius = eps.max(max_err);
    (
        PgmLevel {
            epsilon: eps,
            effective_radius,
            domain_len: n,
            segments,
        },
        max_err,
    )
}

impl PgmIndex {
    /// Build a multi-level `PGM-Index` from arbitrary `(key, value)` pairs (sorted automatically in $O(N \log N)$
    /// if unsorted, or $O(N)$ when already sorted).
    pub fn build_with_values(pairs: &[(i64, f64)], epsilon: usize) -> Self {
        let eps = epsilon.clamp(1, 4096);
        let total_rows = pairs.len();
        if total_rows == 0 {
            return Self {
                epsilon: eps,
                total_rows: 0,
                unique_keys: Vec::new(),
                prefix_counts: vec![0],
                prefix_sums: vec![0.0],
                levels: Vec::new(),
                max_observed_leaf_error: 0,
            };
        }

        let already_sorted = pairs.windows(2).all(|w| w[0].0 <= w[1].0);
        let sorted_cow: std::borrow::Cow<'_, [(i64, f64)]> = if already_sorted {
            std::borrow::Cow::Borrowed(pairs)
        } else {
            let mut v = pairs.to_vec();
            v.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            std::borrow::Cow::Owned(v)
        };

        let mut unique_keys: Vec<i64> = Vec::new();
        let mut prefix_counts: Vec<u64> = Vec::new();
        let mut prefix_sums: Vec<f64> = Vec::new();
        prefix_counts.push(0);
        prefix_sums.push(0.0);

        let mut run_cnt = 0u64;
        let mut run_sum = 0.0f64;
        let mut run_comp = 0.0f64;

        let neumaier_add = |sum: &mut f64, comp: &mut f64, val: f64| {
            let t = *sum + val;
            if sum.abs() >= val.abs() {
                *comp += (*sum - t) + val;
            } else {
                *comp += (val - t) + *sum;
            }
            *sum = t;
        };

        let mut cur_key = sorted_cow[0].0;
        for &(k, v) in sorted_cow.iter() {
            if k != cur_key {
                unique_keys.push(cur_key);
                prefix_counts.push(run_cnt);
                prefix_sums.push(run_sum + run_comp);
                cur_key = k;
            }
            run_cnt += 1;
            neumaier_add(&mut run_sum, &mut run_comp, v);
        }
        unique_keys.push(cur_key);
        prefix_counts.push(run_cnt);
        prefix_sums.push(run_sum + run_comp);

        let (leaf_level, max_leaf_err) = build_pla_level(&unique_keys, eps);
        let mut levels = vec![leaf_level];

        let internal_eps = 8usize;
        while let Some(top) = levels.last() {
            if top.segments.len() <= 8 {
                break;
            }
            let anchors: Vec<i64> = top.segments.iter().map(|s| s.key).collect();
            let (next_lvl, _) = build_pla_level(&anchors, internal_eps);
            if next_lvl.segments.len() >= top.segments.len() {
                break;
            }
            levels.push(next_lvl);
        }

        Self {
            epsilon: eps,
            total_rows,
            unique_keys,
            prefix_counts,
            prefix_sums,
            levels,
            max_observed_leaf_error: max_leaf_err,
        }
    }

    /// Build a `PGM-Index` directly from keys (`value = key as f64`).
    pub fn build_from_keys(keys: &[i64], epsilon: usize) -> Self {
        let pairs: Vec<(i64, f64)> = keys.iter().map(|&k| (k, k as f64)).collect();
        Self::build_with_values(&pairs, epsilon)
    }

    /// Build a pure rank-predictor `PgmIndex` over already-sorted strictly increasing keys.
    /// Used by `DynamicPgmIndex` level runs, which store signed Z-set prefix arrays externally.
    pub fn build_key_locator(sorted_unique_keys: Vec<i64>, epsilon: usize) -> Self {
        let eps = epsilon.clamp(1, 4096);
        let u = sorted_unique_keys.len();
        if u == 0 {
            return Self {
                epsilon: eps,
                total_rows: 0,
                unique_keys: Vec::new(),
                prefix_counts: vec![0],
                prefix_sums: vec![0.0],
                levels: Vec::new(),
                max_observed_leaf_error: 0,
            };
        }
        let (leaf_level, max_leaf_err) = build_pla_level(&sorted_unique_keys, eps);
        let mut levels = vec![leaf_level];
        let internal_eps = 8usize;
        while let Some(top) = levels.last() {
            if top.segments.len() <= 8 {
                break;
            }
            let anchors: Vec<i64> = top.segments.iter().map(|s| s.key).collect();
            let (next_lvl, _) = build_pla_level(&anchors, internal_eps);
            if next_lvl.segments.len() >= top.segments.len() {
                break;
            }
            levels.push(next_lvl);
        }
        Self {
            epsilon: eps,
            total_rows: u,
            unique_keys: sorted_unique_keys,
            prefix_counts: Vec::new(),
            prefix_sums: Vec::new(),
            levels,
            max_observed_leaf_error: max_leaf_err,
        }
    }

    /// Return `(predicted_pos, lower_bound_pos, levels_traversed, local_probes)` for `target`.
    #[inline]
    pub fn lower_bound_index(&self, target: i64) -> (usize, usize, usize, usize) {
        self.locate_lower_bound(target)
    }

    /// Model-only byte footprint (`20` bytes per `PgmSegment` + `24`-byte level header).
    pub fn model_bytes(&self) -> usize {
        let segs: usize = self.levels.iter().map(|l| l.segments.len()).sum();
        16 + self.levels.len() * 24 + segs * 20
    }

    pub fn stats(&self) -> PgmIndexStats {
        let distinct_keys = self.unique_keys.len();
        let leaf_segments = self.levels.first().map_or(0, |l| l.segments.len());
        let total_segments: usize = self.levels.iter().map(|l| l.segments.len()).sum();
        let model_bytes = self.model_bytes();
        let raw_key_bytes = self.total_rows * 8;
        // Classic B+Tree internal separator overhead (~16B key+child ptr per 64-key leaf page)
        let btree_internal_est_bytes = distinct_keys.div_ceil(32) * 16 + 64;
        let ratio = if model_bytes > 0 && raw_key_bytes > 0 {
            (raw_key_bytes as f64) / (model_bytes as f64)
        } else {
            1.0
        };
        PgmIndexStats {
            total_rows: self.total_rows,
            distinct_keys,
            epsilon: self.epsilon,
            num_levels: self.levels.len(),
            leaf_segments,
            total_segments,
            max_observed_leaf_error: self.max_observed_leaf_error,
            model_bytes,
            raw_key_bytes,
            btree_internal_est_bytes,
            model_compression_vs_raw_keys: ratio,
            min_key: self.unique_keys.first().copied(),
            max_key: self.unique_keys.last().copied(),
        }
    }

    /// Predict the leaf segment index for `target` by descending `levels[H-1 .. 1]`,
    /// returning `(predicted_pos_in_unique_keys, levels_traversed, local_probes)`.
    fn locate_lower_bound(&self, target: i64) -> (usize, usize, usize, usize) {
        let u = self.unique_keys.len();
        if u == 0 {
            return (0, 0, 0, 0);
        }
        if target <= self.unique_keys[0] {
            return (0, 0, self.levels.len(), 1);
        }
        if target > self.unique_keys[u - 1] {
            return (u - 1, u, self.levels.len(), 1);
        }

        let mut probes = 0usize;
        // Start at top level (`levels.last()`)
        let top_idx = self.levels.len() - 1;
        let top = &self.levels[top_idx];
        let mut seg_idx = 0usize;
        for (i, s) in top.segments.iter().enumerate() {
            probes += 1;
            if s.key <= target {
                seg_idx = i;
            } else {
                break;
            }
        }

        // Descend upper levels (`top_idx` down to `1`)
        for lvl_i in (1..=top_idx).rev() {
            let cur_lvl = &self.levels[lvl_i];
            let child_lvl = &self.levels[lvl_i - 1];
            let child_n = child_lvl.segments.len();
            let seg_min = (cur_lvl.segments[seg_idx].intercept as usize).min(child_n - 1);
            let seg_max = cur_lvl
                .segments
                .get(seg_idx + 1)
                .map_or(child_n - 1, |ns| (ns.intercept as usize).min(child_n - 1))
                .max(seg_min);
            let pred = cur_lvl.segments[seg_idx]
                .predict(target, child_n)
                .clamp(seg_min, seg_max);
            let rad = cur_lvl.effective_radius;
            let lo_w = pred.saturating_sub(rad);
            let hi_w = (pred + rad + 1).min(child_n - 1);
            // Find last segment in `[lo_w..=hi_w]` with `segment.key <= target`
            let mut best = lo_w;
            for idx in lo_w..=hi_w {
                probes += 1;
                if child_lvl.segments[idx].key <= target {
                    best = idx;
                } else {
                    break;
                }
            }
            while best > 0 && child_lvl.segments[best].key > target {
                best -= 1;
                probes += 1;
            }
            while best + 1 < child_n && child_lvl.segments[best + 1].key <= target {
                best += 1;
                probes += 1;
            }
            seg_idx = best;
        }

        // Leaf level (`levels[0]`) predicts rank in `unique_keys`, clamped to `[i_m, i_{m+1}]`
        // (VLDB 2020 Prop. 1: preserves `<= epsilon` error across arbitrary empty key gaps!)
        let leaf = &self.levels[0];
        let leaf_min = (leaf.segments[seg_idx].intercept as usize).min(u - 1);
        let leaf_max = leaf
            .segments
            .get(seg_idx + 1)
            .map_or(u - 1, |ns| (ns.intercept as usize).min(u - 1))
            .max(leaf_min);
        let pred_pos = leaf.segments[seg_idx]
            .predict(target, u)
            .clamp(leaf_min, leaf_max);
        let rad = leaf.effective_radius;
        let mut lo_w = pred_pos.saturating_sub(rad);
        let mut hi_w = (pred_pos + rad).min(u - 1);

        // Guard window boundaries in case `target` sits outside `[lo_w, hi_w]`
        while lo_w > 0 && self.unique_keys[lo_w] >= target {
            lo_w = lo_w.saturating_sub(rad.max(1));
            probes += 1;
        }
        while hi_w + 1 < u && self.unique_keys[hi_w] < target {
            hi_w = (hi_w + rad.max(1)).min(u - 1);
            probes += 1;
        }

        // Binary search inside tiny cache-resident window `lo_w..=hi_w` (`<= 2 * epsilon` items!)
        let mut left = lo_w;
        let mut right = hi_w + 1;
        while left < right {
            probes += 1;
            let mid = left + ((right - left) >> 1);
            if self.unique_keys[mid] < target {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        (pred_pos, left, self.levels.len(), probes)
    }

    /// Execute an exact `[lo, hi]` inclusive range query in $O(\log_\varepsilon U + \log_2 \varepsilon)$ time!
    pub fn query_range(&self, lo: i64, hi: i64) -> PgmRangeQueryResult {
        if hi < lo || self.unique_keys.is_empty() {
            return PgmRangeQueryResult {
                lo,
                hi,
                matched_rows: 0,
                distinct_keys_matched: 0,
                sum_values: 0.0,
                min_matched_key: None,
                max_matched_key: None,
                predicted_lo_pos: 0,
                actual_lo_pos: 0,
                prediction_abs_error: 0,
                local_window_probes: 0,
                levels_traversed: self.levels.len(),
            };
        }

        let (pred_lo, start_u, lvls, probes_lo) = self.locate_lower_bound(lo);
        let err_lo = pred_lo.abs_diff(start_u.min(self.unique_keys.len().saturating_sub(1)));

        let end_u = if hi == i64::MAX {
            self.unique_keys.len()
        } else {
            let (_, ub, _, _) = self.locate_lower_bound(hi + 1);
            ub
        };

        if start_u >= end_u {
            return PgmRangeQueryResult {
                lo,
                hi,
                matched_rows: 0,
                distinct_keys_matched: 0,
                sum_values: 0.0,
                min_matched_key: None,
                max_matched_key: None,
                predicted_lo_pos: pred_lo,
                actual_lo_pos: start_u,
                prediction_abs_error: err_lo,
                local_window_probes: probes_lo,
                levels_traversed: lvls,
            };
        }

        let matched_rows = self.prefix_counts[end_u] - self.prefix_counts[start_u];
        let sum_values = self.prefix_sums[end_u] - self.prefix_sums[start_u];
        PgmRangeQueryResult {
            lo,
            hi,
            matched_rows,
            distinct_keys_matched: end_u - start_u,
            sum_values,
            min_matched_key: Some(self.unique_keys[start_u]),
            max_matched_key: Some(self.unique_keys[end_u - 1]),
            predicted_lo_pos: pred_lo,
            actual_lo_pos: start_u,
            prediction_abs_error: err_lo,
            local_window_probes: probes_lo,
            levels_traversed: lvls,
        }
    }

    /// Serialize `PgmIndex` into a bit-exact IEEE-754 little-endian `PGM1` + `CRC-32` binary blob.
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let seg_total: usize = self.levels.iter().map(|l| l.segments.len()).sum();
        let est_body = 6 * 8
            + self.unique_keys.len() * 8
            + self.prefix_counts.len() * 8
            + self.prefix_sums.len() * 8
            + self.levels.len() * 32
            + seg_total * 20;
        let mut body = Vec::with_capacity(est_body);
        body.extend_from_slice(&(self.epsilon as u64).to_le_bytes());
        body.extend_from_slice(&(self.total_rows as u64).to_le_bytes());
        body.extend_from_slice(&(self.max_observed_leaf_error as u64).to_le_bytes());

        body.extend_from_slice(&(self.unique_keys.len() as u64).to_le_bytes());
        for &k in &self.unique_keys {
            body.extend_from_slice(&k.to_le_bytes());
        }

        body.extend_from_slice(&(self.prefix_counts.len() as u64).to_le_bytes());
        for &c in &self.prefix_counts {
            body.extend_from_slice(&c.to_le_bytes());
        }

        body.extend_from_slice(&(self.prefix_sums.len() as u64).to_le_bytes());
        for &s in &self.prefix_sums {
            body.extend_from_slice(&s.to_bits().to_le_bytes());
        }

        body.extend_from_slice(&(self.levels.len() as u64).to_le_bytes());
        for lvl in &self.levels {
            body.extend_from_slice(&(lvl.epsilon as u64).to_le_bytes());
            body.extend_from_slice(&(lvl.effective_radius as u64).to_le_bytes());
            body.extend_from_slice(&(lvl.domain_len as u64).to_le_bytes());
            body.extend_from_slice(&(lvl.segments.len() as u64).to_le_bytes());
            for seg in &lvl.segments {
                body.extend_from_slice(&seg.key.to_le_bytes());
                body.extend_from_slice(&seg.slope.to_bits().to_le_bytes());
                body.extend_from_slice(&seg.intercept.to_le_bytes());
            }
        }

        let body_len_u32 = u32::try_from(body.len())
            .map_err(|_| "PGM1 payload exceeds 4 GiB envelope".to_string())?;
        let mut out = Vec::with_capacity(12 + body.len());
        out.extend_from_slice(PGM_MAGIC);
        out.extend_from_slice(&body_len_u32.to_le_bytes());
        out.extend_from_slice(&body);
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    /// Deserialize and verify a bit-exact `PGM1` + `CRC-32` binary blob.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 12 || &bytes[0..4] != PGM_MAGIC {
            return Err("invalid PGM1 magic header".to_string());
        }
        let body_len = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        if bytes.len() != 12 + body_len {
            return Err("truncated or trailing PGM1 payload".to_string());
        }
        let expected_crc = u32::from_le_bytes([
            bytes[8 + body_len],
            bytes[9 + body_len],
            bytes[10 + body_len],
            bytes[11 + body_len],
        ]);
        let actual_crc = crc32_ieee(&bytes[..8 + body_len]);
        if expected_crc != actual_crc {
            return Err("PGM1 CRC-32 checksum mismatch".to_string());
        }

        let body = &bytes[8..8 + body_len];
        let mut pos = 0usize;
        let read_u32 = |buf: &[u8], p: &mut usize| -> Result<u32, String> {
            let end = p.checked_add(4).ok_or_else(|| "PGM1 cursor overflow".to_string())?;
            let s = buf
                .get(*p..end)
                .ok_or_else(|| "unexpected EOF reading u32 in PGM1".to_string())?;
            *p = end;
            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        let read_u64 = |buf: &[u8], p: &mut usize| -> Result<u64, String> {
            let end = p.checked_add(8).ok_or_else(|| "PGM1 cursor overflow".to_string())?;
            let s = buf
                .get(*p..end)
                .ok_or_else(|| "unexpected EOF reading u64 in PGM1".to_string())?;
            *p = end;
            Ok(u64::from_le_bytes([
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
            ]))
        };
        let read_i64 = |buf: &[u8], p: &mut usize| -> Result<i64, String> {
            Ok(read_u64(buf, p)? as i64)
        };

        let epsilon = read_u64(body, &mut pos)? as usize;
        let total_rows = read_u64(body, &mut pos)? as usize;
        let max_observed_leaf_error = read_u64(body, &mut pos)? as usize;

        let uk_len = read_u64(body, &mut pos)? as usize;
        if uk_len.saturating_mul(8) > body.len().saturating_sub(pos) {
            return Err("corrupt unique_keys length in PGM1".to_string());
        }
        let mut unique_keys = Vec::with_capacity(uk_len);
        for _ in 0..uk_len {
            unique_keys.push(read_i64(body, &mut pos)?);
        }

        let pc_len = read_u64(body, &mut pos)? as usize;
        if pc_len.saturating_mul(8) > body.len().saturating_sub(pos) {
            return Err("corrupt prefix_counts length in PGM1".to_string());
        }
        let mut prefix_counts = Vec::with_capacity(pc_len);
        for _ in 0..pc_len {
            prefix_counts.push(read_u64(body, &mut pos)?);
        }

        let ps_len = read_u64(body, &mut pos)? as usize;
        if ps_len.saturating_mul(8) > body.len().saturating_sub(pos) {
            return Err("corrupt prefix_sums length in PGM1".to_string());
        }
        let mut prefix_sums = Vec::with_capacity(ps_len);
        for _ in 0..ps_len {
            prefix_sums.push(f64::from_bits(read_u64(body, &mut pos)?));
        }

        let lvl_len = read_u64(body, &mut pos)? as usize;
        if lvl_len.saturating_mul(32) > body.len().saturating_sub(pos) {
            return Err("corrupt levels length in PGM1".to_string());
        }
        let mut levels = Vec::with_capacity(lvl_len);
        for _ in 0..lvl_len {
            let l_eps = read_u64(body, &mut pos)? as usize;
            let l_rad = read_u64(body, &mut pos)? as usize;
            let l_dom = read_u64(body, &mut pos)? as usize;
            let seg_len = read_u64(body, &mut pos)? as usize;
            if seg_len.saturating_mul(20) > body.len().saturating_sub(pos) {
                return Err("corrupt segment count in PGM1".to_string());
            }
            let mut segments = Vec::with_capacity(seg_len);
            for _ in 0..seg_len {
                let key = read_i64(body, &mut pos)?;
                let slope = f64::from_bits(read_u64(body, &mut pos)?);
                let intercept = read_u32(body, &mut pos)?;
                segments.push(PgmSegment {
                    key,
                    slope,
                    intercept,
                });
            }
            levels.push(PgmLevel {
                epsilon: l_eps,
                effective_radius: l_rad,
                domain_len: l_dom,
                segments,
            });
        }

        if pos != body.len() {
            return Err("trailing unparsed bytes in PGM1 body".to_string());
        }

        Ok(Self {
            epsilon,
            total_rows,
            unique_keys,
            prefix_counts,
            prefix_sums,
            levels,
            max_observed_leaf_error,
        })
    }
}

fn crc32_ieee(bytes: &[u8]) -> u32 {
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

// ═════════════════════════════════════════════════════════════════════════════
// `DynamicPgmIndex` — Logarithmic LSM Learned Index (`VLDB 2020 §4`, `DPG1`)
// ═════════════════════════════════════════════════════════════════════════════

const DPGM_MAGIC: &[u8; 4] = b"DPG1";
const DYNAMIC_PGM_B0_CAP: usize = 64;

/// Signed $\mathbb{Z}$-set entry in `DynamicPgmIndex` (`net_rows` + `net_sum` for `key`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DynamicPgmEntry {
    pub key: i64,
    pub net_rows: i64,
    pub net_sum: f64,
}

/// One logarithmic level run $L_i$ (capacity $64 \cdot 2^i$ distinct keys) backed by a `PgmIndex`
/// rank locator and exact signed $\mathbb{Z}$-set prefix arrays (`prefix_net_rows`, `prefix_net_sums`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DynamicPgmLevelRun {
    pub level_idx: usize,
    pub pgm: PgmIndex,
    pub net_rows: Vec<i64>,
    pub net_sums: Vec<f64>,
    pub prefix_net_rows: Vec<i64>,
    pub prefix_net_sums: Vec<f64>,
}

impl DynamicPgmLevelRun {
    fn from_sorted_entries(level_idx: usize, entries: Vec<DynamicPgmEntry>, epsilon: usize) -> Self {
        let u = entries.len();
        let mut unique_keys = Vec::with_capacity(u);
        let mut net_rows = Vec::with_capacity(u);
        let mut net_sums = Vec::with_capacity(u);
        let mut prefix_net_rows = Vec::with_capacity(u + 1);
        let mut prefix_net_sums = Vec::with_capacity(u + 1);
        prefix_net_rows.push(0);
        prefix_net_sums.push(0.0);

        let mut acc_rows = 0i64;
        let mut acc_sum = 0.0f64;
        let mut acc_comp = 0.0f64;
        for e in entries {
            unique_keys.push(e.key);
            net_rows.push(e.net_rows);
            net_sums.push(e.net_sum);
            acc_rows += e.net_rows;
            let t = acc_sum + e.net_sum;
            if acc_sum.abs() >= e.net_sum.abs() {
                acc_comp += (acc_sum - t) + e.net_sum;
            } else {
                acc_comp += (e.net_sum - t) + acc_sum;
            }
            acc_sum = t;
            prefix_net_rows.push(acc_rows);
            prefix_net_sums.push(acc_sum + acc_comp);
        }

        let pgm = PgmIndex::build_key_locator(unique_keys, epsilon);
        Self {
            level_idx,
            pgm,
            net_rows,
            net_sums,
            prefix_net_rows,
            prefix_net_sums,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.pgm.unique_keys.len()
    }

    fn into_entries(self) -> Vec<DynamicPgmEntry> {
        let mut out = Vec::with_capacity(self.pgm.unique_keys.len());
        for ((k, r), s) in self
            .pgm
            .unique_keys
            .into_iter()
            .zip(self.net_rows)
            .zip(self.net_sums)
        {
            out.push(DynamicPgmEntry {
                key: k,
                net_rows: r,
                net_sum: s,
            });
        }
        out
    }

    #[inline]
    fn point_lookup(&self, key: i64) -> (i64, f64, usize) {
        let (_, idx, _, probes) = self.pgm.lower_bound_index(key);
        if idx < self.pgm.unique_keys.len() && self.pgm.unique_keys[idx] == key {
            (self.net_rows[idx], self.net_sums[idx], probes)
        } else {
            (0, 0.0, probes)
        }
    }
}

/// Statistics for a `DynamicPgmIndex`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DynamicPgmStats {
    pub epsilon: usize,
    pub live_rows: u64,
    pub b0_entries: usize,
    pub num_level_slots: usize,
    pub occupied_levels: usize,
    pub total_indexed_entries: usize,
    pub total_pla_segments: usize,
    pub total_inserts: u64,
    pub total_deletes: u64,
    pub cascade_merges: u64,
    pub model_bytes: usize,
    pub min_live_key: Option<i64>,
    pub max_live_key: Option<i64>,
}

/// Result of an exact `[lo, hi]` range query over a `DynamicPgmIndex`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DynamicPgmRangeResult {
    pub lo: i64,
    pub hi: i64,
    pub matched_rows: u64,
    pub sum_values: f64,
    pub min_matched_key: Option<i64>,
    pub max_matched_key: Option<i64>,
    pub levels_probed: usize,
    pub b0_entries_scanned: usize,
    pub total_window_probes: usize,
    pub level_spans_matched: usize,
}

/// Ferragina & Vinciguerra (`VLDB 2020 §4`) `DynamicPGM-Index` with signed $\mathbb{Z}$-set
/// prefix weights so live `insert`, `upsert_batch`, and `delete_key` run in $O(\log N)$ amortized
/// time while `[lo, hi]` `COUNT` + `SUM` range queries remain $O(\log N \cdot \log_\varepsilon N)$!
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DynamicPgmIndex {
    pub epsilon: usize,
    pub live_rows: u64,
    pub total_inserts: u64,
    pub total_deletes: u64,
    pub cascade_merges: u64,
    b0: Vec<DynamicPgmEntry>,
    levels: Vec<Option<DynamicPgmLevelRun>>,
}

fn merge_sorted_z_entries(
    left: &[DynamicPgmEntry],
    right: &[DynamicPgmEntry],
    drop_zero_rows_unconditionally: bool,
) -> Vec<DynamicPgmEntry> {
    let mut out = Vec::with_capacity(left.len() + right.len());
    let mut i = 0usize;
    let mut j = 0usize;
    while i < left.len() && j < right.len() {
        let a = left[i];
        let b = right[j];
        if a.key < b.key {
            if !(a.net_rows == 0 && (drop_zero_rows_unconditionally || a.net_sum == 0.0)) {
                out.push(a);
            }
            i += 1;
        } else if b.key < a.key {
            if !(b.net_rows == 0 && (drop_zero_rows_unconditionally || b.net_sum == 0.0)) {
                out.push(b);
            }
            j += 1;
        } else {
            let r = a.net_rows + b.net_rows;
            let s = if drop_zero_rows_unconditionally && r == 0 {
                0.0
            } else {
                a.net_sum + b.net_sum
            };
            if !(r == 0 && s == 0.0) {
                out.push(DynamicPgmEntry {
                    key: a.key,
                    net_rows: r,
                    net_sum: s,
                });
            }
            i += 1;
            j += 1;
        }
    }
    for &a in &left[i..] {
        if !(a.net_rows == 0 && (drop_zero_rows_unconditionally || a.net_sum == 0.0)) {
            out.push(a);
        }
    }
    for &b in &right[j..] {
        if !(b.net_rows == 0 && (drop_zero_rows_unconditionally || b.net_sum == 0.0)) {
            out.push(b);
        }
    }
    out
}

fn coalesce_pairs_to_entries(pairs: &[(i64, f64)]) -> Vec<DynamicPgmEntry> {
    if pairs.is_empty() {
        return Vec::new();
    }
    let already_sorted = pairs.windows(2).all(|w| w[0].0 <= w[1].0);
    let sorted_cow: std::borrow::Cow<'_, [(i64, f64)]> = if already_sorted {
        std::borrow::Cow::Borrowed(pairs)
    } else {
        let mut v = pairs.to_vec();
        v.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        std::borrow::Cow::Owned(v)
    };
    let mut out: Vec<DynamicPgmEntry> = Vec::new();
    let mut cur_k = sorted_cow[0].0;
    let mut cur_r = 0i64;
    let mut cur_s = 0.0f64;
    let mut cur_comp = 0.0f64;
    for &(k, v) in sorted_cow.iter() {
        if k != cur_k {
            out.push(DynamicPgmEntry {
                key: cur_k,
                net_rows: cur_r,
                net_sum: cur_s + cur_comp,
            });
            cur_k = k;
            cur_r = 0;
            cur_s = 0.0;
            cur_comp = 0.0;
        }
        cur_r += 1;
        let t = cur_s + v;
        if cur_s.abs() >= v.abs() {
            cur_comp += (cur_s - t) + v;
        } else {
            cur_comp += (v - t) + cur_s;
        }
        cur_s = t;
    }
    out.push(DynamicPgmEntry {
        key: cur_k,
        net_rows: cur_r,
        net_sum: cur_s + cur_comp,
    });
    out
}

#[inline]
fn level_capacity(level_idx: usize) -> usize {
    1usize
        .checked_shl(level_idx.min(48) as u32)
        .map_or(usize::MAX, |mul| DYNAMIC_PGM_B0_CAP.saturating_mul(mul))
}

#[inline]
fn target_level_for_len(len: usize) -> usize {
    let mut lvl = 0usize;
    while level_capacity(lvl) < len && lvl < 48 {
        lvl += 1;
    }
    lvl
}

impl DynamicPgmIndex {
    /// Construct an empty `DynamicPgmIndex` with PLA error bound `epsilon`.
    pub fn new(epsilon: usize) -> Self {
        Self {
            epsilon: epsilon.clamp(1, 4096),
            live_rows: 0,
            total_inserts: 0,
            total_deletes: 0,
            cascade_merges: 0,
            b0: Vec::with_capacity(DYNAMIC_PGM_B0_CAP + 1),
            levels: Vec::new(),
        }
    }

    /// Bulk-initialize a `DynamicPgmIndex` in $O(N \log N)$ (or $O(N)$ if sorted) directly into its
    /// natural logarithmic level run without cascading item-by-item.
    pub fn from_initial_pairs(pairs: &[(i64, f64)], epsilon: usize) -> Self {
        let eps = epsilon.clamp(1, 4096);
        if pairs.is_empty() {
            return Self::new(eps);
        }
        let entries = coalesce_pairs_to_entries(pairs);
        let n_rows = pairs.len() as u64;
        if entries.len() <= DYNAMIC_PGM_B0_CAP {
            return Self {
                epsilon: eps,
                live_rows: n_rows,
                total_inserts: n_rows,
                total_deletes: 0,
                cascade_merges: 0,
                b0: entries,
                levels: Vec::new(),
            };
        }
        let lvl = target_level_for_len(entries.len());
        let mut levels = vec![None; lvl + 1];
        levels[lvl] = Some(DynamicPgmLevelRun::from_sorted_entries(lvl, entries, eps));
        Self {
            epsilon: eps,
            live_rows: n_rows,
            total_inserts: n_rows,
            total_deletes: 0,
            cascade_merges: 0,
            b0: Vec::with_capacity(DYNAMIC_PGM_B0_CAP + 1),
            levels,
        }
    }

    #[inline]
    fn has_occupied_level_above(&self, lvl: usize) -> bool {
        self.levels
            .iter()
            .skip(lvl + 1)
            .any(|slot| slot.is_some())
    }

    fn apply_z_delta_to_b0(&mut self, key: i64, d_rows: i64, d_sum: f64) {
        if d_rows == 0 && d_sum == 0.0 {
            return;
        }
        match self.b0.binary_search_by_key(&key, |e| e.key) {
            Ok(pos) => {
                let nr = self.b0[pos].net_rows + d_rows;
                let ns = self.b0[pos].net_sum + d_sum;
                let no_older = !self.levels.iter().any(|s| s.is_some());
                if nr == 0 && (ns == 0.0 || no_older) {
                    self.b0.remove(pos);
                } else {
                    self.b0[pos].net_rows = nr;
                    self.b0[pos].net_sum = ns;
                }
            }
            Err(pos) => {
                self.b0.insert(
                    pos,
                    DynamicPgmEntry {
                        key,
                        net_rows: d_rows,
                        net_sum: d_sum,
                    },
                );
            }
        }
        if self.b0.len() > DYNAMIC_PGM_B0_CAP {
            let carry = std::mem::replace(
                &mut self.b0,
                Vec::with_capacity(DYNAMIC_PGM_B0_CAP + 1),
            );
            self.cascade_sorted_entries_from(0, carry);
        }
    }

    fn cascade_sorted_entries_from(&mut self, start_lvl: usize, mut carry: Vec<DynamicPgmEntry>) {
        if carry.is_empty() {
            return;
        }
        let mut lvl = start_lvl;
        loop {
            while self.levels.len() <= lvl {
                self.levels.push(None);
            }
            if let Some(existing_run) = self.levels[lvl].take() {
                let existing_entries = existing_run.into_entries();
                let drop_zero = !self.has_occupied_level_above(lvl);
                carry = merge_sorted_z_entries(&existing_entries, &carry, drop_zero);
                self.cascade_merges += 1;
                if carry.is_empty() {
                    return;
                }
                if carry.len() <= level_capacity(lvl) {
                    self.levels[lvl] =
                        Some(DynamicPgmLevelRun::from_sorted_entries(lvl, carry, self.epsilon));
                    return;
                }
                lvl += 1;
            } else if carry.len() <= level_capacity(lvl) {
                self.levels[lvl] =
                    Some(DynamicPgmLevelRun::from_sorted_entries(lvl, carry, self.epsilon));
                return;
            } else {
                lvl += 1;
            }
        }
    }

    /// Insert a single `(key, value)` observation in $O(\log N)$ amortized time.
    pub fn insert(&mut self, key: i64, value: f64) {
        self.live_rows = self.live_rows.saturating_add(1);
        self.total_inserts = self.total_inserts.saturating_add(1);
        self.apply_z_delta_to_b0(key, 1, value);
    }

    /// Insert a streaming batch of `(key, value)` pairs, coalescing and injecting at the matching
    /// logarithmic level $L_j$ (`VLDB 2020 §4` batch carry-cascade).
    pub fn upsert_batch(&mut self, pairs: &[(i64, f64)]) {
        if pairs.is_empty() {
            return;
        }
        if pairs.len() <= DYNAMIC_PGM_B0_CAP / 2 {
            for &(k, v) in pairs {
                self.insert(k, v);
            }
            return;
        }
        let n_new = pairs.len() as u64;
        self.live_rows = self.live_rows.saturating_add(n_new);
        self.total_inserts = self.total_inserts.saturating_add(n_new);

        let mut carry = coalesce_pairs_to_entries(pairs);
        let target_lvl = target_level_for_len(carry.len());
        // Fold `b0` and any younger levels `0..target_lvl` into `carry` first so younger-overrides-older
        // Z-set invariants and level capacities stay clean!
        if !self.b0.is_empty() {
            let b0_taken = std::mem::replace(
                &mut self.b0,
                Vec::with_capacity(DYNAMIC_PGM_B0_CAP + 1),
            );
            carry = merge_sorted_z_entries(&b0_taken, &carry, false);
        }
        let upper_fold = target_lvl.min(self.levels.len());
        for lvl in 0..upper_fold {
            if let Some(run) = self.levels[lvl].take() {
                let run_entries = run.into_entries();
                carry = merge_sorted_z_entries(&run_entries, &carry, false);
                self.cascade_merges += 1;
            }
        }
        let drop_lvl = target_level_for_len(carry.len());
        self.cascade_sorted_entries_from(drop_lvl, carry);
    }

    /// Query exact `(net_rows, net_sum)` for a single `key` across $B_0$ and all occupied `PgmIndex` runs.
    pub fn point_query(&self, key: i64) -> (i64, f64) {
        let mut rows = 0i64;
        let mut sum = 0.0f64;
        if let Ok(pos) = self.b0.binary_search_by_key(&key, |e| e.key) {
            rows += self.b0[pos].net_rows;
            sum += self.b0[pos].net_sum;
        }
        for run in self.levels.iter().flatten() {
            let (r, s, _) = run.point_lookup(key);
            rows += r;
            sum += s;
        }
        if rows <= 0 {
            (0, 0.0)
        } else {
            (rows, sum)
        }
    }

    /// Delete all live occurrences of `key` in $O(\log N \cdot \log_\varepsilon N)$ time by inserting
    /// a signed $\mathbb{Z}$-set retraction `(-cur_rows, -cur_sum)`, returning the deleted row count.
    pub fn delete_key(&mut self, key: i64) -> u64 {
        let (cur_rows, cur_sum) = self.point_query(key);
        if cur_rows <= 0 {
            return 0;
        }
        let removed = cur_rows as u64;
        self.live_rows = self.live_rows.saturating_sub(removed);
        self.total_deletes = self.total_deletes.saturating_add(removed);
        self.apply_z_delta_to_b0(key, -cur_rows, -cur_sum);
        removed
    }

    /// Compact $B_0$ and all occupied levels into a single zero-tombstone `PgmIndex` level run!
    pub fn compact(&mut self) {
        let mut acc: Vec<DynamicPgmEntry> = std::mem::replace(
            &mut self.b0,
            Vec::with_capacity(DYNAMIC_PGM_B0_CAP + 1),
        );
        let old_levels = std::mem::take(&mut self.levels);
        let mut merges = 0u64;
        for slot in old_levels {
            if let Some(run) = slot {
                let entries = run.into_entries();
                if acc.is_empty() {
                    acc = entries;
                } else {
                    acc = merge_sorted_z_entries(&entries, &acc, false);
                    merges += 1;
                }
            }
        }
        acc.retain(|e| e.net_rows > 0);
        self.cascade_merges = self.cascade_merges.saturating_add(merges);
        if acc.is_empty() {
            self.live_rows = 0;
            return;
        }
        self.live_rows = acc.iter().map(|e| e.net_rows.max(0) as u64).sum();
        let lvl = target_level_for_len(acc.len());
        self.levels = vec![None; lvl + 1];
        self.levels[lvl] = Some(DynamicPgmLevelRun::from_sorted_entries(
            lvl,
            acc,
            self.epsilon,
        ));
    }

    fn find_min_live_key_in_range(&self, mut cur_lo: i64, hi: i64) -> Option<i64> {
        loop {
            if cur_lo > hi {
                return None;
            }
            let mut best: Option<i64> = None;
            let b0_idx = self.b0.partition_point(|e| e.key < cur_lo);
            if let Some(e) = self.b0.get(b0_idx)
                && e.key <= hi
            {
                best = Some(e.key);
            }
            for run in self.levels.iter().flatten() {
                let (_, idx, _, _) = run.pgm.lower_bound_index(cur_lo);
                if let Some(&k) = run.pgm.unique_keys.get(idx)
                    && k <= hi
                {
                    best = Some(best.map_or(k, |b| b.min(k)));
                }
            }
            let cand = best?;
            if self.total_deletes == 0 || self.point_query(cand).0 > 0 {
                return Some(cand);
            }
            if cand == i64::MAX {
                return None;
            }
            cur_lo = cand + 1;
        }
    }

    fn find_max_live_key_in_range(&self, lo: i64, mut cur_hi: i64) -> Option<i64> {
        loop {
            if cur_hi < lo {
                return None;
            }
            let mut best: Option<i64> = None;
            let b0_end = self.b0.partition_point(|e| e.key <= cur_hi);
            if b0_end > 0 {
                let k = self.b0[b0_end - 1].key;
                if k >= lo {
                    best = Some(k);
                }
            }
            for run in self.levels.iter().flatten() {
                let end_u = if cur_hi == i64::MAX {
                    run.len()
                } else {
                    let (_, ub, _, _) = run.pgm.lower_bound_index(cur_hi + 1);
                    ub
                };
                if end_u > 0 {
                    let k = run.pgm.unique_keys[end_u - 1];
                    if k >= lo {
                        best = Some(best.map_or(k, |b| b.max(k)));
                    }
                }
            }
            let cand = best?;
            if self.total_deletes == 0 || self.point_query(cand).0 > 0 {
                return Some(cand);
            }
            if cand == i64::MIN {
                return None;
            }
            cur_hi = cand - 1;
        }
    }

    /// Execute an exact `[lo, hi]` inclusive range `COUNT + SUM` query in $O(\log N \cdot \log_\varepsilon N)$!
    pub fn query_range(&self, lo: i64, hi: i64) -> DynamicPgmRangeResult {
        if hi < lo || (self.b0.is_empty() && self.levels.iter().all(|s| s.is_none())) {
            return DynamicPgmRangeResult {
                lo,
                hi,
                matched_rows: 0,
                sum_values: 0.0,
                min_matched_key: None,
                max_matched_key: None,
                levels_probed: 0,
                b0_entries_scanned: 0,
                total_window_probes: 0,
                level_spans_matched: 0,
            };
        }

        let mut net_rows = 0i64;
        let mut net_sum = 0.0f64;
        let mut net_comp = 0.0f64;
        let mut add_comp = |val: f64| {
            let t = net_sum + val;
            if net_sum.abs() >= val.abs() {
                net_comp += (net_sum - t) + val;
            } else {
                net_comp += (val - t) + net_sum;
            }
            net_sum = t;
        };

        let b0_start = self.b0.partition_point(|e| e.key < lo);
        let b0_end = self.b0.partition_point(|e| e.key <= hi);
        let b0_scanned = b0_end.saturating_sub(b0_start);
        let mut spans_matched = b0_scanned;
        for e in &self.b0[b0_start..b0_end] {
            net_rows += e.net_rows;
            add_comp(e.net_sum);
        }

        let mut levels_probed = 0usize;
        let mut total_probes = 0usize;
        for run in self.levels.iter().flatten() {
            levels_probed += 1;
            let (_, start_u, _, p_lo) = run.pgm.lower_bound_index(lo);
            let (end_u, p_hi) = if hi == i64::MAX {
                (run.len(), 0usize)
            } else {
                let (_, ub, _, p) = run.pgm.lower_bound_index(hi + 1);
                (ub, p)
            };
            total_probes += p_lo + p_hi;
            if start_u < end_u {
                spans_matched += end_u - start_u;
                net_rows += run.prefix_net_rows[end_u] - run.prefix_net_rows[start_u];
                add_comp(run.prefix_net_sums[end_u] - run.prefix_net_sums[start_u]);
            }
        }

        if net_rows <= 0 {
            return DynamicPgmRangeResult {
                lo,
                hi,
                matched_rows: 0,
                sum_values: 0.0,
                min_matched_key: None,
                max_matched_key: None,
                levels_probed,
                b0_entries_scanned: b0_scanned,
                total_window_probes: total_probes,
                level_spans_matched: 0,
            };
        }

        let min_k = self.find_min_live_key_in_range(lo, hi);
        let max_k = self.find_max_live_key_in_range(lo, hi);

        DynamicPgmRangeResult {
            lo,
            hi,
            matched_rows: net_rows as u64,
            sum_values: net_sum + net_comp,
            min_matched_key: min_k,
            max_matched_key: max_k,
            levels_probed,
            b0_entries_scanned: b0_scanned,
            total_window_probes: total_probes,
            level_spans_matched: spans_matched,
        }
    }

    pub fn stats(&self) -> DynamicPgmStats {
        let mut occupied_levels = 0usize;
        let mut total_indexed_entries = self.b0.len();
        let mut total_pla_segments = 0usize;
        let mut model_bytes = 32 + self.b0.len() * 24;
        for run in self.levels.iter().flatten() {
            occupied_levels += 1;
            total_indexed_entries += run.len();
            let segs: usize = run.pgm.levels.iter().map(|l| l.segments.len()).sum();
            total_pla_segments += segs;
            model_bytes += run.pgm.model_bytes();
        }
        let (min_live_key, max_live_key) = if self.live_rows == 0 {
            (None, None)
        } else {
            (
                self.find_min_live_key_in_range(i64::MIN, i64::MAX),
                self.find_max_live_key_in_range(i64::MIN, i64::MAX),
            )
        };
        DynamicPgmStats {
            epsilon: self.epsilon,
            live_rows: self.live_rows,
            b0_entries: self.b0.len(),
            num_level_slots: self.levels.len(),
            occupied_levels,
            total_indexed_entries,
            total_pla_segments,
            total_inserts: self.total_inserts,
            total_deletes: self.total_deletes,
            cascade_merges: self.cascade_merges,
            model_bytes,
            min_live_key,
            max_live_key,
        }
    }

    /// Serialize `DynamicPgmIndex` into a bit-exact `DPG1` + `CRC-32` binary envelope.
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let mut body = Vec::new();
        body.extend_from_slice(&(self.epsilon as u64).to_le_bytes());
        body.extend_from_slice(&self.live_rows.to_le_bytes());
        body.extend_from_slice(&self.total_inserts.to_le_bytes());
        body.extend_from_slice(&self.total_deletes.to_le_bytes());
        body.extend_from_slice(&self.cascade_merges.to_le_bytes());

        body.extend_from_slice(&(self.b0.len() as u64).to_le_bytes());
        for e in &self.b0 {
            body.extend_from_slice(&e.key.to_le_bytes());
            body.extend_from_slice(&e.net_rows.to_le_bytes());
            body.extend_from_slice(&e.net_sum.to_bits().to_le_bytes());
        }

        body.extend_from_slice(&(self.levels.len() as u64).to_le_bytes());
        for slot in &self.levels {
            match slot {
                None => body.push(0u8),
                Some(run) => {
                    body.push(1u8);
                    body.extend_from_slice(&(run.level_idx as u64).to_le_bytes());
                    let pgm_bytes = run.pgm.to_bytes()?;
                    body.extend_from_slice(&(pgm_bytes.len() as u64).to_le_bytes());
                    body.extend_from_slice(&pgm_bytes);
                    body.extend_from_slice(&(run.net_rows.len() as u64).to_le_bytes());
                    for &r in &run.net_rows {
                        body.extend_from_slice(&r.to_le_bytes());
                    }
                    for &s in &run.net_sums {
                        body.extend_from_slice(&s.to_bits().to_le_bytes());
                    }
                }
            }
        }

        let body_len_u32 = u32::try_from(body.len())
            .map_err(|_| "DPG1 payload exceeds 4 GiB envelope".to_string())?;
        let mut out = Vec::with_capacity(12 + body.len());
        out.extend_from_slice(DPGM_MAGIC);
        out.extend_from_slice(&body_len_u32.to_le_bytes());
        out.extend_from_slice(&body);
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    /// Deserialize and verify a bit-exact `DPG1` + `CRC-32` binary envelope.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 12 || &bytes[0..4] != DPGM_MAGIC {
            return Err("invalid DPG1 magic header".to_string());
        }
        let body_len = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        if bytes.len() != 12 + body_len {
            return Err("truncated or trailing DPG1 payload".to_string());
        }
        let expected_crc = u32::from_le_bytes([
            bytes[8 + body_len],
            bytes[9 + body_len],
            bytes[10 + body_len],
            bytes[11 + body_len],
        ]);
        let actual_crc = crc32_ieee(&bytes[..8 + body_len]);
        if expected_crc != actual_crc {
            return Err("DPG1 CRC-32 checksum mismatch".to_string());
        }

        let body = &bytes[8..8 + body_len];
        let mut pos = 0usize;
        let read_u8 = |buf: &[u8], p: &mut usize| -> Result<u8, String> {
            let b = *buf
                .get(*p)
                .ok_or_else(|| "unexpected EOF reading u8 in DPG1".to_string())?;
            *p += 1;
            Ok(b)
        };
        let read_u64 = |buf: &[u8], p: &mut usize| -> Result<u64, String> {
            let end = p
                .checked_add(8)
                .ok_or_else(|| "DPG1 cursor overflow".to_string())?;
            let s = buf
                .get(*p..end)
                .ok_or_else(|| "unexpected EOF reading u64 in DPG1".to_string())?;
            *p = end;
            Ok(u64::from_le_bytes([
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
            ]))
        };

        let epsilon = read_u64(body, &mut pos)? as usize;
        let live_rows = read_u64(body, &mut pos)?;
        let total_inserts = read_u64(body, &mut pos)?;
        let total_deletes = read_u64(body, &mut pos)?;
        let cascade_merges = read_u64(body, &mut pos)?;

        let b0_len = read_u64(body, &mut pos)? as usize;
        if b0_len.saturating_mul(24) > body.len().saturating_sub(pos) {
            return Err("corrupt B0 length in DPG1".to_string());
        }
        let mut b0 = Vec::with_capacity(b0_len.max(DYNAMIC_PGM_B0_CAP + 1));
        for _ in 0..b0_len {
            let key = read_u64(body, &mut pos)? as i64;
            let net_rows = read_u64(body, &mut pos)? as i64;
            let net_sum = f64::from_bits(read_u64(body, &mut pos)?);
            b0.push(DynamicPgmEntry {
                key,
                net_rows,
                net_sum,
            });
        }

        let lvl_slots = read_u64(body, &mut pos)? as usize;
        if lvl_slots > body.len().saturating_sub(pos) {
            return Err("corrupt level slot count in DPG1".to_string());
        }
        let mut levels = Vec::with_capacity(lvl_slots);
        for _ in 0..lvl_slots {
            let tag = read_u8(body, &mut pos)?;
            match tag {
                0 => levels.push(None),
                1 => {
                    let level_idx = read_u64(body, &mut pos)? as usize;
                    let pgm_len = read_u64(body, &mut pos)? as usize;
                    let pgm_end = pos
                        .checked_add(pgm_len)
                        .ok_or_else(|| "DPG1 PGM slice overflow".to_string())?;
                    let pgm_slice = body
                        .get(pos..pgm_end)
                        .ok_or_else(|| "unexpected EOF reading embedded PGM1 in DPG1".to_string())?;
                    pos = pgm_end;
                    let pgm = PgmIndex::from_bytes(pgm_slice)?;
                    let u = read_u64(body, &mut pos)? as usize;
                    if u != pgm.unique_keys.len()
                        || u.saturating_mul(16) > body.len().saturating_sub(pos)
                    {
                        return Err("corrupt run entry count in DPG1".to_string());
                    }
                    let mut net_rows = Vec::with_capacity(u);
                    for _ in 0..u {
                        net_rows.push(read_u64(body, &mut pos)? as i64);
                    }
                    let mut net_sums = Vec::with_capacity(u);
                    for _ in 0..u {
                        net_sums.push(f64::from_bits(read_u64(body, &mut pos)?));
                    }
                    let mut prefix_net_rows = Vec::with_capacity(u + 1);
                    let mut prefix_net_sums = Vec::with_capacity(u + 1);
                    prefix_net_rows.push(0);
                    prefix_net_sums.push(0.0);
                    let mut acc_r = 0i64;
                    let mut acc_s = 0.0f64;
                    let mut acc_c = 0.0f64;
                    for (&r, &s) in net_rows.iter().zip(&net_sums) {
                        acc_r += r;
                        let t = acc_s + s;
                        if acc_s.abs() >= s.abs() {
                            acc_c += (acc_s - t) + s;
                        } else {
                            acc_c += (s - t) + acc_s;
                        }
                        acc_s = t;
                        prefix_net_rows.push(acc_r);
                        prefix_net_sums.push(acc_s + acc_c);
                    }
                    levels.push(Some(DynamicPgmLevelRun {
                        level_idx,
                        pgm,
                        net_rows,
                        net_sums,
                        prefix_net_rows,
                        prefix_net_sums,
                    }));
                }
                _ => return Err(format!("invalid level slot tag {tag} in DPG1")),
            }
        }

        if pos != body.len() {
            return Err("trailing unparsed bytes in DPG1 body".to_string());
        }

        Ok(Self {
            epsilon,
            live_rows,
            total_inserts,
            total_deletes,
            cascade_merges,
            b0,
            levels,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pgm_index_linear_and_nonlinear_exactness() {
        // Mix piecewise-linear arithmetic progressions, quadratic curvature, and duplicate runs
        let mut pairs = Vec::new();
        for i in 0..50_000i64 {
            let k = if i < 20_000 {
                1_000 + i * 7
            } else if i < 35_000 {
                200_000 + (i - 20_000) * (i - 20_000) / 16
            } else {
                18_000_000 + ((i - 35_000) / 5) * 13 // 5x duplicate runs!
            };
            pairs.push((k, (i % 97) as f64 * 1.25));
        }

        let idx = PgmIndex::build_with_values(&pairs, 32);
        let st = idx.stats();
        assert_eq!(st.total_rows, 50_000);
        assert!(st.max_observed_leaf_error <= 32);
        assert!(st.model_compression_vs_raw_keys > 25.0);

        for &(lo, hi) in &[
            (1_000i64, 50_000i64),
            (199_990, 500_000),
            (18_000_000, 18_005_000),
            (-500, 999),
            (1_000, 18_100_000),
        ] {
            let r = idx.query_range(lo, hi);
            let mut ref_cnt = 0u64;
            let mut ref_sum = 0.0f64;
            for &(k, v) in &pairs {
                if k >= lo && k <= hi {
                    ref_cnt += 1;
                    ref_sum += v;
                }
            }
            assert_eq!(r.matched_rows, ref_cnt, "count mismatch for [{lo}, {hi}]");
            assert!(
                (r.sum_values - ref_sum).abs() <= 1e-6,
                "sum mismatch for [{lo}, {hi}]: got {} vs {}",
                r.sum_values,
                ref_sum
            );
            assert!(r.prediction_abs_error <= 32);
        }

        let encoded = idx.to_bytes().unwrap_or_default();
        let restored = PgmIndex::from_bytes(&encoded).ok();
        assert_eq!(restored.as_ref(), Some(&idx));
    }

    #[test]
    fn test_dynamic_pgm_lsm_cascade_inserts_updates_deletes_and_dpg1_roundtrip() {
        use std::collections::BTreeMap;

        let mut oracle: BTreeMap<i64, (i64, f64)> = BTreeMap::new();
        let mut init_pairs = Vec::with_capacity(20_000);
        for i in 0..20_000i64 {
            let k = 10_000 + i * 11;
            let v = ((i % 113) as f64) * 0.75 + 1.0;
            init_pairs.push((k, v));
            let e = oracle.entry(k).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += v;
        }

        let mut dyn_idx = DynamicPgmIndex::from_initial_pairs(&init_pairs, 32);

        // Stream 3,500 out-of-order point inserts (including duplicate keys & negative keys)
        for j in 0..3_500i64 {
            let k = if j % 3 == 0 {
                10_000 + (j * 7) * 11 // duplicate of initial keys!
            } else if j % 3 == 1 {
                -50_000 + j * 19
            } else {
                500_000 + (3_500 - j) * 23
            };
            let v = ((j % 53) as f64) * 2.5;
            dyn_idx.insert(k, v);
            let e = oracle.entry(k).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += v;
        }

        // Batch-upsert 2,000 rows
        let mut batch = Vec::with_capacity(2_000);
        for b in 0..2_000i64 {
            let k = 50_000 + b * 5;
            let v = 12.25;
            batch.push((k, v));
            let e = oracle.entry(k).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += v;
        }
        dyn_idx.upsert_batch(&batch);

        // Delete 400 keys (some from initial L_k, some from batch, some with duplicates, then re-insert 50!)
        for d in 0..400i64 {
            let k = 10_000 + (d * 13) * 11;
            let removed = dyn_idx.delete_key(k);
            let expected_removed = oracle.remove(&k).map_or(0, |(c, _)| c as u64);
            assert_eq!(removed, expected_removed, "delete_key mismatch on {k}");
            if d < 50 {
                dyn_idx.insert(k, 99.5);
                oracle.insert(k, (1, 99.5));
            }
        }

        let verify_ranges = |idx: &DynamicPgmIndex| {
            for &(lo, hi) in &[
                (-100_000i64, 1_000_000i64),
                (10_000, 10_000 + 50 * 11),
                (49_995, 60_005),
                (-50_000, -1),
                (900_000, 999_999),
            ] {
                let got = idx.query_range(lo, hi);
                let mut ref_rows = 0u64;
                let mut ref_sum = 0.0f64;
                let mut ref_min: Option<i64> = None;
                let mut ref_max: Option<i64> = None;
                for (&k, &(c, s)) in oracle.range(lo..=hi) {
                    if c > 0 {
                        ref_rows += c as u64;
                        ref_sum += s;
                        ref_min = Some(ref_min.map_or(k, |m| m.min(k)));
                        ref_max = Some(ref_max.map_or(k, |m| m.max(k)));
                    }
                }
                assert_eq!(got.matched_rows, ref_rows, "rows mismatch on [{lo}, {hi}]");
                assert!(
                    (got.sum_values - ref_sum).abs() <= 1e-5,
                    "sum mismatch on [{lo}, {hi}]: got {} vs {}",
                    got.sum_values,
                    ref_sum
                );
                assert_eq!(got.min_matched_key, ref_min, "min_key mismatch on [{lo}, {hi}]");
                assert_eq!(got.max_matched_key, ref_max, "max_key mismatch on [{lo}, {hi}]");
            }
        };

        // Exact BEFORE compaction (multi-level + B0 + tombstones + re-inserts!)
        verify_ranges(&dyn_idx);

        // Bit-exact DPG1 round-trip + tamper rejection
        let mut wire = dyn_idx.to_bytes().expect("DPG1 encode");
        let restored = DynamicPgmIndex::from_bytes(&wire).expect("DPG1 decode");
        assert_eq!(restored, dyn_idx);
        verify_ranges(&restored);

        let mid = wire.len() / 2;
        wire[mid] ^= 0xA5;
        assert!(DynamicPgmIndex::from_bytes(&wire).is_err());

        // Exact AFTER full compaction (`occupied_levels == 1`, `b0_entries == 0`)
        dyn_idx.compact();
        let st = dyn_idx.stats();
        assert_eq!(st.b0_entries, 0);
        assert_eq!(st.occupied_levels, 1);
        verify_ranges(&dyn_idx);
    }
}
