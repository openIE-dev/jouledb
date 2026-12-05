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

// ============================================================================
// PVLDB 2020 §5 Multi-Dimensional Z-Order Learned PGM Spatial Index (`MPG1`)
// ============================================================================

const MPGM_WIRE_MAGIC: &[u8; 4] = b"MPG1";
const MORTON3D_MAX_COORD: u32 = (1u32 << 21) - 1;

#[inline]
fn spread_bits_3d_21(v: u32) -> u64 {
    let mut x = u64::from(v & MORTON3D_MAX_COORD);
    x = (x | (x << 32)) & 0x001f_0000_0000_ffff;
    x = (x | (x << 16)) & 0x001f_0000_ff00_00ff;
    x = (x | (x << 8)) & 0x100f_00f0_0f00_f00f;
    x = (x | (x << 4)) & 0x10c3_0c30_c30c_30c3;
    x = (x | (x << 2)) & 0x1249_2492_4924_9249;
    x
}

#[inline]
fn compact_bits_3d_21(mut x: u64) -> u32 {
    x &= 0x1249_2492_4924_9249;
    x = (x ^ (x >> 2)) & 0x10c3_0c30_c30c_30c3;
    x = (x ^ (x >> 4)) & 0x100f_00f0_0f00_f00f;
    x = (x ^ (x >> 8)) & 0x001f_0000_ff00_00ff;
    x = (x ^ (x >> 16)) & 0x001f_0000_0000_ffff;
    x = (x ^ (x >> 32)) & 0x0000_0000_001f_ffff;
    x as u32
}

/// Interleave three 21-bit unsigned coordinates `(qx, qy, qz)` into a 63-bit Morton Z-order key
/// (`qx` at bits $3b$, `qy` at bits $3b+1$, `qz` at bits $3b+2$; always fits in non-negative `i64`).
#[inline]
pub fn morton3d_encode(qx: u32, qy: u32, qz: u32) -> u64 {
    spread_bits_3d_21(qx) | (spread_bits_3d_21(qy) << 1) | (spread_bits_3d_21(qz) << 2)
}

/// Decode a 63-bit Morton Z-order key back into `(qx, qy, qz)` (`21` bits each).
#[inline]
pub fn morton3d_decode(code: u64) -> (u32, u32, u32) {
    (
        compact_bits_3d_21(code),
        compact_bits_3d_21(code >> 1),
        compact_bits_3d_21(code >> 2),
    )
}

/// Tropf–Herzog `BIGMIN` over a 63-bit 3D Morton Z-order curve:
/// Given `cur_code` outside `box_lo..=box_hi`, computes in $O(63)$ bit operations the **smallest
/// Morton key `>= cur_code`** whose decoded `(qx, qy, qz)` lies inside `[box_lo..=box_hi]`, or `None`
/// if no code `>= cur_code` intersects the query box.
#[inline]
pub fn morton3d_bigmin(cur_code: u64, box_lo: [u32; 3], box_hi: [u32; 3]) -> Option<u64> {
    let (px, py, pz) = morton3d_decode(cur_code);
    let pt = [px, py, pz];
    if pt[0] >= box_lo[0]
        && pt[0] <= box_hi[0]
        && pt[1] >= box_lo[1]
        && pt[1] <= box_hi[1]
        && pt[2] >= box_lo[2]
        && pt[2] <= box_hi[2]
    {
        return Some(cur_code);
    }

    let mut lo = box_lo;
    let mut hi = box_hi;
    let mut bigmin: Option<[u32; 3]> = None;

    for bit_pos in (0..21u32).rev() {
        let mask_bit = 1u32 << bit_pos;
        let low_ones = mask_bit - 1;
        // Iterate from MSB axis `2` (`qz`) down to `0` (`qx`) matching Morton bit order `3*bit_pos + d`!
        for d in (0..3usize).rev() {
            let c_b = (pt[d] >> bit_pos) & 1;
            let lo_b = (lo[d] >> bit_pos) & 1;
            let hi_b = (hi[d] >> bit_pos) & 1;
            match (c_b, lo_b, hi_b) {
                (0, 0, 0) | (1, 1, 1) => {}
                (0, 0, 1) => {
                    // `cur` goes into the `0`-subhalf; the `1`-subhalf starts at `(lo with bit=1, low bits=0)`
                    // which is strictly `> cur` on this highest diverging bit and still inside `[lo, hi]`!
                    let mut cand = lo;
                    cand[d] = (lo[d] & !low_ones) | mask_bit;
                    bigmin = Some(cand);
                    // Restrict active search box to the `0`-subhalf for deeper bits:
                    hi[d] = (hi[d] & !mask_bit) | low_ones;
                }
                (1, 0, 1) => {
                    // `cur` is in the `1`-subhalf; restrict `lo[d]` to the `1`-subhalf:
                    lo[d] = (lo[d] & !low_ones) | mask_bit;
                }
                (0, 1, 1) => {
                    // `cur` is strictly below `lo[d]` at this bit: `lo` itself is the minimal valid suffix!
                    return Some(morton3d_encode(lo[0], lo[1], lo[2]));
                }
                (1, 0, 0) => {
                    // `cur` exceeds `hi[d]` at this bit: return the most recent `bigmin` candidate!
                    return bigmin.map(|bm| morton3d_encode(bm[0], bm[1], bm[2]));
                }
                _ => return None,
            }
        }
    }
    bigmin.map(|bm| morton3d_encode(bm[0], bm[1], bm[2]))
}

#[inline]
fn quantize_axis_21(val: i64, min_v: i64, max_v: i64) -> u32 {
    if val <= min_v || min_v >= max_v {
        return 0;
    }
    if val >= max_v {
        let range = min_v.abs_diff(max_v);
        return if range <= u64::from(MORTON3D_MAX_COORD) {
            range as u32
        } else {
            MORTON3D_MAX_COORD
        };
    }
    let off = min_v.abs_diff(val);
    let range = min_v.abs_diff(max_v);
    if range <= u64::from(MORTON3D_MAX_COORD) {
        off as u32
    } else {
        (((off as u128) * u128::from(MORTON3D_MAX_COORD)) / (range as u128)) as u32
    }
}

/// Statistics for a built [`MultiDimPgmIndex`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiDimPgmStats {
    pub total_rows: usize,
    pub unique_morton_keys: usize,
    pub epsilon: usize,
    pub leaf_segments: usize,
    pub hierarchy_levels: usize,
    pub pgm_model_bytes: usize,
    pub bounding_box_min: [i64; 3],
    pub bounding_box_max: [i64; 3],
    pub model_compression_vs_raw_coords: f64,
}

/// Diagnostic & aggregate result for a 3D orthogonal range query over [`MultiDimPgmIndex`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiDimPgmQueryResult {
    pub x_range: [i64; 2],
    pub y_range: [i64; 2],
    pub z_range: [i64; 2],
    pub matched_rows: u64,
    pub sum_values: f64,
    pub morton_lo: u64,
    pub morton_hi: u64,
    pub candidate_points_inspected: usize,
    pub octant_bigmin_jumps: usize,
    pub rows_skipped_by_jumps: usize,
}

/// `PVLDB 2020 §5` Mapped 3D Morton Z-Order Learned `PGM-Index` (`MPG1`).
///
/// Maps arbitrary signed 3D integer coordinates `(x, y, z)` (such as `(lat_e6, lon_e6, epoch_s)`)
/// monotonically onto a 63-bit Morton Z-order curve, learns an $\varepsilon$-bounded shrinking-cone
/// PLA `PgmIndex` over the sorted Morton keys, and accelerates 3D orthogonal box queries via
/// Tropf–Herzog `BIGMIN` octant jump-ahead fused with $O(\log_\varepsilon N)$ learned rank jumps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiDimPgmIndex {
    pub epsilon: usize,
    pub min_bounds: [i64; 3],
    pub max_bounds: [i64; 3],
    pub pgm: PgmIndex,
    pub morton_keys: Vec<u64>,
    pub xs: Vec<i64>,
    pub ys: Vec<i64>,
    pub zs: Vec<i64>,
    pub values: Vec<f64>,
}

impl MultiDimPgmIndex {
    /// Build a 3D Z-order learned `MultiDimPgmIndex` from `(x, y, z, value)` points.
    pub fn build(points: &[(i64, i64, i64, f64)], epsilon: usize) -> Self {
        let eps = epsilon.max(1);
        if points.is_empty() {
            return Self {
                epsilon: eps,
                min_bounds: [0; 3],
                max_bounds: [0; 3],
                pgm: PgmIndex::build_with_values(&[], eps),
                morton_keys: Vec::new(),
                xs: Vec::new(),
                ys: Vec::new(),
                zs: Vec::new(),
                values: Vec::new(),
            };
        }

        let mut min_b = [i64::MAX; 3];
        let mut max_b = [i64::MIN; 3];
        for &(x, y, z, _) in points {
            min_b[0] = min_b[0].min(x);
            min_b[1] = min_b[1].min(y);
            min_b[2] = min_b[2].min(z);
            max_b[0] = max_b[0].max(x);
            max_b[1] = max_b[1].max(y);
            max_b[2] = max_b[2].max(z);
        }

        let mut tagged: Vec<(u64, i64, i64, i64, f64)> = points
            .iter()
            .map(|&(x, y, z, v)| {
                let qx = quantize_axis_21(x, min_b[0], max_b[0]);
                let qy = quantize_axis_21(y, min_b[1], max_b[1]);
                let qz = quantize_axis_21(z, min_b[2], max_b[2]);
                (morton3d_encode(qx, qy, qz), x, y, z, v)
            })
            .collect();
        tagged.sort_unstable_by(|a, b| (a.0, a.1, a.2, a.3).cmp(&(b.0, b.1, b.2, b.3)));

        let n = tagged.len();
        let mut morton_keys = Vec::with_capacity(n);
        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        let mut zs = Vec::with_capacity(n);
        let mut values = Vec::with_capacity(n);
        let mut pgm_pairs = Vec::with_capacity(n);
        for (mc, x, y, z, v) in tagged {
            morton_keys.push(mc);
            xs.push(x);
            ys.push(y);
            zs.push(z);
            values.push(v);
            pgm_pairs.push((mc as i64, v));
        }

        let pgm = PgmIndex::build_with_values(&pgm_pairs, eps);
        Self {
            epsilon: eps,
            min_bounds: min_b,
            max_bounds: max_b,
            pgm,
            morton_keys,
            xs,
            ys,
            zs,
            values,
        }
    }

    /// Model footprint & compression statistics for this 3D Z-order PGM index.
    pub fn stats(&self) -> MultiDimPgmStats {
        let p_st = self.pgm.stats();
        let raw_coord_bytes = (self.xs.len() * 24).max(1);
        let model_bytes = p_st.model_bytes.saturating_add(64);
        MultiDimPgmStats {
            total_rows: self.xs.len(),
            unique_morton_keys: p_st.distinct_keys,
            epsilon: self.epsilon,
            leaf_segments: p_st.leaf_segments,
            hierarchy_levels: p_st.num_levels,
            pgm_model_bytes: model_bytes,
            bounding_box_min: self.min_bounds,
            bounding_box_max: self.max_bounds,
            model_compression_vs_raw_coords: if self.xs.is_empty() {
                1.0
            } else {
                raw_coord_bytes as f64 / (model_bytes.max(1) as f64)
            },
        }
    }

    /// Map a Morton key `target` to the first row index `i` in `self.morton_keys` with `morton_keys[i] >= target`,
    /// using the learned `PgmIndex` `prefix_counts` table in $O(\log_\varepsilon U + \log_2 \varepsilon)$.
    #[inline]
    fn lower_bound_row_for_morton(&self, target: u64) -> usize {
        let (_, u_idx, _, _) = self.pgm.lower_bound_index(target as i64);
        if u_idx >= self.pgm.unique_keys.len() {
            self.morton_keys.len()
        } else {
            self.pgm.prefix_counts[u_idx] as usize
        }
    }

    /// Execute an exact 3D orthogonal box `[x_lo..=x_hi] × [y_lo..=y_hi] × [z_lo..=z_hi]` `COUNT + SUM` query
    /// using learned `PgmIndex` bracket prediction + Tropf–Herzog `BIGMIN` Z-order octant jumps!
    pub fn query_box(
        &self,
        x_range: (i64, i64),
        y_range: (i64, i64),
        z_range: (i64, i64),
    ) -> MultiDimPgmQueryResult {
        let (x_lo, x_hi) = x_range;
        let (y_lo, y_hi) = y_range;
        let (z_lo, z_hi) = z_range;
        let empty_res = |m_lo: u64, m_hi: u64| MultiDimPgmQueryResult {
            x_range: [x_lo, x_hi],
            y_range: [y_lo, y_hi],
            z_range: [z_lo, z_hi],
            matched_rows: 0,
            sum_values: 0.0,
            morton_lo: m_lo,
            morton_hi: m_hi,
            candidate_points_inspected: 0,
            octant_bigmin_jumps: 0,
            rows_skipped_by_jumps: 0,
        };

        if self.morton_keys.is_empty()
            || x_lo > x_hi
            || y_lo > y_hi
            || z_lo > z_hi
            || x_hi < self.min_bounds[0]
            || x_lo > self.max_bounds[0]
            || y_hi < self.min_bounds[1]
            || y_lo > self.max_bounds[1]
            || z_hi < self.min_bounds[2]
            || z_lo > self.max_bounds[2]
        {
            return empty_res(0, 0);
        }

        let cx_lo = x_lo.max(self.min_bounds[0]);
        let cx_hi = x_hi.min(self.max_bounds[0]);
        let cy_lo = y_lo.max(self.min_bounds[1]);
        let cy_hi = y_hi.min(self.max_bounds[1]);
        let cz_lo = z_lo.max(self.min_bounds[2]);
        let cz_hi = z_hi.min(self.max_bounds[2]);

        let box_qlo = [
            quantize_axis_21(cx_lo, self.min_bounds[0], self.max_bounds[0]),
            quantize_axis_21(cy_lo, self.min_bounds[1], self.max_bounds[1]),
            quantize_axis_21(cz_lo, self.min_bounds[2], self.max_bounds[2]),
        ];
        let box_qhi = [
            quantize_axis_21(cx_hi, self.min_bounds[0], self.max_bounds[0]),
            quantize_axis_21(cy_hi, self.min_bounds[1], self.max_bounds[1]),
            quantize_axis_21(cz_hi, self.min_bounds[2], self.max_bounds[2]),
        ];
        let morton_lo = morton3d_encode(box_qlo[0], box_qlo[1], box_qlo[2]);
        let morton_hi = morton3d_encode(box_qhi[0], box_qhi[1], box_qhi[2]);

        let start_row = self.lower_bound_row_for_morton(morton_lo);
        let end_row = if morton_hi >= (1u64 << 63) - 1 {
            self.morton_keys.len()
        } else {
            self.lower_bound_row_for_morton(morton_hi + 1)
        };
        if start_row >= end_row {
            return empty_res(morton_lo, morton_hi);
        }

        let mut matched_rows = 0u64;
        let mut sum = 0.0f64;
        let mut comp = 0.0f64;
        let mut inspected = 0usize;
        let mut jumps = 0usize;
        let mut skipped = 0usize;

        let mut i = start_row;
        while i < end_row {
            let mc = self.morton_keys[i];
            if mc > morton_hi {
                break;
            }
            inspected += 1;
            let x = self.xs[i];
            let y = self.ys[i];
            let z = self.zs[i];
            if x >= cx_lo && x <= cx_hi && y >= cy_lo && y <= cy_hi && z >= cz_lo && z <= cz_hi {
                matched_rows += 1;
                let v = self.values[i];
                let t = sum + v;
                if sum.abs() >= v.abs() {
                    comp += (sum - t) + v;
                } else {
                    comp += (v - t) + sum;
                }
                sum = t;
                i += 1;
                continue;
            }

            // If `mc` itself is outside the quantized Morton box `[box_qlo..=box_qhi]`, compute exact
            // Tropf–Herzog `BIGMIN` and jump over the dead Morton octant via the learned `PgmIndex`!
            let (qx, qy, qz) = morton3d_decode(mc);
            if qx < box_qlo[0]
                || qx > box_qhi[0]
                || qy < box_qlo[1]
                || qy > box_qhi[1]
                || qz < box_qlo[2]
                || qz > box_qhi[2]
            {
                let Some(next_mc) = morton3d_bigmin(mc, box_qlo, box_qhi) else {
                    skipped += end_row.saturating_sub(i + 1);
                    break;
                };
                if next_mc > morton_hi {
                    skipped += end_row.saturating_sub(i + 1);
                    break;
                }
                // Only invoke learned `PGM` rank jump when `i + 16` is still `< next_mc`!
                if i + 16 < end_row && self.morton_keys[i + 16] < next_mc {
                    let jumped = self.lower_bound_row_for_morton(next_mc).min(end_row);
                    if jumped > i + 1 {
                        jumps += 1;
                        skipped += jumped - (i + 1);
                        i = jumped;
                        continue;
                    }
                }
            }
            i += 1;
        }

        MultiDimPgmQueryResult {
            x_range: [x_lo, x_hi],
            y_range: [y_lo, y_hi],
            z_range: [z_lo, z_hi],
            matched_rows,
            sum_values: sum + comp,
            morton_lo,
            morton_hi,
            candidate_points_inspected: inspected,
            octant_bigmin_jumps: jumps,
            rows_skipped_by_jumps: skipped,
        }
    }

    /// Serialize into self-framing `MPG1` + `CRC-32` bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let pgm_bytes = self.pgm.to_bytes()?;
        let n = self.morton_keys.len();
        let mut body = Vec::with_capacity(80 + pgm_bytes.len() + n * 40);
        body.extend_from_slice(&(self.epsilon as u64).to_le_bytes());
        for d in 0..3 {
            body.extend_from_slice(&self.min_bounds[d].to_le_bytes());
        }
        for d in 0..3 {
            body.extend_from_slice(&self.max_bounds[d].to_le_bytes());
        }
        body.extend_from_slice(&(pgm_bytes.len() as u64).to_le_bytes());
        body.extend_from_slice(&pgm_bytes);
        body.extend_from_slice(&(n as u64).to_le_bytes());
        for &mc in &self.morton_keys {
            body.extend_from_slice(&mc.to_le_bytes());
        }
        for &x in &self.xs {
            body.extend_from_slice(&x.to_le_bytes());
        }
        for &y in &self.ys {
            body.extend_from_slice(&y.to_le_bytes());
        }
        for &z in &self.zs {
            body.extend_from_slice(&z.to_le_bytes());
        }
        for &v in &self.values {
            body.extend_from_slice(&v.to_bits().to_le_bytes());
        }

        let crc = crc32_ieee(&body);
        let mut out = Vec::with_capacity(12 + body.len());
        out.extend_from_slice(MPGM_WIRE_MAGIC);
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        Ok(out)
    }

    /// Deserialize from `MPG1` + `CRC-32` bytes, rejecting tampered or truncated payloads.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 12 || &bytes[0..4] != MPGM_WIRE_MAGIC {
            return Err("invalid MPG1 magic header".to_string());
        }
        let expected_crc = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let body_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        if bytes.len() != 12 + body_len {
            return Err(format!(
                "MPG1 payload length mismatch: expected {}, got {}",
                12 + body_len,
                bytes.len()
            ));
        }
        let body = &bytes[12..];
        let actual_crc = crc32_ieee(body);
        if actual_crc != expected_crc {
            return Err(format!(
                "MPG1 CRC32 mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
            ));
        }

        let read_u64 = |buf: &[u8], pos: &mut usize| -> Result<u64, String> {
            let s = buf
                .get(*pos..*pos + 8)
                .ok_or_else(|| "unexpected EOF in MPG1 body".to_string())?;
            *pos += 8;
            Ok(u64::from_le_bytes([
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
            ]))
        };

        let mut pos = 0usize;
        let epsilon = (read_u64(body, &mut pos)? as usize).max(1);
        let mut min_bounds = [0i64; 3];
        let mut max_bounds = [0i64; 3];
        for slot in &mut min_bounds {
            *slot = read_u64(body, &mut pos)? as i64;
        }
        for slot in &mut max_bounds {
            *slot = read_u64(body, &mut pos)? as i64;
        }
        let pgm_len = read_u64(body, &mut pos)? as usize;
        let pgm_end = pos
            .checked_add(pgm_len)
            .ok_or_else(|| "MPG1 PGM slice overflow".to_string())?;
        let pgm_slice = body
            .get(pos..pgm_end)
            .ok_or_else(|| "unexpected EOF reading PGM1 inside MPG1".to_string())?;
        pos = pgm_end;
        let pgm = PgmIndex::from_bytes(pgm_slice)?;

        let n = read_u64(body, &mut pos)? as usize;
        let needed = n
            .checked_mul(40)
            .ok_or_else(|| "MPG1 point count overflow".to_string())?;
        if body.len().saturating_sub(pos) != needed {
            return Err("corrupt MPG1 point arrays length".to_string());
        }
        let mut morton_keys = Vec::with_capacity(n);
        for _ in 0..n {
            morton_keys.push(read_u64(body, &mut pos)?);
        }
        let mut xs = Vec::with_capacity(n);
        for _ in 0..n {
            xs.push(read_u64(body, &mut pos)? as i64);
        }
        let mut ys = Vec::with_capacity(n);
        for _ in 0..n {
            ys.push(read_u64(body, &mut pos)? as i64);
        }
        let mut zs = Vec::with_capacity(n);
        for _ in 0..n {
            zs.push(read_u64(body, &mut pos)? as i64);
        }
        let mut values = Vec::with_capacity(n);
        for _ in 0..n {
            values.push(f64::from_bits(read_u64(body, &mut pos)?));
        }

        Ok(Self {
            epsilon,
            min_bounds,
            max_bounds,
            pgm,
            morton_keys,
            xs,
            ys,
            zs,
            values,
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

    #[test]
    fn test_multidim_pgm_3d_morton_bigmin_and_mpg1_roundtrip() {
        for &(qx, qy, qz) in &[
            (0u32, 0u32, 0u32),
            (MORTON3D_MAX_COORD, MORTON3D_MAX_COORD, MORTON3D_MAX_COORD),
            (123_456, 654_321, 2_000_001),
            (1, 0, 2_097_151),
        ] {
            let mc = morton3d_encode(qx, qy, qz);
            assert_eq!(morton3d_decode(mc), (qx, qy, qz));
        }

        // Verify Tropf-Herzog BIGMIN exactness against exhaustive small 3D lattice `[0..16]^3`
        let lo = [3u32, 5, 2];
        let hi = [9u32, 12, 11];
        for cur in 0..4096u64 {
            let got = morton3d_bigmin(cur, lo, hi);
            let expected = (cur..4096).find(|&c| {
                let (x, y, z) = morton3d_decode(c);
                x >= lo[0] && x <= hi[0] && y >= lo[1] && y <= hi[1] && z >= lo[2] && z <= hi[2]
            });
            assert_eq!(got, expected, "BIGMIN mismatch at cur={cur}");
        }

        // Build 30,000-point 3D spatiotemporal cloud (with negative coords, clustered cities, & large span)
        let mut pts = Vec::with_capacity(30_000);
        for i in 0..30_000i64 {
            let cluster = i % 5;
            let x = match cluster {
                0 => -122_419_400 + (i * 37 % 40_000),
                1 => -74_006_000 + (i * 53 % 45_000),
                2 => -2_352_200 + (i * 29 % 30_000),
                3 => 139_691_700 + (i * 41 % 50_000),
                _ => -180_000_000 + (i * 12_007),
            };
            let y = match cluster {
                0 => 37_774_900 + (i * 19 % 35_000),
                1 => 40_712_800 + (i * 23 % 35_000),
                2 => 48_856_600 + (i * 31 % 30_000),
                3 => 35_689_500 + (i * 43 % 40_000),
                _ => -90_000_000 + (i * 6_007),
            };
            let z = 1_700_000_000 + (i * 97 % 86_400);
            let v = ((i % 251) as f64) * 1.5 + 0.25;
            pts.push((x, y, z, v));
        }

        let idx = MultiDimPgmIndex::build(&pts, 32);
        let st = idx.stats();
        assert_eq!(st.total_rows, 30_000);
        assert!(st.model_compression_vs_raw_coords > 50.0);

        for &(xr, yr, zr) in &[
            (
                (-74_010_000i64, -73_960_000i64),
                (40_710_000i64, 40_750_000i64),
                (1_700_010_000i64, 1_700_050_000i64),
            ),
            (
                (-125_000_000, -70_000_000),
                (35_000_000, 42_000_000),
                (1_700_000_000, 1_700_030_000),
            ),
            (
                (139_690_000, 139_750_000),
                (35_680_000, 35_740_000),
                (1_700_020_000, 1_700_080_000),
            ),
            ((900_000_000, 950_000_000), (0, 100), (0, 100)),
        ] {
            let res = idx.query_box(xr, yr, zr);
            let mut ref_cnt = 0u64;
            let mut ref_sum = 0.0f64;
            for &(x, y, z, v) in &pts {
                if x >= xr.0
                    && x <= xr.1
                    && y >= yr.0
                    && y <= yr.1
                    && z >= zr.0
                    && z <= zr.1
                {
                    ref_cnt += 1;
                    ref_sum += v;
                }
            }
            assert_eq!(res.matched_rows, ref_cnt);
            assert!((res.sum_values - ref_sum).abs() <= 1e-5);
        }

        let mut wire = idx.to_bytes().expect("MPG1 encode");
        let restored = MultiDimPgmIndex::from_bytes(&wire).expect("MPG1 decode");
        assert_eq!(restored, idx);
        wire[20] ^= 0x5A;
        assert!(MultiDimPgmIndex::from_bytes(&wire).is_err());
    }

    #[test]
    fn test_flood_index_anisotropic_queries_and_jfld_roundtrip() {
        let mut pts = Vec::with_capacity(24_000);
        for i in 0..24_000i64 {
            let tenant_region = (i * 17 + 3) % 64; // 0..=63
            let service_tier = ((i / 64) * 11 + 5) % 32; // 0..=31
            let ts = 1_700_000_000_000i64 + i * 1_000; // sorted high-cardinality dimension
            let val = ((i % 128) as f64) * 0.25 + 0.5;
            pts.push((tenant_region, service_tier, ts, val));
        }

        let flood = FloodIndex::build(&pts, 16, 16, None, 32);
        let st = flood.stats();
        assert_eq!(st.total_rows, 24_000);
        assert_eq!(st.sort_axis, 2); // auto-selects high-cardinality `ts` axis!
        assert_eq!(st.grid_bins, [16, 16]);
        assert!(st.model_compression_vs_raw_points > 30.0);

        // Include anisotropic 1D-thin, full-grid, multi-cell, & disjoint boxes + duplicate-key stress
        for &(xr, yr, zr) in &[
            ((10, 18), (0, 31), (1_700_005_000_000, 1_700_018_000_000)),
            ((0, 63), (8, 8), (1_700_000_000_000, 1_700_023_999_000)),
            ((3, 55), (2, 28), (1_700_002_000_000, 1_700_020_000_000)),
            ((900, 999), (0, 10), (1_700_000_000_000, 1_700_024_000_000)),
            ((16, 15), (0, 31), (0, i64::MAX)),
        ] {
            let res = flood.query_box(xr, yr, zr);
            let mut ref_cnt = 0u64;
            let mut ref_sum = 0.0f64;
            for &(x, y, z, v) in &pts {
                if x >= xr.0 && x <= xr.1 && y >= yr.0 && y <= yr.1 && z >= zr.0 && z <= zr.1 {
                    ref_cnt += 1;
                    ref_sum += v;
                }
            }
            assert_eq!(res.matched_rows, ref_cnt);
            assert!((res.sum_values - ref_sum).abs() <= 1e-6);
        }

        let mut wire = flood.to_bytes().expect("JFLD encode");
        let restored = FloodIndex::from_bytes(&wire).expect("JFLD decode");
        assert_eq!(restored, flood);
        wire[16] ^= 0x5A;
        assert!(FloodIndex::from_bytes(&wire).is_err());
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// `FloodIndex` — Learning Multi-Dimensional Indexes (`SIGMOD 2020`, `JFLD\x01`)
// ═════════════════════════════════════════════════════════════════════════════

const JFLD_WIRE_MAGIC: &[u8; 5] = b"JFLD\x01";

/// Per-cell bounding-box, sort-key PLA model, and aggregate metadata for [`FloodIndex`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FloodCellMeta {
    pub start: u32,
    pub len: u32,
    pub psum_start: u32,
    pub min_g0: i64,
    pub max_g0: i64,
    pub min_g1: i64,
    pub max_g1: i64,
    pub min_s: i64,
    pub max_s: i64,
    pub cell_sum: f64,
    pub pla_level: PgmLevel,
}

/// Statistics for a built [`FloodIndex`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FloodIndexStats {
    pub total_rows: usize,
    pub sort_axis: u8,
    pub grid_axes: [u8; 2],
    pub grid_bins: [usize; 2],
    pub total_cells: usize,
    pub non_empty_cells: usize,
    pub epsilon: usize,
    pub total_pla_segments: usize,
    pub max_observed_pla_error: usize,
    pub model_only_bytes: usize,
    pub serialized_bytes: usize,
    pub raw_point_bytes: usize,
    pub model_compression_vs_raw_points: f64,
}

/// Exact aggregate & pruning telemetry for a 3D box query over [`FloodIndex`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FloodQueryResult {
    pub x_range: [i64; 2],
    pub y_range: [i64; 2],
    pub z_range: [i64; 2],
    pub matched_rows: u64,
    pub sum_values: f64,
    pub cells_visited: usize,
    pub cells_full_covered: usize,
    pub cells_sort_sliced_o1: usize,
    pub cells_skipped: usize,
    pub pla_window_probes: usize,
    pub points_scanned: usize,
}

/// `SIGMOD 2020 Flood` Learned Multi-Dimensional Grid + Piecewise-Linear Index (`JFLD\x01`).
///
/// Selects the highest-cardinality sort dimension `s` automatically (or uses an explicit axis),
/// partitions the remaining 2 dimensions via quantile-learned grid splitters `(B0 × B1)`,
/// sorts each physical cell by `s`, and accelerates in-cell range slicing with a shrinking-cone
/// `PgmLevel` PLA model + cell-local $O(1)$ prefix sums (`0.0` drift vs SQL 3D `BETWEEN`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FloodIndex {
    pub sort_axis: u8,
    pub grid_bins: [usize; 2],
    pub epsilon: usize,
    pub total_rows: usize,
    pub splitters_0: Vec<i64>,
    pub splitters_1: Vec<i64>,
    pub cells: Vec<FloodCellMeta>,
    pub sort_keys: Vec<i64>,
    pub g0_vals: Vec<i64>,
    pub g1_vals: Vec<i64>,
    pub values: Vec<f64>,
    pub cell_prefix_sums: Vec<f64>,
    pub max_observed_pla_error: usize,
}

#[inline]
fn neumaier_step(sum: &mut f64, comp: &mut f64, val: f64) {
    let t = *sum + val;
    if sum.abs() >= val.abs() {
        *comp += (*sum - t) + val;
    } else {
        *comp += (val - t) + *sum;
    }
    *sum = t;
}

#[inline]
fn flood_grid_axes(sort_axis: u8) -> (usize, usize, usize) {
    match sort_axis % 3 {
        0 => (0, 1, 2),
        1 => (1, 0, 2),
        _ => (2, 0, 1),
    }
}

fn compute_quantile_splitters(sorted_vals: &[i64], bins: usize) -> Vec<i64> {
    if bins <= 1 || sorted_vals.is_empty() {
        return Vec::new();
    }
    let n = sorted_vals.len();
    let mut splitters = Vec::with_capacity(bins - 1);
    for b in 1..bins {
        let idx = ((b * n) / bins).min(n - 1);
        splitters.push(sorted_vals[idx]);
    }
    splitters
}

#[inline]
fn locate_pla_range_in_slice(
    slice: &[i64],
    pla: &PgmLevel,
    s_lo: i64,
    s_hi: i64,
) -> (usize, usize, usize) {
    let n = slice.len();
    if n == 0 || s_lo > s_hi || s_hi < slice[0] || s_lo > slice[n - 1] {
        return (n, n, 1);
    }
    if pla.segments.is_empty() || n <= 2 * pla.epsilon.max(1) {
        let lo = slice.partition_point(|&k| k < s_lo);
        let hi = lo + slice[lo..].partition_point(|&k| k <= s_hi);
        let probes = (n.ilog2() as usize + 1).saturating_mul(2);
        return (lo, hi, probes);
    }

    let rad = pla.effective_radius.max(pla.epsilon).max(1);
    let mut probes = 0usize;

    let lo = if s_lo <= slice[0] {
        0
    } else {
        let seg_idx = pla.segments.partition_point(|seg| seg.key <= s_lo).saturating_sub(1);
        probes += pla.segments.len().ilog2() as usize + 1;
        let pred = pla.segments[seg_idx].predict(s_lo, n);
        let mut w_lo = pred.saturating_sub(rad);
        let mut w_hi = pred.saturating_add(rad + 1).min(n);
        let mut step = 1usize;
        while w_lo > 0 && slice[w_lo] >= s_lo {
            w_hi = (w_lo + 1).min(n);
            w_lo = w_lo.saturating_sub(step);
            step = step.saturating_mul(2);
            probes += 1;
        }
        step = 1usize;
        while w_hi < n && slice[w_hi.saturating_sub(1)] < s_lo {
            w_lo = w_hi.saturating_sub(1);
            w_hi = w_hi.saturating_add(step).min(n);
            step = step.saturating_mul(2);
            probes += 1;
        }
        probes += ((w_hi - w_lo).max(1).ilog2() as usize) + 1;
        w_lo + slice[w_lo..w_hi].partition_point(|&k| k < s_lo)
    };

    let hi = if lo >= n || s_hi < slice[lo] {
        lo
    } else if s_hi >= slice[n - 1] {
        n
    } else {
        let seg_idx = pla.segments.partition_point(|seg| seg.key <= s_hi).saturating_sub(1);
        probes += pla.segments.len().ilog2() as usize + 1;
        let pred = pla.segments[seg_idx].predict(s_hi, n).max(lo);
        let mut w_lo = pred.saturating_sub(rad).max(lo);
        let mut w_hi = pred.saturating_add(rad + 1).min(n);
        let mut step = 1usize;
        while w_lo > lo && slice[w_lo] > s_hi {
            w_hi = (w_lo + 1).min(n);
            w_lo = w_lo.saturating_sub(step).max(lo);
            step = step.saturating_mul(2);
            probes += 1;
        }
        step = 1usize;
        while w_hi < n && slice[w_hi.saturating_sub(1)] <= s_hi {
            w_lo = w_hi.saturating_sub(1).max(lo);
            w_hi = w_hi.saturating_add(step).min(n);
            step = step.saturating_mul(2);
            probes += 1;
        }
        probes += ((w_hi - w_lo).max(1).ilog2() as usize) + 1;
        w_lo + slice[w_lo..w_hi].partition_point(|&k| k <= s_hi)
    };

    (lo, hi, probes)
}

impl FloodIndex {
    /// Build a `SIGMOD 2020 Flood` 2D quantile grid + 1D PLA learned multi-dimensional index.
    pub fn build(
        points: &[(i64, i64, i64, f64)],
        grid_bins_0: usize,
        grid_bins_1: usize,
        sort_axis: Option<u8>,
        epsilon: usize,
    ) -> Self {
        let b0 = grid_bins_0.clamp(1, 256);
        let b1 = grid_bins_1.clamp(1, 256);
        let eps = epsilon.clamp(1, 4096);
        let n = points.len();
        let chosen_sort_axis = match sort_axis {
            Some(ax) => ax % 3,
            None => {
                if n == 0 {
                    2
                } else {
                    let step = (n / 2048).max(1);
                    let mut best_ax = 2u8;
                    let mut best_score = (0usize, 0u128);
                    for d in 0..3u8 {
                        let mut sample = Vec::with_capacity(n.div_ceil(step));
                        let mut lo = i64::MAX;
                        let mut hi = i64::MIN;
                        for &(x, y, z, _) in points.iter().step_by(step) {
                            let v = match d {
                                0 => x,
                                1 => y,
                                _ => z,
                            };
                            lo = lo.min(v);
                            hi = hi.max(v);
                            sample.push(v);
                        }
                        sample.sort_unstable();
                        sample.dedup();
                        let score = (sample.len(), u128::from(lo.abs_diff(hi)));
                        if score > best_score {
                            best_score = score;
                            best_ax = d;
                        }
                    }
                    best_ax
                }
            }
        };

        let (_, ax_g0, ax_g1) = flood_grid_axes(chosen_sort_axis);
        let total_cells = b0 * b1;
        if n == 0 {
            let empty_cells = (0..total_cells)
                .map(|_| FloodCellMeta {
                    start: 0,
                    len: 0,
                    psum_start: 0,
                    min_g0: 0,
                    max_g0: 0,
                    min_g1: 0,
                    max_g1: 0,
                    min_s: 0,
                    max_s: 0,
                    cell_sum: 0.0,
                    pla_level: PgmLevel {
                        epsilon: eps,
                        effective_radius: 0,
                        domain_len: 0,
                        segments: Vec::new(),
                    },
                })
                .collect();
            return Self {
                sort_axis: chosen_sort_axis,
                grid_bins: [b0, b1],
                epsilon: eps,
                total_rows: 0,
                splitters_0: Vec::new(),
                splitters_1: Vec::new(),
                cells: empty_cells,
                sort_keys: Vec::new(),
                g0_vals: Vec::new(),
                g1_vals: Vec::new(),
                values: Vec::new(),
                cell_prefix_sums: Vec::new(),
                max_observed_pla_error: 0,
            };
        }

        let pick_axis = |pt: &(i64, i64, i64, f64), ax: usize| -> i64 {
            match ax {
                0 => pt.0,
                1 => pt.1,
                _ => pt.2,
            }
        };
        let sort_ax_idx = usize::from(chosen_sort_axis);

        let mut col_g0 = Vec::with_capacity(n);
        let mut col_g1 = Vec::with_capacity(n);
        for pt in points {
            col_g0.push(pick_axis(pt, ax_g0));
            col_g1.push(pick_axis(pt, ax_g1));
        }
        col_g0.sort_unstable();
        col_g1.sort_unstable();
        let splitters_0 = compute_quantile_splitters(&col_g0, b0);
        let splitters_1 = compute_quantile_splitters(&col_g1, b1);

        let mut buckets: Vec<Vec<(i64, i64, i64, f64)>> =
            vec![Vec::new(); total_cells];
        for pt in points {
            let g0 = pick_axis(pt, ax_g0);
            let g1 = pick_axis(pt, ax_g1);
            let sk = pick_axis(pt, sort_ax_idx);
            let c0 = splitters_0.partition_point(|&sp| sp < g0).min(b0 - 1);
            let c1 = splitters_1.partition_point(|&sp| sp < g1).min(b1 - 1);
            buckets[c0 * b1 + c1].push((sk, g0, g1, pt.3));
        }

        let mut sort_keys = Vec::with_capacity(n);
        let mut g0_vals = Vec::with_capacity(n);
        let mut g1_vals = Vec::with_capacity(n);
        let mut values = Vec::with_capacity(n);
        let mut cell_prefix_sums = Vec::with_capacity(n + total_cells);
        let mut cells = Vec::with_capacity(total_cells);
        let mut max_pla_err = 0usize;

        for mut bucket in buckets {
            let start = sort_keys.len() as u32;
            let len = bucket.len() as u32;
            let psum_start = cell_prefix_sums.len() as u32;
            if bucket.is_empty() {
                cells.push(FloodCellMeta {
                    start,
                    len: 0,
                    psum_start,
                    min_g0: 0,
                    max_g0: 0,
                    min_g1: 0,
                    max_g1: 0,
                    min_s: 0,
                    max_s: 0,
                    cell_sum: 0.0,
                    pla_level: PgmLevel {
                        epsilon: eps,
                        effective_radius: 0,
                        domain_len: 0,
                        segments: Vec::new(),
                    },
                });
                continue;
            }
            bucket.sort_unstable_by(|a, b| (a.0, a.1, a.2).cmp(&(b.0, b.1, b.2)));

            let mut min_g0 = i64::MAX;
            let mut max_g0 = i64::MIN;
            let mut min_g1 = i64::MAX;
            let mut max_g1 = i64::MIN;
            let min_s = bucket[0].0;
            let max_s = bucket[bucket.len() - 1].0;
            let mut csum = 0.0f64;
            let mut ccomp = 0.0f64;
            cell_prefix_sums.push(0.0);

            for (sk, g0, g1, val) in bucket {
                min_g0 = min_g0.min(g0);
                max_g0 = max_g0.max(g0);
                min_g1 = min_g1.min(g1);
                max_g1 = max_g1.max(g1);
                neumaier_step(&mut csum, &mut ccomp, val);
                cell_prefix_sums.push(csum + ccomp);
                sort_keys.push(sk);
                g0_vals.push(g0);
                g1_vals.push(g1);
                values.push(val);
            }

            let cell_slice = &sort_keys[start as usize..(start as usize + len as usize)];
            let (pla_level, obs_err) = if (len as usize) > 2 * eps {
                build_pla_level(cell_slice, eps)
            } else {
                (
                    PgmLevel {
                        epsilon: eps,
                        effective_radius: 0,
                        domain_len: len as usize,
                        segments: Vec::new(),
                    },
                    0,
                )
            };
            max_pla_err = max_pla_err.max(obs_err);
            cells.push(FloodCellMeta {
                start,
                len,
                psum_start,
                min_g0,
                max_g0,
                min_g1,
                max_g1,
                min_s,
                max_s,
                cell_sum: csum + ccomp,
                pla_level,
            });
        }

        Self {
            sort_axis: chosen_sort_axis,
            grid_bins: [b0, b1],
            epsilon: eps,
            total_rows: n,
            splitters_0,
            splitters_1,
            cells,
            sort_keys,
            g0_vals,
            g1_vals,
            values,
            cell_prefix_sums,
            max_observed_pla_error: max_pla_err,
        }
    }

    /// Model footprint & compression statistics for this `SIGMOD 2020 Flood` index.
    pub fn stats(&self) -> FloodIndexStats {
        let (_, ax_g0, ax_g1) = flood_grid_axes(self.sort_axis);
        let non_empty_cells = self.cells.iter().filter(|c| c.len > 0).count();
        let total_pla_segments: usize = self.cells.iter().map(|c| c.pla_level.segments.len()).sum();
        let model_only_bytes = 64
            + (self.splitters_0.len() + self.splitters_1.len()) * 8
            + self.cells.len() * 68
            + total_pla_segments * 20;
        let serialized_bytes = self.to_bytes().map_or(model_only_bytes, |b| b.len());
        let raw_point_bytes = self.total_rows * 32;
        FloodIndexStats {
            total_rows: self.total_rows,
            sort_axis: self.sort_axis,
            grid_axes: [ax_g0 as u8, ax_g1 as u8],
            grid_bins: self.grid_bins,
            total_cells: self.cells.len(),
            non_empty_cells,
            epsilon: self.epsilon,
            total_pla_segments,
            max_observed_pla_error: self.max_observed_pla_error,
            model_only_bytes,
            serialized_bytes,
            raw_point_bytes,
            model_compression_vs_raw_points: if self.total_rows == 0 {
                1.0
            } else {
                (raw_point_bytes as f64) / (model_only_bytes.max(1) as f64)
            },
        }
    }

    /// Execute an exact 3D orthogonal box `[x_lo..=x_hi] × [y_lo..=y_hi] × [z_lo..=z_hi]` `COUNT + SUM` query.
    pub fn query_box(
        &self,
        x_range: (i64, i64),
        y_range: (i64, i64),
        z_range: (i64, i64),
    ) -> FloodQueryResult {
        let (x_lo, x_hi) = x_range;
        let (y_lo, y_hi) = y_range;
        let (z_lo, z_hi) = z_range;
        if self.total_rows == 0 || x_lo > x_hi || y_lo > y_hi || z_lo > z_hi {
            return FloodQueryResult {
                x_range: [x_lo, x_hi],
                y_range: [y_lo, y_hi],
                z_range: [z_lo, z_hi],
                matched_rows: 0,
                sum_values: 0.0,
                cells_visited: 0,
                cells_full_covered: 0,
                cells_sort_sliced_o1: 0,
                cells_skipped: self.cells.len(),
                pla_window_probes: 0,
                points_scanned: 0,
            };
        }

        let (ax_s, ax_g0, ax_g1) = flood_grid_axes(self.sort_axis);
        let ranges = [x_range, y_range, z_range];
        let (s_lo, s_hi) = ranges[ax_s];
        let (g0_lo, g0_hi) = ranges[ax_g0];
        let (g1_lo, g1_hi) = ranges[ax_g1];

        let b0_count = self.grid_bins[0];
        let b1_count = self.grid_bins[1];
        let b0_lo = self.splitters_0.partition_point(|&sp| sp < g0_lo).min(b0_count - 1);
        let b0_hi = self.splitters_0.partition_point(|&sp| sp < g0_hi).min(b0_count - 1);
        let b1_lo = self.splitters_1.partition_point(|&sp| sp < g1_lo).min(b1_count - 1);
        let b1_hi = self.splitters_1.partition_point(|&sp| sp < g1_hi).min(b1_count - 1);

        let active_cells = (b0_hi - b0_lo + 1) * (b1_hi - b1_lo + 1);
        let mut cells_skipped = self.cells.len().saturating_sub(active_cells);
        let mut cells_visited = 0usize;
        let mut cells_full_covered = 0usize;
        let mut cells_sort_sliced_o1 = 0usize;
        let mut pla_window_probes = 0usize;
        let mut points_scanned = 0usize;
        let mut matched_rows = 0u64;
        let mut sum = 0.0f64;
        let mut comp = 0.0f64;

        for b0 in b0_lo..=b0_hi {
            let row_base = b0 * b1_count;
            for b1 in b1_lo..=b1_hi {
                let cell = &self.cells[row_base + b1];
                if cell.len == 0
                    || cell.max_g0 < g0_lo
                    || cell.min_g0 > g0_hi
                    || cell.max_g1 < g1_lo
                    || cell.min_g1 > g1_hi
                    || cell.max_s < s_lo
                    || cell.min_s > s_hi
                {
                    cells_skipped += 1;
                    continue;
                }
                cells_visited += 1;

                let full_g0 = g0_lo <= cell.min_g0 && cell.max_g0 <= g0_hi;
                let full_g1 = g1_lo <= cell.min_g1 && cell.max_g1 <= g1_hi;
                let full_s = s_lo <= cell.min_s && cell.max_s <= s_hi;
                if full_g0 && full_g1 && full_s {
                    cells_full_covered += 1;
                    matched_rows += u64::from(cell.len);
                    neumaier_step(&mut sum, &mut comp, cell.cell_sum);
                    continue;
                }

                let c_start = cell.start as usize;
                let c_len = cell.len as usize;
                let (local_lo, local_hi, probes) = locate_pla_range_in_slice(
                    &self.sort_keys[c_start..c_start + c_len],
                    &cell.pla_level,
                    s_lo,
                    s_hi,
                );
                pla_window_probes += probes;
                if local_lo >= local_hi {
                    continue;
                }

                if full_g0 && full_g1 {
                    cells_sort_sliced_o1 += 1;
                    matched_rows += (local_hi - local_lo) as u64;
                    let pb = cell.psum_start as usize;
                    let slice_sum =
                        self.cell_prefix_sums[pb + local_hi] - self.cell_prefix_sums[pb + local_lo];
                    neumaier_step(&mut sum, &mut comp, slice_sum);
                    continue;
                }

                let abs_lo = c_start + local_lo;
                let abs_hi = c_start + local_hi;
                points_scanned += abs_hi - abs_lo;
                for i in abs_lo..abs_hi {
                    let g0 = self.g0_vals[i];
                    let g1 = self.g1_vals[i];
                    if g0 >= g0_lo && g0 <= g0_hi && g1 >= g1_lo && g1 <= g1_hi {
                        matched_rows += 1;
                        neumaier_step(&mut sum, &mut comp, self.values[i]);
                    }
                }
            }
        }

        FloodQueryResult {
            x_range: [x_lo, x_hi],
            y_range: [y_lo, y_hi],
            z_range: [z_lo, z_hi],
            matched_rows,
            sum_values: sum + comp,
            cells_visited,
            cells_full_covered,
            cells_sort_sliced_o1,
            cells_skipped,
            pla_window_probes,
            points_scanned,
        }
    }

    /// Serialize into self-framing `JFLD\x01` + `CRC-32` bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let n = self.total_rows;
        let mut body = Vec::with_capacity(64 + self.cells.len() * 80 + n * 40);
        body.push(self.sort_axis);
        body.extend_from_slice(&(self.grid_bins[0] as u32).to_le_bytes());
        body.extend_from_slice(&(self.grid_bins[1] as u32).to_le_bytes());
        body.extend_from_slice(&(self.epsilon as u32).to_le_bytes());
        body.extend_from_slice(&(n as u64).to_le_bytes());
        body.extend_from_slice(&(self.max_observed_pla_error as u64).to_le_bytes());

        body.extend_from_slice(&(self.splitters_0.len() as u32).to_le_bytes());
        for &sp in &self.splitters_0 {
            body.extend_from_slice(&sp.to_le_bytes());
        }
        body.extend_from_slice(&(self.splitters_1.len() as u32).to_le_bytes());
        for &sp in &self.splitters_1 {
            body.extend_from_slice(&sp.to_le_bytes());
        }

        body.extend_from_slice(&(self.cells.len() as u32).to_le_bytes());
        for c in &self.cells {
            body.extend_from_slice(&c.start.to_le_bytes());
            body.extend_from_slice(&c.len.to_le_bytes());
            body.extend_from_slice(&c.psum_start.to_le_bytes());
            body.extend_from_slice(&c.min_g0.to_le_bytes());
            body.extend_from_slice(&c.max_g0.to_le_bytes());
            body.extend_from_slice(&c.min_g1.to_le_bytes());
            body.extend_from_slice(&c.max_g1.to_le_bytes());
            body.extend_from_slice(&c.min_s.to_le_bytes());
            body.extend_from_slice(&c.max_s.to_le_bytes());
            body.extend_from_slice(&c.cell_sum.to_bits().to_le_bytes());
            body.extend_from_slice(&(c.pla_level.epsilon as u32).to_le_bytes());
            body.extend_from_slice(&(c.pla_level.effective_radius as u32).to_le_bytes());
            body.extend_from_slice(&(c.pla_level.domain_len as u32).to_le_bytes());
            body.extend_from_slice(&(c.pla_level.segments.len() as u32).to_le_bytes());
            for seg in &c.pla_level.segments {
                body.extend_from_slice(&seg.key.to_le_bytes());
                body.extend_from_slice(&seg.slope.to_bits().to_le_bytes());
                body.extend_from_slice(&seg.intercept.to_le_bytes());
            }
        }

        for &sk in &self.sort_keys {
            body.extend_from_slice(&sk.to_le_bytes());
        }
        for &g0 in &self.g0_vals {
            body.extend_from_slice(&g0.to_le_bytes());
        }
        for &g1 in &self.g1_vals {
            body.extend_from_slice(&g1.to_le_bytes());
        }
        for &v in &self.values {
            body.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        body.extend_from_slice(&(self.cell_prefix_sums.len() as u64).to_le_bytes());
        for &ps in &self.cell_prefix_sums {
            body.extend_from_slice(&ps.to_bits().to_le_bytes());
        }

        let crc = crc32_ieee(&body);
        let mut out = Vec::with_capacity(13 + body.len());
        out.extend_from_slice(JFLD_WIRE_MAGIC);
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        Ok(out)
    }

    /// Deserialize from `JFLD\x01` + `CRC-32` bytes, rejecting tampered or truncated payloads.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 13 || &bytes[..5] != JFLD_WIRE_MAGIC {
            return Err("invalid JFLD\\x01 magic header".to_string());
        }
        let expected_crc = u32::from_le_bytes([bytes[5], bytes[6], bytes[7], bytes[8]]);
        let body_len = u32::from_le_bytes([bytes[9], bytes[10], bytes[11], bytes[12]]) as usize;
        if bytes.len() != 13 + body_len {
            return Err("JFLD\\x01 frame length mismatch".to_string());
        }
        let body = &bytes[13..];
        let actual_crc = crc32_ieee(body);
        if actual_crc != expected_crc {
            return Err(format!(
                "JFLD\\x01 CRC32 mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
            ));
        }

        let read_u32 = |buf: &[u8], pos: &mut usize| -> Result<u32, String> {
            let s = buf
                .get(*pos..*pos + 4)
                .ok_or_else(|| "unexpected EOF reading u32 in JFLD".to_string())?;
            *pos += 4;
            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        let read_u64 = |buf: &[u8], pos: &mut usize| -> Result<u64, String> {
            let s = buf
                .get(*pos..*pos + 8)
                .ok_or_else(|| "unexpected EOF reading u64 in JFLD".to_string())?;
            *pos += 8;
            Ok(u64::from_le_bytes([
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
            ]))
        };

        let mut pos = 0usize;
        let sort_axis = *body
            .get(pos)
            .ok_or_else(|| "unexpected EOF reading JFLD sort_axis".to_string())?;
        pos += 1;
        let b0 = read_u32(body, &mut pos)? as usize;
        let b1 = read_u32(body, &mut pos)? as usize;
        let epsilon = read_u32(body, &mut pos)? as usize;
        let total_rows = read_u64(body, &mut pos)? as usize;
        let max_observed_pla_error = read_u64(body, &mut pos)? as usize;

        let sp0_len = read_u32(body, &mut pos)? as usize;
        let mut splitters_0 = Vec::with_capacity(sp0_len);
        for _ in 0..sp0_len {
            splitters_0.push(read_u64(body, &mut pos)? as i64);
        }
        let sp1_len = read_u32(body, &mut pos)? as usize;
        let mut splitters_1 = Vec::with_capacity(sp1_len);
        for _ in 0..sp1_len {
            splitters_1.push(read_u64(body, &mut pos)? as i64);
        }

        let c_len = read_u32(body, &mut pos)? as usize;
        let mut cells = Vec::with_capacity(c_len);
        for _ in 0..c_len {
            let start = read_u32(body, &mut pos)?;
            let len = read_u32(body, &mut pos)?;
            let psum_start = read_u32(body, &mut pos)?;
            let min_g0 = read_u64(body, &mut pos)? as i64;
            let max_g0 = read_u64(body, &mut pos)? as i64;
            let min_g1 = read_u64(body, &mut pos)? as i64;
            let max_g1 = read_u64(body, &mut pos)? as i64;
            let min_s = read_u64(body, &mut pos)? as i64;
            let max_s = read_u64(body, &mut pos)? as i64;
            let cell_sum = f64::from_bits(read_u64(body, &mut pos)?);
            let peps = read_u32(body, &mut pos)? as usize;
            let prad = read_u32(body, &mut pos)? as usize;
            let pdom = read_u32(body, &mut pos)? as usize;
            let psegs_len = read_u32(body, &mut pos)? as usize;
            let mut segments = Vec::with_capacity(psegs_len);
            for _ in 0..psegs_len {
                let key = read_u64(body, &mut pos)? as i64;
                let slope = f64::from_bits(read_u64(body, &mut pos)?);
                let intercept = read_u32(body, &mut pos)?;
                segments.push(PgmSegment {
                    key,
                    slope,
                    intercept,
                });
            }
            cells.push(FloodCellMeta {
                start,
                len,
                psum_start,
                min_g0,
                max_g0,
                min_g1,
                max_g1,
                min_s,
                max_s,
                cell_sum,
                pla_level: PgmLevel {
                    epsilon: peps,
                    effective_radius: prad,
                    domain_len: pdom,
                    segments,
                },
            });
        }

        let mut sort_keys = Vec::with_capacity(total_rows);
        for _ in 0..total_rows {
            sort_keys.push(read_u64(body, &mut pos)? as i64);
        }
        let mut g0_vals = Vec::with_capacity(total_rows);
        for _ in 0..total_rows {
            g0_vals.push(read_u64(body, &mut pos)? as i64);
        }
        let mut g1_vals = Vec::with_capacity(total_rows);
        for _ in 0..total_rows {
            g1_vals.push(read_u64(body, &mut pos)? as i64);
        }
        let mut values = Vec::with_capacity(total_rows);
        for _ in 0..total_rows {
            values.push(f64::from_bits(read_u64(body, &mut pos)?));
        }
        let ps_len = read_u64(body, &mut pos)? as usize;
        let mut cell_prefix_sums = Vec::with_capacity(ps_len);
        for _ in 0..ps_len {
            cell_prefix_sums.push(f64::from_bits(read_u64(body, &mut pos)?));
        }
        if pos != body.len() {
            return Err("trailing unparsed bytes in JFLD body".to_string());
        }

        Ok(Self {
            sort_axis,
            grid_bins: [b0, b1],
            epsilon,
            total_rows,
            splitters_0,
            splitters_1,
            cells,
            sort_keys,
            g0_vals,
            g1_vals,
            values,
            cell_prefix_sums,
            max_observed_pla_error,
        })
    }
}
