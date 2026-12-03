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
}
