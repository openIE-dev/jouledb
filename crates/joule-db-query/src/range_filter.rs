//! Succinct Block-Contracted Elias-Fano Range Filter (`range_filter`).
//!
//! Literature foundation:
//! - Costa, Boffa, & Ferragina (*SIGMOD 2024*, **Grafite: Taming Adversarial Queries with Optimal
//!   Range Filters**) & Zhang et al. (*SIGMOD 2018*, **SuRF: Practical Range Query Filtering with
//!   Fast Succinct Tries**):
//!   Traditional Bloom and Xor filters hash keys uniformly, destroying total order and rendering
//!   them unusable for closed-interval range predicates `col BETWEEN lo AND hi`. Conversely, plain
//!   `[min, max]` Zone Maps suffer `100%` false-positive rates whenever key domains across
//!   segments/partitions overlap (e.g., secondary timestamps, interleaved tenant IDs, or skewed
//!   outliers).
//! - `SuccinctRangeFilter` partitions sorted keys into fixed-capacity blocks (`256` keys), records
//!   exact fence bounds `[block_min, block_max]` (pruning inter-block outlier gaps with `0.0%` FPR),
//!   and applies monotonic local universe contraction $\phi_b: [b_{\min}, b_{\max}] \to [0, M_b]$
//!   encoded in a succinct **Elias-Fano** monotone bitvector (`~10.5–13.3 bits/key`).
//! - By monotonicity of $\phi_b$ ($x \le y \implies \phi_b(x) \le \phi_b(y)$), every stored key
//!   $k \in [\text{lo}, \text{hi}]$ satisfies $\phi_b(\text{lo}) \le \phi_b(k) \le \phi_b(\text{hi})$,
//!   guaranteeing **zero false negatives (`0` FN)** across all key distributions and interval widths.

use serde::{Deserialize, Serialize};

const DEFAULT_BLOCK_KEYS: usize = 256;
const DEFAULT_RESOLUTION_BITS: u8 = 10;

#[inline]
fn i64_to_ordered_u64(v: i64) -> u64 {
    (v as u64) ^ (1u64 << 63)
}

#[inline]
fn select_zero_in_u64(word: u64, mut k: u32) -> u32 {
    let mut inv = !word;
    while k > 0 {
        inv &= inv.wrapping_sub(1);
        k -= 1;
    }
    inv.trailing_zeros()
}

/// Succinct Elias-Fano monotone representation of a sorted deduplicated `u64` coordinate block.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct EliasFanoBlock {
    min_key: i64,
    max_key: i64,
    span_u64: u64,
    grid_max: u64,
    coord_count: u32,
    max_hi: u32,
    low_bits: u8,
    upper_bits: Vec<u64>,
    lower_bits: Vec<u64>,
}

impl EliasFanoBlock {
    fn build(sorted_unique_keys: &[i64], resolution_bits: u8) -> Option<Self> {
        let first = *sorted_unique_keys.first()?;
        let last = *sorted_unique_keys.last()?;
        let res = resolution_bits.clamp(4, 16);
        let u_min = i64_to_ordered_u64(first);
        let u_max = i64_to_ordered_u64(last);
        let span = u_max.saturating_sub(u_min);
        let target_grid = (sorted_unique_keys.len() as u64)
            .saturating_mul(1u64 << u32::from(res))
            .max(1);
        let grid_max = span.min(target_grid);

        let mut coords: Vec<u64> = Vec::with_capacity(sorted_unique_keys.len());
        for &k in sorted_unique_keys {
            let c = Self::map_coord_raw(u_min, span, grid_max, i64_to_ordered_u64(k));
            if coords.last().copied() != Some(c) {
                coords.push(c);
            }
        }
        let m = coords.len();
        let max_coord = coords.last().copied().unwrap_or(0);
        let low_bits: u8 = if max_coord < (m as u64) || m == 0 {
            0
        } else {
            let ratio = max_coord / (m as u64);
            if ratio <= 1 {
                0
            } else {
                (64 - (ratio - 1).leading_zeros()).min(32) as u8
            }
        };

        let max_hi = (max_coord >> u32::from(low_bits)) as usize;
        let upper_bit_len = max_hi + m + 1;
        let mut upper_bits = vec![0u64; upper_bit_len.div_ceil(64)];

        let low_bit_total = m * usize::from(low_bits);
        let mut lower_bits = vec![0u64; low_bit_total.div_ceil(64)];
        let low_mask = if low_bits == 0 {
            0u64
        } else {
            (1u64 << u32::from(low_bits)) - 1
        };

        for (i, &c) in coords.iter().enumerate() {
            let hi = (c >> u32::from(low_bits)) as usize;
            let up_pos = hi + i;
            upper_bits[up_pos >> 6] |= 1u64 << (up_pos & 63);

            if low_bits > 0 {
                let lo_val = c & low_mask;
                let bit_off = i * usize::from(low_bits);
                let w_idx = bit_off >> 6;
                let shift = bit_off & 63;
                lower_bits[w_idx] |= lo_val << shift;
                if shift + usize::from(low_bits) > 64 && w_idx + 1 < lower_bits.len() {
                    lower_bits[w_idx + 1] |= lo_val >> (64 - shift);
                }
            }
        }

        Some(Self {
            min_key: first,
            max_key: last,
            span_u64: span,
            grid_max,
            coord_count: m as u32,
            max_hi: max_hi as u32,
            low_bits,
            upper_bits,
            lower_bits,
        })
    }

    #[inline]
    fn map_coord_raw(u_min: u64, span: u64, grid_max: u64, u_val: u64) -> u64 {
        if span == 0 || grid_max == 0 {
            return 0;
        }
        let off = u_val.saturating_sub(u_min).min(span);
        if span <= grid_max {
            off
        } else {
            ((u128::from(off) * u128::from(grid_max)) / u128::from(span)) as u64
        }
    }

    #[inline]
    fn get_low(&self, idx: usize) -> u64 {
        let lb = usize::from(self.low_bits);
        if lb == 0 {
            return 0;
        }
        let mask = (1u64 << lb) - 1;
        let bit_off = idx * lb;
        let w_idx = bit_off >> 6;
        let shift = bit_off & 63;
        let mut val = (self.lower_bits.get(w_idx).copied().unwrap_or(0) >> shift) & mask;
        if shift + lb > 64 {
            let hi_part = self.lower_bits.get(w_idx + 1).copied().unwrap_or(0);
            val |= (hi_part << (64 - shift)) & mask;
        }
        val
    }

    /// Find bit position of the `target_zero`-th `0` bit (`0`-indexed) in `upper_bits`.
    #[inline]
    fn select_zero(&self, mut target_zero: u32) -> Option<usize> {
        for (wi, &word) in self.upper_bits.iter().enumerate() {
            let zeros = (!word).count_ones();
            if target_zero < zeros {
                let bit_in_word = select_zero_in_u64(word, target_zero) as usize;
                return Some((wi << 6) + bit_in_word);
            }
            target_zero -= zeros;
        }
        None
    }

    #[inline]
    fn may_contain_range(&self, lo: i64, hi: i64) -> bool {
        if lo > hi || hi < self.min_key || lo > self.max_key {
            return false;
        }
        let lo_c = lo.max(self.min_key);
        let hi_c = hi.min(self.max_key);
        if lo_c == self.min_key || hi_c == self.max_key {
            // `min_key` and `max_key` are exact stored keys!
            return true;
        }
        let u_min = i64_to_ordered_u64(self.min_key);
        let q_lo = Self::map_coord_raw(
            u_min,
            self.span_u64,
            self.grid_max,
            i64_to_ordered_u64(lo_c),
        );
        let q_hi = Self::map_coord_raw(
            u_min,
            self.span_u64,
            self.grid_max,
            i64_to_ordered_u64(hi_c),
        );

        let hi_start = (q_lo >> u32::from(self.low_bits)) as u32;
        if hi_start > self.max_hi {
            return false;
        }

        let (mut elem_idx, start_bit) = if hi_start == 0 {
            (0usize, 0usize)
        } else {
            let Some(pos0) = self.select_zero(hi_start - 1) else {
                return false;
            };
            let first_idx = (pos0 + 1).saturating_sub(hi_start as usize);
            (first_idx, pos0 + 1)
        };

        let total_elems = self.coord_count as usize;
        if elem_idx >= total_elems {
            return false;
        }

        let mut w_idx = start_bit >> 6;
        let first_shift = start_bit & 63;
        if w_idx >= self.upper_bits.len() {
            return false;
        }
        let mut word = self.upper_bits[w_idx] & (!0u64 << first_shift);

        loop {
            while word != 0 {
                let tz = word.trailing_zeros() as usize;
                let bit_pos = (w_idx << 6) + tz;
                let hi_val = bit_pos.saturating_sub(elem_idx) as u64;
                let coord = (hi_val << u32::from(self.low_bits)) | self.get_low(elem_idx);
                if coord > q_hi {
                    return false;
                }
                if coord >= q_lo {
                    return true;
                }
                elem_idx += 1;
                if elem_idx >= total_elems {
                    return false;
                }
                word &= word - 1;
            }
            w_idx += 1;
            if w_idx >= self.upper_bits.len() {
                return false;
            }
            word = self.upper_bits[w_idx];
        }
    }

    fn compact_bytes(&self) -> usize {
        // min_key (8B) + max_key (8B) + coord_count (2B) + low_bits (1B) + flags (1B) + bitvectors
        20 + (self.upper_bits.len() + self.lower_bits.len()) * 8
    }
}

/// Block-Contracted Elias-Fano Succinct Range Filter over `i64` keys (`0` false negatives).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SuccinctRangeFilter {
    blocks: Vec<EliasFanoBlock>,
    distinct_keys: usize,
    resolution_bits: u8,
    min_key: Option<i64>,
    max_key: Option<i64>,
}

impl SuccinctRangeFilter {
    /// Build a succinct range filter from arbitrary `i64` keys with `resolution_bits` (`4..=16`, default `10`).
    pub fn build(keys: &[i64], resolution_bits: u8) -> Self {
        let res = if resolution_bits == 0 {
            DEFAULT_RESOLUTION_BITS
        } else {
            resolution_bits.clamp(4, 16)
        };
        if keys.is_empty() {
            return Self {
                blocks: Vec::new(),
                distinct_keys: 0,
                resolution_bits: res,
                min_key: None,
                max_key: None,
            };
        }
        let mut sorted = keys.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let min_key = sorted.first().copied();
        let max_key = sorted.last().copied();
        let distinct_keys = sorted.len();
        let base_blocks = distinct_keys.div_ceil(DEFAULT_BLOCK_KEYS);
        let max_outlier_splits = (distinct_keys / 32).max(8);
        let total_u_span = match (min_key, max_key) {
            (Some(lo), Some(hi)) => i64_to_ordered_u64(hi).saturating_sub(i64_to_ordered_u64(lo)),
            _ => 0,
        };
        let avg_u_gap = (total_u_span / (distinct_keys.max(1) as u64)).max(1);
        let outlier_gap_thresh = avg_u_gap.saturating_mul(64).max(1_000_000);

        let mut blocks = Vec::with_capacity(base_blocks + 4);
        let mut start = 0usize;
        let mut outlier_splits_used = 0usize;
        for i in 0..distinct_keys {
            let len_now = i - start + 1;
            let is_last = i + 1 == distinct_keys;
            let is_full = len_now >= DEFAULT_BLOCK_KEYS;
            let is_outlier_jump = !is_last
                && outlier_splits_used < max_outlier_splits
                && i64_to_ordered_u64(sorted[i + 1]).saturating_sub(i64_to_ordered_u64(sorted[i]))
                    > outlier_gap_thresh;
            if is_last || is_full || is_outlier_jump {
                if is_outlier_jump && !is_full {
                    outlier_splits_used += 1;
                }
                if let Some(blk) = EliasFanoBlock::build(&sorted[start..=i], res) {
                    blocks.push(blk);
                }
                start = i + 1;
            }
        }
        Self {
            blocks,
            distinct_keys,
            resolution_bits: res,
            min_key,
            max_key,
        }
    }

    /// Test whether any key in the filter may lie in `[lo, hi]` (`0` false negatives).
    #[inline]
    pub fn may_contain_range(&self, lo: i64, hi: i64) -> bool {
        if lo > hi {
            return false;
        }
        let (Some(gmin), Some(gmax)) = (self.min_key, self.max_key) else {
            return false;
        };
        if hi < gmin || lo > gmax {
            return false;
        }
        let start_blk = self.blocks.partition_point(|b| b.max_key < lo);
        for blk in &self.blocks[start_blk..] {
            if blk.min_key > hi {
                break;
            }
            if blk.may_contain_range(lo, hi) {
                return true;
            }
        }
        false
    }

    /// Point membership filter (`may_contain_range(key, key)`).
    #[inline]
    pub fn may_contain_point(&self, key: i64) -> bool {
        self.may_contain_range(key, key)
    }

    /// Zone-map baseline check (`[min_key, max_key]` overlap only).
    #[inline]
    pub fn zonemap_overlaps(&self, lo: i64, hi: i64) -> bool {
        if lo > hi {
            return false;
        }
        match (self.min_key, self.max_key) {
            (Some(gmin), Some(gmax)) => !(hi < gmin || lo > gmax),
            _ => false,
        }
    }

    pub fn distinct_keys(&self) -> usize {
        self.distinct_keys
    }

    pub fn serialized_bytes(&self) -> usize {
        16 + self.blocks.iter().map(EliasFanoBlock::compact_bytes).sum::<usize>()
    }

    pub fn bits_per_key(&self) -> f64 {
        if self.distinct_keys == 0 {
            0.0
        } else {
            (self.serialized_bytes() * 8) as f64 / (self.distinct_keys as f64)
        }
    }

    /// Theoretical point/narrow-range FPR upper bound $\approx 2^{-\text{resolution\_bits}}$.
    pub fn narrow_fpr_bound(&self) -> f64 {
        1.0 / ((1u64 << u32::from(self.resolution_bits)) as f64)
    }
}

/// Statistics for a segmented (partition-aware) `SuccinctRangeFilterIndex`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RangeFilterIndexStats {
    pub total_rows: usize,
    pub total_distinct_keys: usize,
    pub partition_count: usize,
    pub partition_rows: usize,
    pub resolution_bits: u8,
    pub total_bytes: usize,
    pub bits_per_key: f64,
    pub narrow_fpr_bound: f64,
    pub global_min: Option<i64>,
    pub global_max: Option<i64>,
}

/// Probe receipt comparing `SuccinctRangeFilter` partition pruning against Zone-Map `[min, max]` pruning.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RangeFilterProbeReceipt {
    pub lo: i64,
    pub hi: i64,
    pub may_contain: bool,
    pub total_keys: usize,
    pub total_partitions: usize,
    pub candidate_partitions: Vec<usize>,
    pub pruned_partitions: usize,
    pub zonemap_candidate_partitions: usize,
    pub bits_per_key: f64,
    pub narrow_fpr_bound: f64,
}

/// Partitioned `SuccinctRangeFilter` collection modeling row-group / `.jcol` / SSTable pruning.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SegmentedRangeFilterIndex {
    partitions: Vec<SuccinctRangeFilter>,
    total_rows: usize,
    partition_rows: usize,
    resolution_bits: u8,
    global_min: Option<i64>,
    global_max: Option<i64>,
}

impl SegmentedRangeFilterIndex {
    /// Build a segmented range filter index over `keys` split into `partition_rows`-sized row groups
    /// (`partition_rows == 0` builds a single global partition).
    pub fn build_partitioned(
        keys: &[i64],
        partition_rows: usize,
        resolution_bits: u8,
    ) -> Self {
        let res = if resolution_bits == 0 {
            DEFAULT_RESOLUTION_BITS
        } else {
            resolution_bits.clamp(4, 16)
        };
        let eff_part_rows = if partition_rows == 0 {
            keys.len().max(1)
        } else {
            partition_rows
        };
        let mut global_min: Option<i64> = None;
        let mut global_max: Option<i64> = None;
        for &k in keys {
            global_min = Some(global_min.map_or(k, |m| m.min(k)));
            global_max = Some(global_max.map_or(k, |m| m.max(k)));
        }
        let partitions: Vec<SuccinctRangeFilter> = if keys.is_empty() {
            Vec::new()
        } else {
            keys.chunks(eff_part_rows)
                .map(|chunk| SuccinctRangeFilter::build(chunk, res))
                .collect()
        };
        Self {
            partitions,
            total_rows: keys.len(),
            partition_rows: eff_part_rows,
            resolution_bits: res,
            global_min,
            global_max,
        }
    }

    /// Parse compact integer key/range specification, e.g. `"10,20,30,1000..1050:5,-42"`
    /// (`a..b` inclusive step `1`, or `a..b:step`).
    pub fn parse_key_spec(spec: &str) -> Vec<i64> {
        let mut out = Vec::new();
        for tok in spec.split([';', ',']) {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            if let Some((lhs, rhs_raw)) = t.split_once("..") {
                let (rhs_hi, step) = match rhs_raw.split_once(':') {
                    Some((h, st)) => (
                        h.trim(),
                        st.trim().parse::<i64>().ok().unwrap_or(1).max(1),
                    ),
                    None => (rhs_raw.trim(), 1),
                };
                if let (Ok(mut cur), Ok(hi)) = (lhs.trim().parse::<i64>(), rhs_hi.parse::<i64>())
                {
                    let mut cap = 0usize;
                    while cur <= hi && cap < 1_000_000 {
                        out.push(cur);
                        cap += 1;
                        match cur.checked_add(step) {
                            Some(nxt) => cur = nxt,
                            None => break,
                        }
                    }
                }
            } else if let Ok(v) = t.parse::<i64>() {
                out.push(v);
            }
        }
        out
    }

    pub fn stats(&self) -> RangeFilterIndexStats {
        let total_distinct_keys: usize = self
            .partitions
            .iter()
            .map(SuccinctRangeFilter::distinct_keys)
            .sum();
        let total_bytes: usize = 24
            + self
                .partitions
                .iter()
                .map(SuccinctRangeFilter::serialized_bytes)
                .sum::<usize>();
        let bits_per_key = if total_distinct_keys == 0 {
            0.0
        } else {
            (total_bytes * 8) as f64 / (total_distinct_keys as f64)
        };
        let res = if self.resolution_bits == 0 {
            DEFAULT_RESOLUTION_BITS
        } else {
            self.resolution_bits
        };
        RangeFilterIndexStats {
            total_rows: self.total_rows,
            total_distinct_keys,
            partition_count: self.partitions.len(),
            partition_rows: self.partition_rows,
            resolution_bits: res,
            total_bytes,
            bits_per_key,
            narrow_fpr_bound: 1.0 / ((1u64 << u32::from(res)) as f64),
            global_min: self.global_min,
            global_max: self.global_max,
        }
    }

    /// Probe `[lo, hi]` across all partitions, returning surviving candidate partitions (`0` FN)
    /// alongside Zone-Map `[min, max]` candidate count for head-to-head pruning comparison.
    pub fn probe_range(&self, lo: i64, hi: i64) -> RangeFilterProbeReceipt {
        let st = self.stats();
        if lo > hi || self.partitions.is_empty() {
            return RangeFilterProbeReceipt {
                lo,
                hi,
                may_contain: false,
                total_keys: st.total_distinct_keys,
                total_partitions: self.partitions.len(),
                candidate_partitions: Vec::new(),
                pruned_partitions: self.partitions.len(),
                zonemap_candidate_partitions: 0,
                bits_per_key: st.bits_per_key,
                narrow_fpr_bound: st.narrow_fpr_bound,
            };
        }
        let mut candidate_partitions = Vec::new();
        let mut zm_candidates = 0usize;
        for (pi, part) in self.partitions.iter().enumerate() {
            if part.zonemap_overlaps(lo, hi) {
                zm_candidates += 1;
                if part.may_contain_range(lo, hi) {
                    candidate_partitions.push(pi);
                }
            }
        }
        let pruned = self
            .partitions
            .len()
            .saturating_sub(candidate_partitions.len());
        RangeFilterProbeReceipt {
            lo,
            hi,
            may_contain: !candidate_partitions.is_empty(),
            total_keys: st.total_distinct_keys,
            total_partitions: self.partitions.len(),
            candidate_partitions,
            pruned_partitions: pruned,
            zonemap_candidate_partitions: zm_candidates,
            bits_per_key: st.bits_per_key,
            narrow_fpr_bound: st.narrow_fpr_bound,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_false_negatives_and_low_fpr_under_skew_and_negatives() {
        // Adversarial mix: negative cluster, dense cluster, wide sparse stride, extreme i64 outliers!
        let mut keys = Vec::new();
        for i in 0..1_000i64 {
            keys.push(-5_000_000 + i * 3);
        }
        for i in 0..2_000i64 {
            keys.push(100_000 + i * 1_000);
        }
        keys.push(i64::MIN / 2);
        keys.push(i64::MAX / 2);

        let rf = SuccinctRangeFilter::build(&keys, 10);
        assert!(rf.bits_per_key() < 16.0, "bpk={}", rf.bits_per_key());

        // 1. Every stored key MUST return `true` on point & enclosing range queries (`0` FN)!
        for &k in &keys {
            assert!(rf.may_contain_point(k), "false negative on point {k}");
            assert!(
                rf.may_contain_range(k.saturating_sub(7), k.saturating_add(11)),
                "false negative on enclosing range around {k}"
            );
        }

        // 2. Outlier gaps between blocks MUST be pruned with `0.0%` FPR!
        assert!(!rf.may_contain_range(-100_000_000, -10_000_000));
        assert!(!rf.may_contain_range(50_000_000, 900_000_000));

        // 3. Measure empirical narrow-range FPR inside `[100_000, 2_099_000]` (`stride = 1000`):
        // Intervals `[100_000 + i*1000 + 200, 100_000 + i*1000 + 400]` contain ZERO true keys!
        let mut fp = 0usize;
        let trials = 1_999usize;
        for i in 0..trials {
            let base = 100_000 + (i as i64) * 1_000;
            if rf.may_contain_range(base + 200, base + 205) {
                fp += 1;
            }
        }
        let fpr = (fp as f64) / (trials as f64);
        assert!(fpr < 0.02, "expected narrow FPR < 2%, got {fpr:.4}");
    }

    #[test]
    fn test_segmented_partition_pruning_beats_zonemap_on_unclustered_keys() {
        // 64 partitions of 1,024 rows each where EVERY partition spans `[0, 65_536_000]`
        // (interleaved stride: partition `p` holds `k * 64_000 + p * 1_000`), so Zone Maps prune `0`!
        let mut keys = Vec::with_capacity(64 * 1_024);
        for p in 0..64i64 {
            for k in 0..1_024i64 {
                keys.push(k * 64_000 + p * 1_000);
            }
        }
        let seg_idx = SegmentedRangeFilterIndex::build_partitioned(&keys, 1_024, 10);
        // Query a narrow range `[640_000 + 17_000, 640_000 + 17_010]` owned ONLY by partition `17`:
        let probe = seg_idx.probe_range(657_000, 657_010);
        assert!(probe.may_contain);
        assert!(probe.candidate_partitions.contains(&17));
        assert_eq!(probe.zonemap_candidate_partitions, 64);
        assert!(
            probe.pruned_partitions >= 60,
            "expected >= 60/64 partitions pruned, got {:?}",
            probe
        );
    }
}
