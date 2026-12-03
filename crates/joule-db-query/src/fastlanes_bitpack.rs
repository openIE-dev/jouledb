//! `SIGMOD 2023 FastLanes-1024` Transposed Sub-Byte Integer Bitpacking & Fused Scan (`fastlanes_bitpack`).
//!
//! Literature foundation:
//! - Afroozeh & Boncz (*SIGMOD 2023*, **The FastLanes Compression Layout: Decoding >100 Billion
//!   Integers per Second with Scalar Code**):
//!   Traditional sequential bitpacking packs values $v_0, v_1, v_2, \dots$ consecutively across
//!   word boundaries, creating serial shift/mask dependencies across adjacent values.
//!   **`FastLanes-1024`** decomposes every `1,024`-integer block into **`16` independent `64`-item
//!   virtual lanes** ($l \in 0..16$, item $t \in 0..64$ at index $i = t \cdot 16 + l$) and stores
//!   Frame-of-Reference (`FOR`) unsigned deltas $d_i = (v_i - \text{base}) \in [0, 2^b)$ as
//!   **`b` vertical `1,024`-bit planes** (`b` × `[u64; 16]`, where bit $t$ of lane word `plane[b_k][l]`
//!   holds bit $b_k$ of element $t \cdot 16 + l$).
//!
//! Key properties:
//! 1. **Exact Sub-Byte Bit Density (`0..=64` bits/value):** Constant blocks (`min == max`) use
//!    `b = 0` (`0` payload bytes for `1,024` `i64`s = `512×` block ratio including `16`-byte header);
//!    `b`-bit blocks occupy `16 + 128 * b` bytes (e.g. `3`-bit sensor/status deltas = `400 B` vs
//!    `8,192 B` raw `i64` = **`20.48×` lossless compression**).
//! 2. **Zero-Allocation Fused Predicate + `SUM` Scan (`scan_between`):**
//!    - Block-level `FOR` `min`/`max` skips disjoint `1,024`-value blocks in $O(1)$ (`0` bit-plane reads).
//!    - Fully-covered blocks (`lo <= block_min && block_max <= hi`) return `(1024, precomputed_sum)`
//!      in **$O(1)$ (`0` bit unpacking!)**.
//!    - Boundary blocks reconstruct `16` lanes in registers without heap allocation and evaluate
//!      `[lo, hi]` + exact `i128` accumulation in a tight branch-minimal loop.

use serde::{Deserialize, Serialize};

/// Block size fixed by the `SIGMOD 2023 FastLanes` specification (`16` lanes × `64` items/lane).
pub const FASTLANES_BLOCK_LEN: usize = 1024;
const FASTLANES_LANES: usize = 16;
const FASTLANES_STEPS: usize = 64;

/// Single compressed `FastLanes-1024` block (`<= 1,024` `i64` values).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastLanesBlock1024 {
    /// Number of valid logical values in this block (`1..=1024`).
    pub len: u16,
    /// Bit width `b` (`0..=64`) of unsigned `FOR` deltas `(v - base_min) as u64`.
    pub bit_width: u8,
    /// Minimum value in this block (`Frame-of-Reference` base).
    pub base_min: i64,
    /// Maximum value in this block (enables $O(1)$ disjoint & full-cover pruning).
    pub block_max: i64,
    /// Exact sum of all `len` values in this block (enables $O(1)$ full-cover `SUM`!).
    pub block_sum: i128,
    /// `bit_width` vertical bit-planes, each `[u64; 16]` (`128` B per bit-plane).
    /// Bit `t` (`0..64`) of `planes[bit * 16 + lane]` stores bit `bit` of value `t * 16 + lane`.
    pub planes: Vec<u64>,
}

impl FastLanesBlock1024 {
    /// Losslessly encode up to `1,024` `i64` values into transposed `FastLanes` bit-planes.
    pub fn encode(values: &[i64]) -> Self {
        let n = values.len().min(FASTLANES_BLOCK_LEN);
        if n == 0 {
            return Self {
                len: 0,
                bit_width: 0,
                base_min: 0,
                block_max: 0,
                block_sum: 0,
                planes: Vec::new(),
            };
        }

        let mut lo = i64::MAX;
        let mut hi = i64::MIN;
        let mut bsum: i128 = 0;
        for &v in &values[..n] {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
            bsum += i128::from(v);
        }

        let max_delta: u64 = lo.abs_diff(hi);
        let bw: u8 = if max_delta == 0 {
            0
        } else {
            (64 - max_delta.leading_zeros()) as u8
        };

        let mut planes = vec![0u64; usize::from(bw) * FASTLANES_LANES];
        if bw > 0 {
            for (idx, &v) in values[..n].iter().enumerate() {
                let delta = lo.abs_diff(v);
                if delta == 0 {
                    continue;
                }
                let lane = idx & (FASTLANES_LANES - 1);
                let step = idx >> 4;
                let step_bit = 1u64 << step;
                let mut rem = delta;
                while rem != 0 {
                    let b = rem.trailing_zeros() as usize;
                    planes[b * FASTLANES_LANES + lane] |= step_bit;
                    rem &= rem - 1;
                }
            }
        }

        Self {
            len: n as u16,
            bit_width: bw,
            base_min: lo,
            block_max: hi,
            block_sum: bsum,
            planes,
        }
    }

    /// Serialized byte footprint of this compressed block (`header + 128 * bit_width`).
    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        24 + self.planes.len() * 8
    }

    /// Decode a single element at `idx` (`0..self.len`) in $O(\text{bit\_width})$ (`0` heap allocs).
    #[inline]
    pub fn get(&self, idx: usize) -> Option<i64> {
        if idx >= usize::from(self.len) {
            return None;
        }
        if self.bit_width == 0 {
            return Some(self.base_min);
        }
        let lane = idx & (FASTLANES_LANES - 1);
        let step = idx >> 4;
        let mut delta = 0u64;
        for b in 0..usize::from(self.bit_width) {
            let bit = (self.planes[b * FASTLANES_LANES + lane] >> step) & 1;
            delta |= bit << b;
        }
        Some(self.base_min.wrapping_add_unsigned(delta))
    }

    /// Unpack all `self.len` values into `out` (`16` lanes reconstructed in L1 registers).
    pub fn unpack_into(&self, out: &mut Vec<i64>) {
        let n = usize::from(self.len);
        if n == 0 {
            return;
        }
        if self.bit_width == 0 {
            out.extend(std::iter::repeat_n(self.base_min, n));
            return;
        }
        let mut buf = [self.base_min; FASTLANES_BLOCK_LEN];
        let bw = usize::from(self.bit_width);
        for step in 0..FASTLANES_STEPS {
            let base_idx = step * FASTLANES_LANES;
            if base_idx >= n {
                break;
            }
            let mut lane_deltas = [0u64; FASTLANES_LANES];
            for b in 0..bw {
                let p_off = b * FASTLANES_LANES;
                for lane in 0..FASTLANES_LANES {
                    let bit = (self.planes[p_off + lane] >> step) & 1;
                    lane_deltas[lane] |= bit << b;
                }
            }
            let valid_lanes = (n - base_idx).min(FASTLANES_LANES);
            for lane in 0..valid_lanes {
                buf[base_idx + lane] = self.base_min.wrapping_add_unsigned(lane_deltas[lane]);
            }
        }
        out.extend_from_slice(&buf[..n]);
    }

    /// Fused `WHERE val BETWEEN lo AND hi` returning `(matched_rows, matched_sum, unpacked_flag)`.
    #[inline]
    pub fn scan_between(&self, lo: i64, hi: i64) -> (u64, i128, bool) {
        let n = usize::from(self.len);
        if n == 0 || hi < self.base_min || lo > self.block_max {
            return (0, 0, false);
        }
        if lo <= self.base_min && self.block_max <= hi {
            return (n as u64, self.block_sum, false);
        }
        if self.bit_width == 0 {
            // `base_min == block_max`, already checked overlap above -> all `n` match
            return (n as u64, self.block_sum, false);
        }

        let bw = usize::from(self.bit_width);
        let mut cnt = 0u64;
        let mut sum = 0i128;
        for step in 0..FASTLANES_STEPS {
            let base_idx = step * FASTLANES_LANES;
            if base_idx >= n {
                break;
            }
            let mut lane_deltas = [0u64; FASTLANES_LANES];
            for b in 0..bw {
                let p_off = b * FASTLANES_LANES;
                for lane in 0..FASTLANES_LANES {
                    let bit = (self.planes[p_off + lane] >> step) & 1;
                    lane_deltas[lane] |= bit << b;
                }
            }
            let valid_lanes = (n - base_idx).min(FASTLANES_LANES);
            for &d in &lane_deltas[..valid_lanes] {
                let v = self.base_min.wrapping_add_unsigned(d);
                if v >= lo && v <= hi {
                    cnt += 1;
                    sum += i128::from(v);
                }
            }
        }
        (cnt, sum, true)
    }
}

/// Multi-block `FastLanes-1024` compressed integer column with summary telemetry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastLanesColumn {
    pub handle: String,
    pub total_rows: usize,
    pub global_min: i64,
    pub global_max: i64,
    pub blocks: Vec<FastLanesBlock1024>,
}

/// Telemetry receipt returned when encoding a `FastLanesColumn`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastLanesEncodeReceipt {
    pub handle: String,
    pub total_rows: usize,
    pub num_blocks: usize,
    pub raw_i64_bytes: usize,
    pub compressed_bytes: usize,
    pub compression_ratio: f64,
    pub avg_bits_per_int: f64,
    pub zero_bit_blocks: usize,
    pub global_min: i64,
    pub global_max: i64,
}

/// Telemetry receipt returned by a fused `FastLanesColumn::scan_between` query.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastLanesScanReceipt {
    pub handle: String,
    pub query_lo: i64,
    pub query_hi: i64,
    pub total_rows: usize,
    pub total_blocks: usize,
    pub blocks_skipped_disjoint: usize,
    pub blocks_full_cover_o1: usize,
    pub blocks_boundary_unpacked: usize,
    pub matched_rows: u64,
    pub matched_sum: i128,
    pub matched_mean: Option<f64>,
    pub block_skip_or_o1_ratio: f64,
}

impl FastLanesColumn {
    /// Encode an arbitrary slice of `i64` values into `1,024`-element `FastLanesBlock1024` blocks.
    pub fn encode(handle: impl Into<String>, values: &[i64]) -> (Self, FastLanesEncodeReceipt) {
        let handle = handle.into();
        let mut blocks = Vec::with_capacity(values.len().div_ceil(FASTLANES_BLOCK_LEN));
        let mut global_min = i64::MAX;
        let mut global_max = i64::MIN;
        let mut zero_bit_blocks = 0usize;
        let mut compressed_bytes = 0usize;

        for chunk in values.chunks(FASTLANES_BLOCK_LEN) {
            let blk = FastLanesBlock1024::encode(chunk);
            if blk.len > 0 {
                if blk.base_min < global_min {
                    global_min = blk.base_min;
                }
                if blk.block_max > global_max {
                    global_max = blk.block_max;
                }
                if blk.bit_width == 0 {
                    zero_bit_blocks += 1;
                }
            }
            compressed_bytes += blk.compressed_bytes();
            blocks.push(blk);
        }
        if values.is_empty() {
            global_min = 0;
            global_max = 0;
        }
        let raw_i64_bytes = values.len() * 8;
        let compression_ratio = if compressed_bytes > 0 {
            raw_i64_bytes as f64 / compressed_bytes as f64
        } else {
            1.0
        };
        let avg_bits_per_int = if !values.is_empty() {
            (compressed_bytes as f64 * 8.0) / (values.len() as f64)
        } else {
            0.0
        };
        let receipt = FastLanesEncodeReceipt {
            handle: handle.clone(),
            total_rows: values.len(),
            num_blocks: blocks.len(),
            raw_i64_bytes,
            compressed_bytes,
            compression_ratio,
            avg_bits_per_int,
            zero_bit_blocks,
            global_min,
            global_max,
        };
        (
            Self {
                handle,
                total_rows: values.len(),
                global_min,
                global_max,
                blocks,
            },
            receipt,
        )
    }

    /// Losslessly reconstruct all values for exact round-trip verification.
    pub fn decode_all(&self) -> Vec<i64> {
        let mut out = Vec::with_capacity(self.total_rows);
        for blk in &self.blocks {
            blk.unpack_into(&mut out);
        }
        out
    }

    /// Execute fused `WHERE val BETWEEN lo AND hi` with $O(1)$ disjoint skip & $O(1)$ full-cover `SUM`.
    pub fn scan_between(&self, lo: i64, hi: i64) -> FastLanesScanReceipt {
        let total_blocks = self.blocks.len();
        if total_blocks == 0 || lo > hi || hi < self.global_min || lo > self.global_max {
            return FastLanesScanReceipt {
                handle: self.handle.clone(),
                query_lo: lo,
                query_hi: hi,
                total_rows: self.total_rows,
                total_blocks,
                blocks_skipped_disjoint: total_blocks,
                blocks_full_cover_o1: 0,
                blocks_boundary_unpacked: 0,
                matched_rows: 0,
                matched_sum: 0,
                matched_mean: None,
                block_skip_or_o1_ratio: if total_blocks > 0 { 1.0 } else { 0.0 },
            };
        }

        let mut skipped = 0usize;
        let mut full_o1 = 0usize;
        let mut unpacked = 0usize;
        let mut matched_rows = 0u64;
        let mut matched_sum = 0i128;

        for blk in &self.blocks {
            let n = usize::from(blk.len);
            if n == 0 || hi < blk.base_min || lo > blk.block_max {
                skipped += 1;
                continue;
            }
            if lo <= blk.base_min && blk.block_max <= hi {
                full_o1 += 1;
                matched_rows += n as u64;
                matched_sum += blk.block_sum;
                continue;
            }
            let (c, s, did_unpack) = blk.scan_between(lo, hi);
            if did_unpack {
                unpacked += 1;
            } else {
                full_o1 += 1;
            }
            matched_rows += c;
            matched_sum += s;
        }

        let matched_mean = if matched_rows > 0 {
            Some(matched_sum as f64 / matched_rows as f64)
        } else {
            None
        };
        let block_skip_or_o1_ratio = if total_blocks > 0 {
            (skipped + full_o1) as f64 / total_blocks as f64
        } else {
            0.0
        };

        FastLanesScanReceipt {
            handle: self.handle.clone(),
            query_lo: lo,
            query_hi: hi,
            total_rows: self.total_rows,
            total_blocks,
            blocks_skipped_disjoint: skipped,
            blocks_full_cover_o1: full_o1,
            blocks_boundary_unpacked: unpacked,
            matched_rows,
            matched_sum,
            matched_mean,
            block_skip_or_o1_ratio,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fastlanes_1024_roundtrip_and_fused_scan_exact() {
        let mut vals = Vec::with_capacity(10_000);
        // Block 0..2: constant runs (`bit_width = 0`)
        vals.extend(std::iter::repeat_n(4200i64, 2048));
        // Remaining blocks: narrow 4-bit..7-bit telemetry + negative offsets
        for i in 2048..10_000 {
            let bucket = (i / 1024) as i64 * 1_000;
            let noise = ((i * 37 + 11) % 13) as i64 - 6;
            vals.push(bucket + noise);
        }

        let (col, enc_rcpt) = FastLanesColumn::encode("test_sensor", &vals);
        assert_eq!(enc_rcpt.total_rows, 10_000);
        assert_eq!(enc_rcpt.zero_bit_blocks, 2);
        assert!(enc_rcpt.compression_ratio > 8.0);

        let decoded = col.decode_all();
        assert_eq!(decoded, vals);

        for (lo, hi) in [
            (-5000, 50_000),
            (1995, 4205),
            (4200, 4200),
            (2990, 5005),
            (99_000, 120_000),
        ] {
            let rcpt = col.scan_between(lo, hi);
            let mut oracle_cnt = 0u64;
            let mut oracle_sum = 0i128;
            for &v in &vals {
                if v >= lo && v <= hi {
                    oracle_cnt += 1;
                    oracle_sum += i128::from(v);
                }
            }
            assert_eq!(rcpt.matched_rows, oracle_cnt);
            assert_eq!(rcpt.matched_sum, oracle_sum);
        }
    }
}
