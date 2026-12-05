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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
    #[inline]
    pub fn decode_into(&self, out: &mut Vec<i64>) {
        self.unpack_into(out);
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

// ============================================================================
// SIGMOD 2023 FastLanes × BtrBlocks Cascaded Page Frame (`JFL3\x01` + CRC-32)
// ============================================================================

const JFL3_MAGIC: &[u8; 4] = b"JFL3";

fn jfl3_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Per-`1,024`-row cascaded block representation combining `Constant`, `RLE`, `Dict -> FastLanes`,
/// `Delta -> FastLanes`, and `FOR -> FastLanes` (`SIGMOD 2023` Afroozeh & Boncz × Kuschewski et al.).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CascadeBlockMode {
    /// All values in block equal `base_min` (`0` payload bytes).
    Constant,
    /// Run-Length Encoded `(run_value, run_len)` pairs (`run_lengths.iter().sum() == len`).
    Rle {
        values: Vec<i64>,
        run_lengths: Vec<u16>,
    },
    /// Dictionary of `<= 64` sorted `i64` keys + sub-byte `FastLanes-1024` bit-packed codes (`0..D`).
    DictFastLanes {
        dict: Vec<i64>,
        codes: FastLanesBlock1024,
    },
    /// First value + `FastLanes-1024` bit-packed consecutive first-order deltas `v[i] - v[i-1]`.
    DeltaFastLanes {
        first_val: i64,
        deltas: FastLanesBlock1024,
    },
    /// Standard Frame-of-Reference (`FOR`) transposed `FastLanes-1024` bit-planes.
    ForFastLanes(FastLanesBlock1024),
}

/// Single `<= 1,024`-row cascaded `JFL3\x01` block with exact zone & sum metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FastLanesCascadeBlock {
    pub len: u16,
    pub base_min: i64,
    pub block_max: i64,
    pub block_sum: i128,
    pub mode: CascadeBlockMode,
}

impl FastLanesCascadeBlock {
    /// Automatically select the minimum-byte lossless encoding across `Constant`, `RLE`,
    /// `DictFastLanes`, `DeltaFastLanes`, and `ForFastLanes` for up to `1,024` `i64` values.
    pub fn encode_optimal(values: &[i64]) -> Self {
        let n = values.len().min(FASTLANES_BLOCK_LEN);
        if n == 0 {
            return Self {
                len: 0,
                base_min: 0,
                block_max: 0,
                block_sum: 0,
                mode: CascadeBlockMode::Constant,
            };
        }
        let slice = &values[..n];
        let mut lo = i64::MAX;
        let mut hi = i64::MIN;
        let mut bsum: i128 = 0;
        for &v in slice {
            lo = lo.min(v);
            hi = hi.max(v);
            bsum += i128::from(v);
        }
        if lo == hi {
            return Self {
                len: n as u16,
                base_min: lo,
                block_max: hi,
                block_sum: bsum,
                mode: CascadeBlockMode::Constant,
            };
        }

        // Baseline: pure `FOR` `FastLanesBlock1024`
        let for_blk = FastLanesBlock1024::encode(slice);
        let mut best_bytes = 35usize + usize::from(for_blk.bit_width) * 128;
        let mut best_mode = CascadeBlockMode::ForFastLanes(for_blk);

        // Candidate 1: `RLE` (`2 + 10 * num_runs` bytes)
        let mut r_vals = Vec::new();
        let mut r_lens = Vec::new();
        let mut cur_v = slice[0];
        let mut cur_l = 1u16;
        let mut rle_viable = true;
        for &v in &slice[1..] {
            if v == cur_v {
                cur_l += 1;
            } else {
                r_vals.push(cur_v);
                r_lens.push(cur_l);
                if 35 + (r_vals.len() + 1) * 10 >= best_bytes {
                    rle_viable = false;
                    break;
                }
                cur_v = v;
                cur_l = 1;
            }
        }
        if rle_viable {
            r_vals.push(cur_v);
            r_lens.push(cur_l);
            let rle_bytes = 35 + 2 + r_vals.len() * 10;
            if rle_bytes < best_bytes {
                best_bytes = rle_bytes;
                best_mode = CascadeBlockMode::Rle {
                    values: r_vals,
                    run_lengths: r_lens,
                };
            }
        }

        // Candidate 2: `DictFastLanes` when distinct count `<= 64`
        let mut uniq: Vec<i64> = Vec::with_capacity(65);
        let mut dict_ok = true;
        for &v in slice {
            if let Err(pos) = uniq.binary_search(&v) {
                if uniq.len() >= 64 {
                    dict_ok = false;
                    break;
                }
                uniq.insert(pos, v);
            }
        }
        if dict_ok && uniq.len() >= 2 {
            let mut code_i64 = Vec::with_capacity(n);
            for &v in slice {
                let idx = uniq.binary_search(&v).unwrap_or(0) as i64;
                code_i64.push(idx);
            }
            let code_blk = FastLanesBlock1024::encode(&code_i64);
            let dict_bytes = 35 + 2 + uniq.len() * 8 + 19 + usize::from(code_blk.bit_width) * 128;
            if dict_bytes < best_bytes {
                best_bytes = dict_bytes;
                best_mode = CascadeBlockMode::DictFastLanes {
                    dict: uniq,
                    codes: code_blk,
                };
            }
        }

        // Candidate 3: `DeltaFastLanes` (`v[i] - v[i-1]` when signed deltas do not overflow `i64`)
        if n >= 2 {
            let mut deltas = Vec::with_capacity(n - 1);
            let mut delta_ok = true;
            for w in slice.windows(2) {
                if let Some(d) = w[1].checked_sub(w[0]) {
                    deltas.push(d);
                } else {
                    delta_ok = false;
                    break;
                }
            }
            if delta_ok {
                let d_blk = FastLanesBlock1024::encode(&deltas);
                let delta_bytes = 35 + 8 + 19 + usize::from(d_blk.bit_width) * 128;
                if delta_bytes < best_bytes {
                    best_mode = CascadeBlockMode::DeltaFastLanes {
                        first_val: slice[0],
                        deltas: d_blk,
                    };
                }
            }
        }

        Self {
            len: n as u16,
            base_min: lo,
            block_max: hi,
            block_sum: bsum,
            mode: best_mode,
        }
    }

    /// Decode all `self.len` values into `out`.
    pub fn decode_into(&self, out: &mut Vec<i64>) {
        let n = usize::from(self.len);
        if n == 0 {
            return;
        }
        match &self.mode {
            CascadeBlockMode::Constant => {
                out.extend(std::iter::repeat_n(self.base_min, n));
            }
            CascadeBlockMode::Rle {
                values,
                run_lengths,
            } => {
                for (&v, &rl) in values.iter().zip(run_lengths.iter()) {
                    out.extend(std::iter::repeat_n(v, usize::from(rl)));
                }
            }
            CascadeBlockMode::DictFastLanes { dict, codes } => {
                let mut code_buf = Vec::with_capacity(n);
                codes.decode_into(&mut code_buf);
                for c in code_buf {
                    let v = dict.get(c as usize).copied().unwrap_or(self.base_min);
                    out.push(v);
                }
            }
            CascadeBlockMode::DeltaFastLanes { first_val, deltas } => {
                out.push(*first_val);
                let mut d_buf = Vec::with_capacity(n.saturating_sub(1));
                deltas.decode_into(&mut d_buf);
                let mut cur = *first_val;
                for d in d_buf {
                    cur = cur.wrapping_add(d);
                    out.push(cur);
                }
            }
            CascadeBlockMode::ForFastLanes(blk) => {
                blk.decode_into(out);
            }
        }
    }

    /// Evaluate `lo <= v <= hi` (`COUNT + SUM`) on a boundary block without unnecessary materialization.
    pub fn scan_boundary_between(&self, lo: i64, hi: i64) -> (u64, i128) {
        let n = usize::from(self.len);
        if n == 0 || lo > hi || hi < self.base_min || lo > self.block_max {
            return (0, 0);
        }
        if lo <= self.base_min && self.block_max <= hi {
            return (n as u64, self.block_sum);
        }
        match &self.mode {
            CascadeBlockMode::Constant => {
                if self.base_min >= lo && self.base_min <= hi {
                    (n as u64, self.block_sum)
                } else {
                    (0, 0)
                }
            }
            CascadeBlockMode::Rle {
                values,
                run_lengths,
            } => {
                let mut cnt = 0u64;
                let mut sum = 0i128;
                for (&v, &rl) in values.iter().zip(run_lengths.iter()) {
                    if v >= lo && v <= hi {
                        let r64 = u64::from(rl);
                        cnt += r64;
                        sum += i128::from(v) * i128::from(r64);
                    }
                }
                (cnt, sum)
            }
            CascadeBlockMode::DictFastLanes { dict, codes } => {
                // Sorted `dict` (`<= 64` entries): matching codes form a single contiguous code range `[c_lo..=c_hi]`!
                let c_lo = dict.partition_point(|&dv| dv < lo);
                let c_hi_excl = dict.partition_point(|&dv| dv <= hi);
                if c_lo >= c_hi_excl {
                    return (0, 0);
                }
                let mut code_buf = Vec::with_capacity(n);
                codes.decode_into(&mut code_buf);
                let mut cnt = 0u64;
                let mut sum = 0i128;
                let c_lo_i = c_lo as i64;
                let c_hi_i = (c_hi_excl - 1) as i64;
                for c in code_buf {
                    if c >= c_lo_i && c <= c_hi_i {
                        cnt += 1;
                        sum += i128::from(dict[c as usize]);
                    }
                }
                (cnt, sum)
            }
            CascadeBlockMode::DeltaFastLanes { first_val, deltas } => {
                let mut cnt = 0u64;
                let mut sum = 0i128;
                let mut cur = *first_val;
                if cur >= lo && cur <= hi {
                    cnt += 1;
                    sum += i128::from(cur);
                }
                let mut d_buf = Vec::with_capacity(n.saturating_sub(1));
                deltas.decode_into(&mut d_buf);
                for d in d_buf {
                    cur = cur.wrapping_add(d);
                    if cur >= lo && cur <= hi {
                        cnt += 1;
                        sum += i128::from(cur);
                    }
                }
                (cnt, sum)
            }
            CascadeBlockMode::ForFastLanes(blk) => {
                let (c, s, _) = blk.scan_between(lo, hi);
                (c, s)
            }
        }
    }
}

/// Receipt emitted by [`FastLanesCascadeColumn::encode`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastLanesCascadeEncodeReceipt {
    pub handle: String,
    pub total_rows: usize,
    pub total_blocks: usize,
    pub constant_blocks: usize,
    pub rle_blocks: usize,
    pub dict_blocks: usize,
    pub delta_blocks: usize,
    pub for_blocks: usize,
    pub raw_i64_bytes: usize,
    pub pure_for_bytes: usize,
    pub jfl3_wire_bytes: usize,
    pub compression_ratio: f64,
    pub gain_over_pure_for_ratio: f64,
}

/// Receipt emitted by [`FastLanesCascadeColumn::scan_between`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastLanesCascadeScanReceipt {
    pub handle: String,
    pub query_lo: i64,
    pub query_hi: i64,
    pub total_rows: usize,
    pub total_blocks: usize,
    pub blocks_skipped_disjoint: usize,
    pub blocks_full_cover_o1: usize,
    pub blocks_boundary_evaluated: usize,
    pub matched_rows: u64,
    pub matched_sum: i128,
    pub jfl3_wire_bytes: usize,
    pub compression_ratio: f64,
}

/// `JFL3\x01` Cascaded `FastLanes-1024` Column (`Constant | RLE | DictFastLanes | DeltaFastLanes | ForFastLanes`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FastLanesCascadeColumn {
    pub handle: String,
    pub total_rows: usize,
    pub global_min: i64,
    pub global_max: i64,
    pub blocks: Vec<FastLanesCascadeBlock>,
}

fn write_fl_block1024(out: &mut Vec<u8>, b: &FastLanesBlock1024) {
    out.extend_from_slice(&b.len.to_le_bytes());
    out.push(b.bit_width);
    out.extend_from_slice(&b.base_min.to_le_bytes());
    out.extend_from_slice(&b.block_max.to_le_bytes());
    out.extend_from_slice(&b.block_sum.to_le_bytes());
    for &w in &b.planes {
        out.extend_from_slice(&w.to_le_bytes());
    }
}

fn read_fl_block1024(buf: &[u8], pos: &mut usize) -> Result<FastLanesBlock1024, String> {
    let hdr = buf
        .get(*pos..*pos + 35)
        .ok_or_else(|| "unexpected EOF reading FastLanesBlock1024 in JFL3".to_string())?;
    *pos += 35;
    let len = u16::from_le_bytes([hdr[0], hdr[1]]);
    let bit_width = hdr[2];
    if len > FASTLANES_BLOCK_LEN as u16 || bit_width > 64 {
        return Err("invalid FastLanesBlock1024 len or bit_width in JFL3".to_string());
    }
    let base_min = i64::from_le_bytes([
        hdr[3], hdr[4], hdr[5], hdr[6], hdr[7], hdr[8], hdr[9], hdr[10],
    ]);
    let block_max = i64::from_le_bytes([
        hdr[11], hdr[12], hdr[13], hdr[14], hdr[15], hdr[16], hdr[17], hdr[18],
    ]);
    let mut sum_b = [0u8; 16];
    sum_b.copy_from_slice(&hdr[19..35]);
    let block_sum = i128::from_le_bytes(sum_b);
    let n_words = usize::from(bit_width) * FASTLANES_LANES;
    let byte_len = n_words * 8;
    let p_slice = buf
        .get(*pos..*pos + byte_len)
        .ok_or_else(|| "unexpected EOF reading FastLanes bit-planes in JFL3".to_string())?;
    *pos += byte_len;
    let mut planes = Vec::with_capacity(n_words);
    for ch in p_slice.chunks_exact(8) {
        planes.push(u64::from_le_bytes([
            ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
        ]));
    }
    Ok(FastLanesBlock1024 {
        len,
        bit_width,
        base_min,
        block_max,
        block_sum,
        planes,
    })
}

impl FastLanesCascadeColumn {
    /// Lightweight encoder skipping baseline pure-FOR comparison (used for `.jcol` `I64` pages).
    pub fn encode_fast(handle: impl Into<String>, values: &[i64]) -> Self {
        let mut blocks = Vec::with_capacity(values.len().div_ceil(FASTLANES_BLOCK_LEN));
        let mut gmin = i64::MAX;
        let mut gmax = i64::MIN;
        for chunk in values.chunks(FASTLANES_BLOCK_LEN) {
            let blk = FastLanesCascadeBlock::encode_optimal(chunk);
            if blk.len > 0 {
                gmin = gmin.min(blk.base_min);
                gmax = gmax.max(blk.block_max);
            }
            blocks.push(blk);
        }
        if values.is_empty() {
            gmin = 0;
            gmax = 0;
        }
        Self {
            handle: handle.into(),
            total_rows: values.len(),
            global_min: gmin,
            global_max: gmax,
            blocks,
        }
    }

    /// Count blocks per cascade mode `[Constant, RLE, DictFastLanes, DeltaFastLanes, ForFastLanes]`.
    pub fn mode_counts(&self) -> [u32; 5] {
        let mut counts = [0u32; 5];
        for blk in &self.blocks {
            match &blk.mode {
                CascadeBlockMode::Constant => counts[0] += 1,
                CascadeBlockMode::Rle { .. } => counts[1] += 1,
                CascadeBlockMode::DictFastLanes { .. } => counts[2] += 1,
                CascadeBlockMode::DeltaFastLanes { .. } => counts[3] += 1,
                CascadeBlockMode::ForFastLanes(_) => counts[4] += 1,
            }
        }
        counts
    }

    /// Decode a subset of sorted or unsorted row indices from `self.blocks`.
    pub fn decode_selected(&self, rows: &[u32]) -> Vec<i64> {
        let mut out = vec![0i64; self.total_rows];
        let mut cur_blk_idx = usize::MAX;
        let mut scratch = Vec::with_capacity(FASTLANES_BLOCK_LEN);
        for &r_u32 in rows {
            let ri = r_u32 as usize;
            if ri >= self.total_rows {
                continue;
            }
            let b_idx = ri >> 10;
            if b_idx != cur_blk_idx {
                scratch.clear();
                self.blocks[b_idx].decode_into(&mut scratch);
                cur_blk_idx = b_idx;
            }
            out[ri] = scratch[ri & 1023];
        }
        out
    }

    /// Compress `values` into a `FastLanesCascadeColumn` + wire-verified `JFL3\x01` receipt.
    pub fn encode(
        handle: impl Into<String>,
        values: &[i64],
    ) -> (Self, FastLanesCascadeEncodeReceipt) {
        let handle = handle.into();
        let (pure_for_col, pure_for_rcpt) = FastLanesColumn::encode(handle.clone(), values);
        drop(pure_for_col);

        let mut blocks = Vec::with_capacity(values.len().div_ceil(FASTLANES_BLOCK_LEN));
        let mut gmin = i64::MAX;
        let mut gmax = i64::MIN;
        let mut c_cnt = 0usize;
        let mut r_cnt = 0usize;
        let mut d_cnt = 0usize;
        let mut dl_cnt = 0usize;
        let mut f_cnt = 0usize;

        for chunk in values.chunks(FASTLANES_BLOCK_LEN) {
            let blk = FastLanesCascadeBlock::encode_optimal(chunk);
            if blk.len > 0 {
                gmin = gmin.min(blk.base_min);
                gmax = gmax.max(blk.block_max);
            }
            match &blk.mode {
                CascadeBlockMode::Constant => c_cnt += 1,
                CascadeBlockMode::Rle { .. } => r_cnt += 1,
                CascadeBlockMode::DictFastLanes { .. } => d_cnt += 1,
                CascadeBlockMode::DeltaFastLanes { .. } => dl_cnt += 1,
                CascadeBlockMode::ForFastLanes(_) => f_cnt += 1,
            }
            blocks.push(blk);
        }
        if values.is_empty() {
            gmin = 0;
            gmax = 0;
        }

        let col = Self {
            handle: handle.clone(),
            total_rows: values.len(),
            global_min: gmin,
            global_max: gmax,
            blocks,
        };
        let wire = col.to_jfl3_bytes();
        let raw_bytes = values.len() * 8;
        let wire_len = wire.len();
        let ratio = if wire_len > 0 && raw_bytes > 0 {
            raw_bytes as f64 / wire_len as f64
        } else {
            1.0
        };
        let gain_for = if wire_len > 0 && pure_for_rcpt.compressed_bytes > 0 {
            pure_for_rcpt.compressed_bytes as f64 / wire_len as f64
        } else {
            1.0
        };

        let rcpt = FastLanesCascadeEncodeReceipt {
            handle,
            total_rows: values.len(),
            total_blocks: col.blocks.len(),
            constant_blocks: c_cnt,
            rle_blocks: r_cnt,
            dict_blocks: d_cnt,
            delta_blocks: dl_cnt,
            for_blocks: f_cnt,
            raw_i64_bytes: raw_bytes,
            pure_for_bytes: pure_for_rcpt.compressed_bytes,
            jfl3_wire_bytes: wire_len,
            compression_ratio: ratio,
            gain_over_pure_for_ratio: gain_for,
        };
        (col, rcpt)
    }

    /// Decode all `total_rows` `i64` values losslessly.
    pub fn decode_all(&self) -> Vec<i64> {
        let mut out = Vec::with_capacity(self.total_rows);
        for blk in &self.blocks {
            blk.decode_into(&mut out);
        }
        out
    }

    /// Execute fused `WHERE val BETWEEN lo AND hi` over cascaded blocks.
    pub fn scan_between(&self, lo: i64, hi: i64) -> FastLanesCascadeScanReceipt {
        let total_blocks = self.blocks.len();
        let wire_len = self.to_jfl3_bytes().len();
        let raw_bytes = self.total_rows * 8;
        let ratio = if wire_len > 0 && raw_bytes > 0 {
            raw_bytes as f64 / wire_len as f64
        } else {
            1.0
        };

        if total_blocks == 0 || lo > hi || hi < self.global_min || lo > self.global_max {
            return FastLanesCascadeScanReceipt {
                handle: self.handle.clone(),
                query_lo: lo,
                query_hi: hi,
                total_rows: self.total_rows,
                total_blocks,
                blocks_skipped_disjoint: total_blocks,
                blocks_full_cover_o1: 0,
                blocks_boundary_evaluated: 0,
                matched_rows: 0,
                matched_sum: 0,
                jfl3_wire_bytes: wire_len,
                compression_ratio: ratio,
            };
        }

        let mut skipped = 0usize;
        let mut full_o1 = 0usize;
        let mut boundary = 0usize;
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
            boundary += 1;
            let (c, s) = blk.scan_boundary_between(lo, hi);
            matched_rows += c;
            matched_sum += s;
        }

        FastLanesCascadeScanReceipt {
            handle: self.handle.clone(),
            query_lo: lo,
            query_hi: hi,
            total_rows: self.total_rows,
            total_blocks,
            blocks_skipped_disjoint: skipped,
            blocks_full_cover_o1: full_o1,
            blocks_boundary_evaluated: boundary,
            matched_rows,
            matched_sum,
            jfl3_wire_bytes: wire_len,
            compression_ratio: ratio,
        }
    }

    /// Serialize into self-framing `JFL3\x01` + `CRC-32` disk page bytes.
    pub fn to_jfl3_bytes(&self) -> Vec<u8> {
        let mut body = Vec::with_capacity(64 + self.blocks.len() * 64);
        let hb = self.handle.as_bytes();
        body.extend_from_slice(&(hb.len() as u32).to_le_bytes());
        body.extend_from_slice(hb);
        body.extend_from_slice(&(self.total_rows as u64).to_le_bytes());
        body.extend_from_slice(&self.global_min.to_le_bytes());
        body.extend_from_slice(&self.global_max.to_le_bytes());
        body.extend_from_slice(&(self.blocks.len() as u32).to_le_bytes());

        for blk in &self.blocks {
            body.extend_from_slice(&blk.len.to_le_bytes());
            body.extend_from_slice(&blk.base_min.to_le_bytes());
            body.extend_from_slice(&blk.block_max.to_le_bytes());
            body.extend_from_slice(&blk.block_sum.to_le_bytes());
            match &blk.mode {
                CascadeBlockMode::Constant => {
                    body.push(0u8);
                }
                CascadeBlockMode::Rle {
                    values,
                    run_lengths,
                } => {
                    body.push(1u8);
                    body.extend_from_slice(&(values.len() as u16).to_le_bytes());
                    for (&v, &rl) in values.iter().zip(run_lengths.iter()) {
                        body.extend_from_slice(&v.to_le_bytes());
                        body.extend_from_slice(&rl.to_le_bytes());
                    }
                }
                CascadeBlockMode::DictFastLanes { dict, codes } => {
                    body.push(2u8);
                    body.extend_from_slice(&(dict.len() as u16).to_le_bytes());
                    for &dv in dict {
                        body.extend_from_slice(&dv.to_le_bytes());
                    }
                    write_fl_block1024(&mut body, codes);
                }
                CascadeBlockMode::DeltaFastLanes { first_val, deltas } => {
                    body.push(3u8);
                    body.extend_from_slice(&first_val.to_le_bytes());
                    write_fl_block1024(&mut body, deltas);
                }
                CascadeBlockMode::ForFastLanes(fblk) => {
                    body.push(4u8);
                    write_fl_block1024(&mut body, fblk);
                }
            }
        }

        let crc = jfl3_crc32(&body);
        let mut out = Vec::with_capacity(13 + body.len());
        out.extend_from_slice(JFL3_MAGIC);
        out.push(0x01);
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    /// Deserialize from `JFL3\x01` + `CRC-32` bytes, rejecting tampered or truncated frames.
    pub fn from_jfl3_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 13 || &bytes[0..4] != JFL3_MAGIC || bytes[4] != 0x01 {
            return Err("invalid JFL3\\x01 frame header".to_string());
        }
        let expected_crc = u32::from_le_bytes([bytes[5], bytes[6], bytes[7], bytes[8]]);
        let body_len = u32::from_le_bytes([bytes[9], bytes[10], bytes[11], bytes[12]]) as usize;
        if bytes.len() != 13 + body_len {
            return Err("JFL3\\x01 frame length mismatch".to_string());
        }
        let body = &bytes[13..];
        if jfl3_crc32(body) != expected_crc {
            return Err("JFL3\\x01 CRC32 verification failed".to_string());
        }

        let mut pos = 0usize;
        let hlen_b = body
            .get(pos..pos + 4)
            .ok_or_else(|| "unexpected EOF in JFL3 handle len".to_string())?;
        pos += 4;
        let hlen = u32::from_le_bytes([hlen_b[0], hlen_b[1], hlen_b[2], hlen_b[3]]) as usize;
        let hslice = body
            .get(pos..pos + hlen)
            .ok_or_else(|| "unexpected EOF in JFL3 handle".to_string())?;
        pos += hlen;
        let handle = std::str::from_utf8(hslice)
            .map_err(|e| format!("invalid UTF-8 handle in JFL3: {e}"))?
            .to_string();

        let meta_s = body
            .get(pos..pos + 28)
            .ok_or_else(|| "unexpected EOF in JFL3 column metadata".to_string())?;
        pos += 28;
        let total_rows = u64::from_le_bytes([
            meta_s[0], meta_s[1], meta_s[2], meta_s[3], meta_s[4], meta_s[5], meta_s[6], meta_s[7],
        ]) as usize;
        let global_min = i64::from_le_bytes([
            meta_s[8], meta_s[9], meta_s[10], meta_s[11], meta_s[12], meta_s[13], meta_s[14],
            meta_s[15],
        ]);
        let global_max = i64::from_le_bytes([
            meta_s[16], meta_s[17], meta_s[18], meta_s[19], meta_s[20], meta_s[21], meta_s[22],
            meta_s[23],
        ]);
        let n_blocks =
            u32::from_le_bytes([meta_s[24], meta_s[25], meta_s[26], meta_s[27]]) as usize;
        if n_blocks > body.len().saturating_sub(pos) {
            return Err("corrupt block count in JFL3".to_string());
        }

        let mut blocks = Vec::with_capacity(n_blocks);
        for _ in 0..n_blocks {
            let bh = body
                .get(pos..pos + 35)
                .ok_or_else(|| "unexpected EOF reading JFL3 block header".to_string())?;
            pos += 35;
            let len = u16::from_le_bytes([bh[0], bh[1]]);
            let base_min = i64::from_le_bytes([
                bh[2], bh[3], bh[4], bh[5], bh[6], bh[7], bh[8], bh[9],
            ]);
            let block_max = i64::from_le_bytes([
                bh[10], bh[11], bh[12], bh[13], bh[14], bh[15], bh[16], bh[17],
            ]);
            let mut bsum_arr = [0u8; 16];
            bsum_arr.copy_from_slice(&bh[18..34]);
            let block_sum = i128::from_le_bytes(bsum_arr);
            let tag = bh[34];

            let mode = match tag {
                0 => CascadeBlockMode::Constant,
                1 => {
                    let rc_b = body
                        .get(pos..pos + 2)
                        .ok_or_else(|| "unexpected EOF in JFL3 RLE count".to_string())?;
                    pos += 2;
                    let rc = u16::from_le_bytes([rc_b[0], rc_b[1]]) as usize;
                    let rslice = body
                        .get(pos..pos + rc * 10)
                        .ok_or_else(|| "unexpected EOF in JFL3 RLE runs".to_string())?;
                    pos += rc * 10;
                    let mut values = Vec::with_capacity(rc);
                    let mut run_lengths = Vec::with_capacity(rc);
                    for ch in rslice.chunks_exact(10) {
                        values.push(i64::from_le_bytes([
                            ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                        ]));
                        run_lengths.push(u16::from_le_bytes([ch[8], ch[9]]));
                    }
                    CascadeBlockMode::Rle {
                        values,
                        run_lengths,
                    }
                }
                2 => {
                    let dc_b = body
                        .get(pos..pos + 2)
                        .ok_or_else(|| "unexpected EOF in JFL3 dict len".to_string())?;
                    pos += 2;
                    let dc = u16::from_le_bytes([dc_b[0], dc_b[1]]) as usize;
                    let dslice = body
                        .get(pos..pos + dc * 8)
                        .ok_or_else(|| "unexpected EOF in JFL3 dict keys".to_string())?;
                    pos += dc * 8;
                    let mut dict = Vec::with_capacity(dc);
                    for ch in dslice.chunks_exact(8) {
                        dict.push(i64::from_le_bytes([
                            ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                        ]));
                    }
                    let codes = read_fl_block1024(body, &mut pos)?;
                    CascadeBlockMode::DictFastLanes { dict, codes }
                }
                3 => {
                    let fv_b = body
                        .get(pos..pos + 8)
                        .ok_or_else(|| "unexpected EOF in JFL3 delta first_val".to_string())?;
                    pos += 8;
                    let first_val = i64::from_le_bytes([
                        fv_b[0], fv_b[1], fv_b[2], fv_b[3], fv_b[4], fv_b[5], fv_b[6], fv_b[7],
                    ]);
                    let deltas = read_fl_block1024(body, &mut pos)?;
                    CascadeBlockMode::DeltaFastLanes { first_val, deltas }
                }
                4 => CascadeBlockMode::ForFastLanes(read_fl_block1024(body, &mut pos)?),
                _ => return Err(format!("unknown JFL3 cascade block tag {tag}")),
            };
            blocks.push(FastLanesCascadeBlock {
                len,
                base_min,
                block_max,
                block_sum,
                mode,
            });
        }
        if pos != body.len() {
            return Err("trailing unparsed bytes in JFL3 body".to_string());
        }
        Ok(Self {
            handle,
            total_rows,
            global_min,
            global_max,
            blocks,
        })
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

    #[test]
    fn test_fastlanes_jfl3_cascade_all_5_modes_and_roundtrip() {
        let mut vals = Vec::with_capacity(6_000);
        // Block 0: Constant (`1,024` identical values)
        vals.extend(std::iter::repeat_n(77_777i64, 1024));
        // Block 1: RLE (`4` long runs of wide sparse integers)
        vals.extend(std::iter::repeat_n(-9_000_000_000_000i64, 256));
        vals.extend(std::iter::repeat_n(12_345_678_901i64, 256));
        vals.extend(std::iter::repeat_n(99_999_999_999_999i64, 256));
        vals.extend(std::iter::repeat_n(-42i64, 256));
        // Block 2: DictFastLanes (`8` sparse 64-bit tenant IDs interleaved every row)
        let tenant_ids = [
            100_000_000_001i64,
            200_000_000_002,
            300_000_000_003,
            400_000_000_004,
            500_000_000_005,
            600_000_000_006,
            700_000_000_007,
            800_000_000_008,
        ];
        for i in 0..1024 {
            vals.push(tenant_ids[(i * 7 + 3) & 7]);
        }
        // Block 3: DeltaFastLanes (monotonic microsecond clock with `100..107 us` jitter)
        let mut ts = 1_700_000_000_000_000i64;
        for i in 0..1024 {
            ts += 100 + ((i * 13) % 8) as i64;
            vals.push(ts);
        }
        // Block 4..5: ForFastLanes (narrow random residuals `0..127` around `50,000`)
        for i in 0..1904 {
            vals.push(50_000 + ((i * 97 + 19) % 91) as i64);
        }

        let (col, rcpt) = FastLanesCascadeColumn::encode("jfl3_test", &vals);
        assert_eq!(rcpt.total_rows, vals.len());
        assert!(rcpt.constant_blocks >= 1);
        assert!(rcpt.rle_blocks >= 1);
        assert!(rcpt.dict_blocks >= 1);
        assert!(rcpt.delta_blocks >= 1);
        assert!(rcpt.for_blocks >= 1);
        assert!(rcpt.gain_over_pure_for_ratio > 2.5);
        assert_eq!(col.decode_all(), vals);

        let mut wire = col.to_jfl3_bytes();
        let restored = FastLanesCascadeColumn::from_jfl3_bytes(&wire).expect("JFL3 decode");
        assert_eq!(restored, col);

        for &(lo, hi) in &[
            (-10_000_000_000_000i64, 900_000_000_000_000_000i64),
            (50_010, 50_060),
            (200_000_000_002, 500_000_000_005),
            (1_700_000_000_020_000, 1_700_000_000_080_000),
            (-50, 80_000),
        ] {
            let sr = restored.scan_between(lo, hi);
            let mut oc = 0u64;
            let mut os = 0i128;
            for &v in &vals {
                if v >= lo && v <= hi {
                    oc += 1;
                    os += i128::from(v);
                }
            }
            assert_eq!(sr.matched_rows, oc, "count mismatch on [{lo}, {hi}]");
            assert_eq!(sr.matched_sum, os, "sum mismatch on [{lo}, {hi}]");
        }

        wire[20] ^= 0xFF;
        assert!(FastLanesCascadeColumn::from_jfl3_bytes(&wire).is_err());
    }

    #[test]
    fn test_jcol_v3_out_of_core_cascade_store_and_exact_scans() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut vals = Vec::with_capacity(49_152);
        for seg in 0..6i64 {
            let base = seg * 100_000;
            for i in 0..8_192i64 {
                if seg == 0 {
                    vals.push(base + 42);
                } else if seg == 1 {
                    vals.push(base + (i / 512) * 1000);
                } else if seg == 2 {
                    vals.push(base + 1_000_000_000 + ((i % 8) * 100_000_000));
                } else if seg == 3 {
                    vals.push(base + i * 3);
                } else {
                    vals.push(base + ((i * 29 + 7) % 64));
                }
            }
        }

        let (store, enc) =
            JcolV3CascadeStore::build_to_dir("v044_jcol_v3_test", dir.path(), &vals, 8_192, false)
                .expect("JcolV3CascadeStore build");
        assert_eq!(enc.total_rows, vals.len());
        assert_eq!(enc.total_segments, 6);
        assert!(enc.disk_compression_ratio > 10.0);

        for &(lo, hi) in &[
            (100_000i64, 102_500i64),
            (300_000, 305_000),
            (1_000_200_000, 1_400_200_000),
            (-100, 2_000_000_000),
            (999_999, 999_999),
        ] {
            let sr = store.scan_between_out_of_core(lo, hi).expect("scan");
            let mut oc = 0u64;
            let mut os = 0i128;
            for &v in &vals {
                if v >= lo && v <= hi {
                    oc += 1;
                    os += i128::from(v);
                }
            }
            assert_eq!(sr.matched_rows, oc, "count mismatch on [{lo}, {hi}]");
            assert_eq!(sr.matched_sum, os, "sum mismatch on [{lo}, {hi}]");
        }

        // Verify ZoneMap skip + O(1) full-cover zero-pread behavior!
        let partial = store
            .scan_between_out_of_core(301_000, 302_000)
            .expect("partial scan");
        assert!(partial.segments_zone_skipped >= 4);
        assert_eq!(partial.segments_pread, 1);

        let full = store
            .scan_between_out_of_core(-10, 2_000_000_000)
            .expect("full scan");
        assert_eq!(full.segments_full_covered, enc.total_segments);
        assert_eq!(full.segments_pread, 0);
        assert_eq!(full.bytes_pread, 0);
    }
}

// ============================================================================
// Out-of-Core `.jcol` v3 Multi-Segment `JFL3\x01` Cascade Store (`JCL3\x01`)
// ============================================================================

/// ZoneMap + encoding header for a single immutable `.jcol` v3 `JFL3\x01` disk segment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JcolV3SegHeader {
    pub seg_idx: usize,
    pub file_name: String,
    pub row_count: usize,
    pub seg_min: i64,
    pub seg_max: i64,
    pub seg_sum: i128,
    pub jfl3_bytes: usize,
    pub crc32: u32,
    /// Block counts: `[constant, rle, dict_fastlanes, delta_fastlanes, for_fastlanes]`.
    pub mode_counts: [u32; 5],
}

/// Encode receipt for [`JcolV3CascadeStore`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JcolV3EncodeReceipt {
    pub handle: String,
    pub segment_dir: String,
    pub total_rows: usize,
    pub segment_rows_cap: usize,
    pub total_segments: usize,
    pub constant_blocks: u32,
    pub rle_blocks: u32,
    pub dict_blocks: u32,
    pub delta_blocks: u32,
    pub for_blocks: u32,
    pub raw_i64_bytes: usize,
    pub total_disk_bytes: usize,
    pub disk_compression_ratio: f64,
}

/// Out-of-core range scan receipt returning ZoneMap skip, full-cover $O(1)$, and `pread` stats.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JcolV3ScanReceipt {
    pub handle: String,
    pub query_lo: i64,
    pub query_hi: i64,
    pub total_rows: usize,
    pub total_segments: usize,
    pub segments_zone_skipped: usize,
    pub segments_full_covered: usize,
    pub segments_pread: usize,
    pub bytes_pread: usize,
    pub blocks_skipped_disjoint: usize,
    pub blocks_full_cover_o1: usize,
    pub blocks_boundary_evaluated: usize,
    pub matched_rows: u64,
    pub matched_sum: i128,
    pub total_disk_bytes: usize,
    pub disk_compression_ratio: f64,
}

/// Out-of-core disk-backed `.jcol` v3 `JFL3\x01` column store keeping only compact ZoneMaps in RAM.
#[derive(Debug)]
pub struct JcolV3CascadeStore {
    pub handle: String,
    pub dir: std::path::PathBuf,
    pub segment_rows_cap: usize,
    pub total_rows: usize,
    pub total_disk_bytes: usize,
    pub segments: Vec<JcolV3SegHeader>,
    pub cleanup_on_drop: bool,
}

impl Drop for JcolV3CascadeStore {
    fn drop(&mut self) {
        if self.cleanup_on_drop {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

impl JcolV3CascadeStore {
    /// Persist `values` into immutable per-segment `.jfl3` files (`JFL3\x01` + `CRC-32`) under `dir`.
    pub fn build_to_dir(
        handle: impl Into<String>,
        dir: &std::path::Path,
        values: &[i64],
        segment_rows_cap: usize,
        cleanup_on_drop: bool,
    ) -> Result<(Self, JcolV3EncodeReceipt), String> {
        let handle = handle.into();
        let seg_cap = segment_rows_cap.clamp(1_024, 262_144);
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("failed to create .jcol v3 dir '{}': {e}", dir.display()))?;

        let mut segments = Vec::with_capacity(values.len().div_ceil(seg_cap));
        let mut total_disk_bytes = 0usize;
        let mut mode_totals = [0u32; 5];

        for (seg_idx, chunk) in values.chunks(seg_cap).enumerate() {
            let seg_handle = format!("{handle}#seg_{seg_idx:06}");
            let jfl3 = FastLanesCascadeColumn::encode_fast(seg_handle, chunk);
            let counts = jfl3.mode_counts();
            for (i, &c) in counts.iter().enumerate() {
                mode_totals[i] = mode_totals[i].saturating_add(c);
            }
            let seg_sum: i128 = jfl3.blocks.iter().map(|b| b.block_sum).sum();
            let seg_min = jfl3.global_min;
            let seg_max = jfl3.global_max;
            let wire = jfl3.to_jfl3_bytes();
            let crc32 = jfl3_crc32(&wire);
            let file_name = format!("seg_{seg_idx:06}.jfl3");
            let fpath = dir.join(&file_name);
            std::fs::write(&fpath, &wire)
                .map_err(|e| format!("failed to write '{}': {e}", fpath.display()))?;
            total_disk_bytes += wire.len();
            segments.push(JcolV3SegHeader {
                seg_idx,
                file_name,
                row_count: chunk.len(),
                seg_min,
                seg_max,
                seg_sum,
                jfl3_bytes: wire.len(),
                crc32,
                mode_counts: counts,
            });
        }

        let raw_i64_bytes = values.len() * 8;
        let ratio = if total_disk_bytes > 0 && raw_i64_bytes > 0 {
            raw_i64_bytes as f64 / total_disk_bytes as f64
        } else {
            1.0
        };

        let store = Self {
            handle: handle.clone(),
            dir: dir.to_path_buf(),
            segment_rows_cap: seg_cap,
            total_rows: values.len(),
            total_disk_bytes,
            segments,
            cleanup_on_drop,
        };
        let rcpt = JcolV3EncodeReceipt {
            handle,
            segment_dir: dir.to_string_lossy().to_string(),
            total_rows: values.len(),
            segment_rows_cap: seg_cap,
            total_segments: store.segments.len(),
            constant_blocks: mode_totals[0],
            rle_blocks: mode_totals[1],
            dict_blocks: mode_totals[2],
            delta_blocks: mode_totals[3],
            for_blocks: mode_totals[4],
            raw_i64_bytes,
            total_disk_bytes,
            disk_compression_ratio: ratio,
        };
        Ok((store, rcpt))
    }

    /// Out-of-core `BETWEEN lo AND hi` scan: ZoneMap-skips disjoint segments (`0` disk I/O),
    /// short-circuits fully covered segments in $O(1)$ (`0` disk I/O), and `pread`s + CRC-verifies
    /// ONLY boundary `.jfl3` segment files!
    pub fn scan_between_out_of_core(&self, lo: i64, hi: i64) -> Result<JcolV3ScanReceipt, String> {
        let total_segments = self.segments.len();
        let raw_bytes = self.total_rows * 8;
        let ratio = if self.total_disk_bytes > 0 && raw_bytes > 0 {
            raw_bytes as f64 / self.total_disk_bytes as f64
        } else {
            1.0
        };
        if total_segments == 0 || lo > hi {
            return Ok(JcolV3ScanReceipt {
                handle: self.handle.clone(),
                query_lo: lo,
                query_hi: hi,
                total_rows: self.total_rows,
                total_segments,
                segments_zone_skipped: total_segments,
                segments_full_covered: 0,
                segments_pread: 0,
                bytes_pread: 0,
                blocks_skipped_disjoint: 0,
                blocks_full_cover_o1: 0,
                blocks_boundary_evaluated: 0,
                matched_rows: 0,
                matched_sum: 0,
                total_disk_bytes: self.total_disk_bytes,
                disk_compression_ratio: ratio,
            });
        }

        let mut seg_skip = 0usize;
        let mut seg_full = 0usize;
        let mut seg_pread = 0usize;
        let mut bytes_pread = 0usize;
        let mut blk_skip = 0usize;
        let mut blk_full = 0usize;
        let mut blk_bound = 0usize;
        let mut matched_rows = 0u64;
        let mut matched_sum = 0i128;

        for seg in &self.segments {
            if seg.row_count == 0 || hi < seg.seg_min || lo > seg.seg_max {
                seg_skip += 1;
                continue;
            }
            if lo <= seg.seg_min && seg.seg_max <= hi {
                seg_full += 1;
                matched_rows += seg.row_count as u64;
                matched_sum += seg.seg_sum;
                continue;
            }
            let fpath = self.dir.join(&seg.file_name);
            let wire = std::fs::read(&fpath)
                .map_err(|e| format!("failed to read '{}': {e}", fpath.display()))?;
            if jfl3_crc32(&wire) != seg.crc32 {
                return Err(format!(
                    "corrupt .jcol v3 segment '{}' (CRC-32 mismatch)",
                    fpath.display()
                ));
            }
            seg_pread += 1;
            bytes_pread += wire.len();
            let col = FastLanesCascadeColumn::from_jfl3_bytes(&wire)?;
            let sr = col.scan_between(lo, hi);
            blk_skip += sr.blocks_skipped_disjoint;
            blk_full += sr.blocks_full_cover_o1;
            blk_bound += sr.blocks_boundary_evaluated;
            matched_rows += sr.matched_rows;
            matched_sum += sr.matched_sum;
        }

        Ok(JcolV3ScanReceipt {
            handle: self.handle.clone(),
            query_lo: lo,
            query_hi: hi,
            total_rows: self.total_rows,
            total_segments,
            segments_zone_skipped: seg_skip,
            segments_full_covered: seg_full,
            segments_pread: seg_pread,
            bytes_pread,
            blocks_skipped_disjoint: blk_skip,
            blocks_full_cover_o1: blk_full,
            blocks_boundary_evaluated: blk_bound,
            matched_rows,
            matched_sum,
            total_disk_bytes: self.total_disk_bytes,
            disk_compression_ratio: ratio,
        })
    }
}
