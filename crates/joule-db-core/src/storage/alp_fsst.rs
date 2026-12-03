//! Vortex / DuckDB-Class Lossless Columnar Compression (`ALP` + `DeltaVarint` + `SymbolDict`)
//!
//! Eliminates legacy bloated JSON and uncompressed `f64`/string page waste for high-rate
//! sensor telemetry, robotics trajectories, financial ticks, and agent event logs in pure
//! safe Rust (zero C/C++ build dependencies):
//!
//! 1. **[`AlpCodec`] (Adaptive Lossless Floating-Point)**: Discovers the shared decimal scale
//!    factor $10^e$ across a vector of `f64` values, Frame-of-Reference (`FOR`) shifts to `min`,
//!    packs integer deltas in 1/2/4/8 bytes, and patches non-decimal outliers bit-exact!
//! 2. **[`MonotonicTimestampCodec`]**: Delta-of-delta + ZigZag LEB128 varint encoding for
//!    nanosecond `HLC` / sensor clocks (typically 1-2 bytes per 64-bit timestamp!).
//! 3. **[`SymbolDictCodec`] (`FSST`-lite)**: Compresses repetitive topic/URI/JSON-key strings
//!    via a learned 1-byte frequent-token dictionary while preserving $O(1)$ random element decode!

use crate::error::CodecError;

const ALP_POW10: [f64; 10] = [
    1.0,
    10.0,
    100.0,
    1_000.0,
    10_000.0,
    100_000.0,
    1_000_000.0,
    10_000_000.0,
    100_000_000.0,
    1_000_000_000.0,
];

/// Adaptive Lossless Floating-Point (`ALP`) encoder/decoder for `f64` columns.
pub struct AlpCodec;

impl AlpCodec {
    /// Compress a slice of `f64` values losslessly (bit-exact `f64::to_bits` reconstruction).
    pub fn encode(values: &[f64]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"ALP1");
        out.extend_from_slice(&(values.len() as u32).to_le_bytes());
        if values.is_empty() {
            return out;
        }

        // Sample up to 64 values to pick best decimal exponent `exp in 0..10`
        // (counting both exact IEEE-754 decimal matches and +/-1..2 ULP sensor gain/offset values)
        let step = (values.len() / 64).max(1);
        let mut best_exp = 0usize;
        let mut best_hits = 0usize;
        for (exp, &scale) in ALP_POW10.iter().enumerate() {
            let mut hits = 0usize;
            for i in (0..values.len()).step_by(step) {
                let v = values[i];
                if v.is_finite() && (v * scale).abs() < (i64::MAX as f64) * 0.25 {
                    let scaled = (v * scale).round() as i64;
                    let recon = (scaled as f64) / scale;
                    let ulp_diff = (v.to_bits() as i128) - (recon.to_bits() as i128);
                    if (-1..=2).contains(&ulp_diff) {
                        hits += 1;
                    }
                }
            }
            if hits > best_hits {
                best_hits = hits;
                best_exp = exp;
            }
        }

        let scale = ALP_POW10[best_exp];
        let mut encoded_ints = Vec::with_capacity(values.len());
        let mut ulp_crumbs = Vec::with_capacity(values.len());
        let mut any_nonzero_crumb = false;
        let mut patches: Vec<(u32, u64)> = Vec::new();
        let mut min_int = i64::MAX;
        let mut max_int = i64::MIN;

        for (idx, &v) in values.iter().enumerate() {
            if v.is_finite() && (v * scale).abs() < (i64::MAX as f64) * 0.25 {
                let s = (v * scale).round() as i64;
                let recon = (s as f64) / scale;
                let vb = v.to_bits();
                let rb = recon.to_bits();
                let crumb_opt = if vb == rb {
                    Some(0u8)
                } else {
                    match (vb as i128) - (rb as i128) {
                        1 => Some(1u8),
                        -1 => Some(2u8),
                        2 => Some(3u8),
                        _ => None,
                    }
                };
                if let Some(crumb) = crumb_opt {
                    if crumb != 0 {
                        any_nonzero_crumb = true;
                    }
                    min_int = min_int.min(s);
                    max_int = max_int.max(s);
                    encoded_ints.push(s);
                    ulp_crumbs.push(crumb);
                    continue;
                }
            }
            patches.push((idx as u32, v.to_bits()));
            encoded_ints.push(0);
            ulp_crumbs.push(0);
        }

        if min_int > max_int {
            min_int = 0;
            max_int = 0;
        }
        // Replace patched placeholder slots with `min_int` so `delta = 0`!
        for &(idx, _) in &patches {
            encoded_ints[idx as usize] = min_int;
        }

        let span = (max_int as i128 - min_int as i128).max(0) as u64;
        let width: u8 = if span <= u8::MAX as u64 {
            1
        } else if span <= u16::MAX as u64 {
            2
        } else if span <= u32::MAX as u64 {
            4
        } else {
            8
        };

        let crumb_len = if any_nonzero_crumb {
            values.len().div_ceil(4)
        } else {
            0
        };
        out.reserve(14 + values.len() * (width as usize) + crumb_len + patches.len() * 12);
        out.push(best_exp as u8);
        let flags_width = width | if any_nonzero_crumb { 0x80 } else { 0 };
        out.push(flags_width);
        out.extend_from_slice(&min_int.to_le_bytes());

        for &s in &encoded_ints {
            let delta = (s as i128 - min_int as i128) as u64;
            match width {
                1 => out.push(delta as u8),
                2 => out.extend_from_slice(&(delta as u16).to_le_bytes()),
                4 => out.extend_from_slice(&(delta as u32).to_le_bytes()),
                _ => out.extend_from_slice(&delta.to_le_bytes()),
            }
        }

        if any_nonzero_crumb {
            for chunk in ulp_crumbs.chunks(4) {
                let mut packed = 0u8;
                for (lane, &c) in chunk.iter().enumerate() {
                    packed |= (c & 0x03) << (lane * 2);
                }
                out.push(packed);
            }
        }

        out.extend_from_slice(&(patches.len() as u32).to_le_bytes());
        for (idx, raw_bits) in patches {
            out.extend_from_slice(&idx.to_le_bytes());
            out.extend_from_slice(&raw_bits.to_le_bytes());
        }
        out
    }

    /// Decode an [`AlpCodec::encode`] buffer back into bit-exact `f64` values.
    pub fn decode(bytes: &[u8]) -> Result<Vec<f64>, CodecError> {
        if bytes.len() < 8 || &bytes[0..4] != b"ALP1" {
            return Err(CodecError::InvalidFormat {
                reason: "invalid ALP1 header".into(),
            });
        }
        let mut len_b = [0u8; 4];
        len_b.copy_from_slice(&bytes[4..8]);
        let count = u32::from_le_bytes(len_b) as usize;
        if count == 0 {
            return Ok(Vec::new());
        }
        if bytes.len() < 18 {
            return Err(CodecError::UnexpectedEof {
                expected: 18,
                actual: bytes.len(),
            });
        }

        let exp = bytes[8] as usize;
        let has_crumbs = (bytes[9] & 0x80) != 0;
        let width = (bytes[9] & 0x7F) as usize;
        if exp >= ALP_POW10.len() || !matches!(width, 1 | 2 | 4 | 8) {
            return Err(CodecError::InvalidFormat {
                reason: "invalid ALP exponent or byte width".into(),
            });
        }
        let scale = ALP_POW10[exp];
        let mut min_b = [0u8; 8];
        min_b.copy_from_slice(&bytes[10..18]);
        let min_int = i64::from_le_bytes(min_b);

        let crumb_bytes = if has_crumbs { count.div_ceil(4) } else { 0 };
        let data_end = count
            .checked_mul(width)
            .and_then(|n| n.checked_add(18))
            .and_then(|n| n.checked_add(crumb_bytes))
            .ok_or_else(|| CodecError::InvalidFormat {
                reason: "ALP count/width overflow".into(),
            })?;
        let min_required = data_end
            .checked_add(4)
            .ok_or_else(|| CodecError::InvalidFormat {
                reason: "ALP header size overflow".into(),
            })?;
        if bytes.len() < min_required {
            return Err(CodecError::UnexpectedEof {
                expected: min_required,
                actual: bytes.len(),
            });
        }

        let mut out = vec![0.0f64; count];
        let mut pos = 18usize;
        let data_bytes = &bytes[pos..pos + count * width];
        let inv_check_base = min_int as i128;
        let fast_i64_safe = min_int >= -(i64::MAX / 2) && min_int <= (i64::MAX / 2);
        match width {
            1 => {
                // Exact 256-entry L1 lookup table: executes IEEE-754 `fdiv` at most 256 times
                // per segment instead of `65,536` times (`256x` fewer `fdiv`s on `l_quantity`, `l_discount`, `l_tax`)!
                let mut lut = [0.0f64; 256];
                if exp == 0 {
                    for (b, slot) in lut.iter_mut().enumerate() {
                        *slot = ((inv_check_base + (b as i128)) as i64) as f64;
                    }
                } else {
                    for (b, slot) in lut.iter_mut().enumerate() {
                        *slot = (((inv_check_base + (b as i128)) as i64) as f64) / scale;
                    }
                }
                let mut dst_chunks = out.chunks_exact_mut(8);
                let mut src_chunks = data_bytes.chunks_exact(8);
                for (dst, src) in (&mut dst_chunks).zip(&mut src_chunks) {
                    dst[0] = lut[src[0] as usize];
                    dst[1] = lut[src[1] as usize];
                    dst[2] = lut[src[2] as usize];
                    dst[3] = lut[src[3] as usize];
                    dst[4] = lut[src[4] as usize];
                    dst[5] = lut[src[5] as usize];
                    dst[6] = lut[src[6] as usize];
                    dst[7] = lut[src[7] as usize];
                }
                for (d_slot, &b) in dst_chunks
                    .into_remainder()
                    .iter_mut()
                    .zip(src_chunks.remainder().iter())
                {
                    *d_slot = lut[b as usize];
                }
            }
            2 => {
                if fast_i64_safe {
                    if exp == 0 {
                        for (d_slot, ch) in out.iter_mut().zip(data_bytes.chunks_exact(2)) {
                            let d = i64::from(u16::from_le_bytes([ch[0], ch[1]]));
                            *d_slot = (min_int + d) as f64;
                        }
                    } else {
                        let mut dst_chunks = out.chunks_exact_mut(8);
                        let mut src_chunks = data_bytes.chunks_exact(16);
                        for (dst, src) in (&mut dst_chunks).zip(&mut src_chunks) {
                            let v0 = (min_int + i64::from(u16::from_le_bytes([src[0], src[1]]))) as f64;
                            let v1 = (min_int + i64::from(u16::from_le_bytes([src[2], src[3]]))) as f64;
                            let v2 = (min_int + i64::from(u16::from_le_bytes([src[4], src[5]]))) as f64;
                            let v3 = (min_int + i64::from(u16::from_le_bytes([src[6], src[7]]))) as f64;
                            let v4 = (min_int + i64::from(u16::from_le_bytes([src[8], src[9]]))) as f64;
                            let v5 = (min_int + i64::from(u16::from_le_bytes([src[10], src[11]]))) as f64;
                            let v6 = (min_int + i64::from(u16::from_le_bytes([src[12], src[13]]))) as f64;
                            let v7 = (min_int + i64::from(u16::from_le_bytes([src[14], src[15]]))) as f64;
                            dst[0] = v0 / scale;
                            dst[1] = v1 / scale;
                            dst[2] = v2 / scale;
                            dst[3] = v3 / scale;
                            dst[4] = v4 / scale;
                            dst[5] = v5 / scale;
                            dst[6] = v6 / scale;
                            dst[7] = v7 / scale;
                        }
                        for (d_slot, ch) in dst_chunks
                            .into_remainder()
                            .iter_mut()
                            .zip(src_chunks.remainder().chunks_exact(2))
                        {
                            let d = i64::from(u16::from_le_bytes([ch[0], ch[1]]));
                            *d_slot = ((min_int + d) as f64) / scale;
                        }
                    }
                } else {
                    for (d_slot, ch) in out.iter_mut().zip(data_bytes.chunks_exact(2)) {
                        let d = u16::from_le_bytes([ch[0], ch[1]]) as i128;
                        let val_int = (inv_check_base + d) as i64;
                        *d_slot = (val_int as f64) / scale;
                    }
                }
            }
            4 => {
                if fast_i64_safe {
                    if exp == 0 {
                        for (d_slot, ch) in out.iter_mut().zip(data_bytes.chunks_exact(4)) {
                            let d = i64::from(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                            *d_slot = (min_int + d) as f64;
                        }
                    } else {
                        let mut dst_chunks = out.chunks_exact_mut(8);
                        let mut src_chunks = data_bytes.chunks_exact(32);
                        for (dst, src) in (&mut dst_chunks).zip(&mut src_chunks) {
                            let v0 = (min_int + i64::from(u32::from_le_bytes([src[0], src[1], src[2], src[3]]))) as f64;
                            let v1 = (min_int + i64::from(u32::from_le_bytes([src[4], src[5], src[6], src[7]]))) as f64;
                            let v2 = (min_int + i64::from(u32::from_le_bytes([src[8], src[9], src[10], src[11]]))) as f64;
                            let v3 = (min_int + i64::from(u32::from_le_bytes([src[12], src[13], src[14], src[15]]))) as f64;
                            let v4 = (min_int + i64::from(u32::from_le_bytes([src[16], src[17], src[18], src[19]]))) as f64;
                            let v5 = (min_int + i64::from(u32::from_le_bytes([src[20], src[21], src[22], src[23]]))) as f64;
                            let v6 = (min_int + i64::from(u32::from_le_bytes([src[24], src[25], src[26], src[27]]))) as f64;
                            let v7 = (min_int + i64::from(u32::from_le_bytes([src[28], src[29], src[30], src[31]]))) as f64;
                            dst[0] = v0 / scale;
                            dst[1] = v1 / scale;
                            dst[2] = v2 / scale;
                            dst[3] = v3 / scale;
                            dst[4] = v4 / scale;
                            dst[5] = v5 / scale;
                            dst[6] = v6 / scale;
                            dst[7] = v7 / scale;
                        }
                        for (d_slot, ch) in dst_chunks
                            .into_remainder()
                            .iter_mut()
                            .zip(src_chunks.remainder().chunks_exact(4))
                        {
                            let d = i64::from(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                            *d_slot = ((min_int + d) as f64) / scale;
                        }
                    }
                } else {
                    for (d_slot, ch) in out.iter_mut().zip(data_bytes.chunks_exact(4)) {
                        let d = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as i128;
                        let val_int = (inv_check_base + d) as i64;
                        *d_slot = (val_int as f64) / scale;
                    }
                }
            }
            _ => {
                for (d_slot, ch) in out.iter_mut().zip(data_bytes.chunks_exact(8)) {
                    let d = u64::from_le_bytes([
                        ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                    ]) as i128;
                    let val_int = (inv_check_base + d) as i64;
                    *d_slot = (val_int as f64) / scale;
                }
            }
        }
        pos += count * width;

        if has_crumbs {
            for (i, slot) in out.iter_mut().enumerate() {
                let packed = bytes[pos + (i / 4)];
                let crumb = (packed >> ((i % 4) * 2)) & 0x03;
                let ulp_delta: i64 = match crumb {
                    0 => 0,
                    1 => 1,
                    2 => -1,
                    _ => 2,
                };
                if ulp_delta != 0 {
                    *slot = f64::from_bits(slot.to_bits().wrapping_add_signed(ulp_delta));
                }
            }
            pos += crumb_bytes;
        }

        let mut pc_b = [0u8; 4];
        pc_b.copy_from_slice(&bytes[pos..pos + 4]);
        let patch_count = u32::from_le_bytes(pc_b) as usize;
        pos += 4;
        let patch_bytes = patch_count
            .checked_mul(12)
            .ok_or_else(|| CodecError::InvalidFormat {
                reason: "ALP patch count overflow".into(),
            })?;
        if bytes.len().saturating_sub(pos) < patch_bytes {
            return Err(CodecError::UnexpectedEof {
                expected: pos.saturating_add(patch_bytes),
                actual: bytes.len(),
            });
        }
        for _ in 0..patch_count {
            let mut idx_b = [0u8; 4];
            idx_b.copy_from_slice(&bytes[pos..pos + 4]);
            let idx = u32::from_le_bytes(idx_b) as usize;
            let mut raw_b = [0u8; 8];
            raw_b.copy_from_slice(&bytes[pos + 4..pos + 12]);
            pos += 12;
            if idx >= out.len() {
                return Err(CodecError::InvalidFormat {
                    reason: format!("ALP patch index {idx} out of bounds for len {}", out.len()),
                });
            }
            out[idx] = f64::from_bits(u64::from_le_bytes(raw_b));
        }
        Ok(out)
    }

    /// Sparsely decode an [`AlpCodec::encode`] buffer at ONLY the selected row indices `rows`,
    /// leaving non-selected positions initialized to `0.0` while guaranteeing 100% bit-exact
    /// IEEE-754 reconstruction (`to_bits()`) for every `ri` in `rows`.
    pub fn decode_selected(bytes: &[u8], rows: &[u32]) -> Result<Vec<f64>, CodecError> {
        if bytes.len() < 8 || &bytes[0..4] != b"ALP1" {
            return Err(CodecError::InvalidFormat {
                reason: "invalid ALP1 header".into(),
            });
        }
        let mut len_b = [0u8; 4];
        len_b.copy_from_slice(&bytes[4..8]);
        let count = u32::from_le_bytes(len_b) as usize;
        if count == 0 {
            return Ok(Vec::new());
        }
        if bytes.len() < 18 {
            return Err(CodecError::UnexpectedEof {
                expected: 18,
                actual: bytes.len(),
            });
        }

        let exp = bytes[8] as usize;
        let has_crumbs = (bytes[9] & 0x80) != 0;
        let width = (bytes[9] & 0x7F) as usize;
        if exp >= ALP_POW10.len() || !matches!(width, 1 | 2 | 4 | 8) {
            return Err(CodecError::InvalidFormat {
                reason: "invalid ALP exponent or byte width".into(),
            });
        }
        let scale = ALP_POW10[exp];
        let mut min_b = [0u8; 8];
        min_b.copy_from_slice(&bytes[10..18]);
        let min_int = i64::from_le_bytes(min_b);

        let crumb_bytes = if has_crumbs { count.div_ceil(4) } else { 0 };
        let data_bytes_len = count
            .checked_mul(width)
            .ok_or_else(|| CodecError::InvalidFormat {
                reason: "ALP count/width overflow".into(),
            })?;
        let crumb_pos =
            18usize
                .checked_add(data_bytes_len)
                .ok_or_else(|| CodecError::InvalidFormat {
                    reason: "ALP data offset overflow".into(),
                })?;
        let patch_hdr_pos =
            crumb_pos
                .checked_add(crumb_bytes)
                .ok_or_else(|| CodecError::InvalidFormat {
                    reason: "ALP crumb offset overflow".into(),
                })?;
        let min_required =
            patch_hdr_pos
                .checked_add(4)
                .ok_or_else(|| CodecError::InvalidFormat {
                    reason: "ALP header size overflow".into(),
                })?;
        if bytes.len() < min_required {
            return Err(CodecError::UnexpectedEof {
                expected: min_required,
                actual: bytes.len(),
            });
        }

        let mut out = vec![0.0f64; count];
        let data_bytes = &bytes[18..crumb_pos];
        let inv_check_base = min_int as i128;

        if width == 1 && !has_crumbs && rows.len() >= 64 {
            let mut lut = [0.0f64; 256];
            if exp == 0 {
                for (b, slot) in lut.iter_mut().enumerate() {
                    *slot = ((inv_check_base + (b as i128)) as i64) as f64;
                }
            } else {
                for (b, slot) in lut.iter_mut().enumerate() {
                    *slot = (((inv_check_base + (b as i128)) as i64) as f64) / scale;
                }
            }
            for &ri_u32 in rows {
                let ri = ri_u32 as usize;
                if ri < count {
                    out[ri] = lut[data_bytes[ri] as usize];
                }
            }
        } else {
            for &ri_u32 in rows {
                let ri = ri_u32 as usize;
                if ri >= count {
                    continue;
                }
                let d: i128 = match width {
                    1 => data_bytes[ri] as i128,
                    2 => {
                        let o = ri * 2;
                        u16::from_le_bytes([data_bytes[o], data_bytes[o + 1]]) as i128
                    }
                    4 => {
                        let o = ri * 4;
                        u32::from_le_bytes([
                            data_bytes[o],
                            data_bytes[o + 1],
                            data_bytes[o + 2],
                            data_bytes[o + 3],
                        ]) as i128
                    }
                    _ => {
                        let o = ri * 8;
                        u64::from_le_bytes([
                            data_bytes[o],
                            data_bytes[o + 1],
                            data_bytes[o + 2],
                            data_bytes[o + 3],
                            data_bytes[o + 4],
                            data_bytes[o + 5],
                            data_bytes[o + 6],
                            data_bytes[o + 7],
                        ]) as i128
                    }
                };
                let val_int = (inv_check_base + d) as i64;
                let mut val = if exp == 0 {
                    val_int as f64
                } else {
                    (val_int as f64) / scale
                };
                if has_crumbs {
                    let packed = bytes[crumb_pos + (ri >> 2)];
                    let crumb = (packed >> ((ri & 3) * 2)) & 0x03;
                    let ulp_delta: i64 = match crumb {
                        0 => 0,
                        1 => 1,
                        2 => -1,
                        _ => 2,
                    };
                    if ulp_delta != 0 {
                        val = f64::from_bits(val.to_bits().wrapping_add_signed(ulp_delta));
                    }
                }
                out[ri] = val;
            }
        }

        let mut pc_b = [0u8; 4];
        pc_b.copy_from_slice(&bytes[patch_hdr_pos..patch_hdr_pos + 4]);
        let patch_count = u32::from_le_bytes(pc_b) as usize;
        let pos_patches = patch_hdr_pos + 4;
        let patch_bytes = patch_count
            .checked_mul(12)
            .ok_or_else(|| CodecError::InvalidFormat {
                reason: "ALP patch count overflow".into(),
            })?;
        if bytes.len().saturating_sub(pos_patches) < patch_bytes {
            return Err(CodecError::UnexpectedEof {
                expected: pos_patches.saturating_add(patch_bytes),
                actual: bytes.len(),
            });
        }
        let mut pcur = pos_patches;
        for _ in 0..patch_count {
            let mut idx_b = [0u8; 4];
            idx_b.copy_from_slice(&bytes[pcur..pcur + 4]);
            let idx = u32::from_le_bytes(idx_b) as usize;
            let mut raw_b = [0u8; 8];
            raw_b.copy_from_slice(&bytes[pcur + 4..pcur + 12]);
            pcur += 12;
            if idx >= out.len() {
                return Err(CodecError::InvalidFormat {
                    reason: format!("ALP patch index {idx} out of bounds for len {}", out.len()),
                });
            }
            out[idx] = f64::from_bits(u64::from_le_bytes(raw_b));
        }
        Ok(out)
    }

    /// Compactly decode **only** `rows.len()` values from an [`AlpCodec::encode`] buffer into
    /// `out_compact` (`rows` must be sorted ascending `u32` indices), eliminating `512 KB`/segment
    /// `vec![0.0f64; 65536]` zero-fill page faults on selective scans (`TPC-H Q06`, `Q14`)!
    pub fn gather_selected(
        bytes: &[u8],
        rows: &[u32],
        out_compact: &mut Vec<f64>,
    ) -> Result<(), CodecError> {
        out_compact.clear();
        if rows.is_empty() {
            return Ok(());
        }
        if bytes.len() < 8 || &bytes[0..4] != b"ALP1" {
            return Err(CodecError::InvalidFormat {
                reason: "invalid ALP1 header".into(),
            });
        }
        let count = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        if count == 0 {
            return Ok(());
        }
        if bytes.len() < 18 {
            return Err(CodecError::UnexpectedEof {
                expected: 18,
                actual: bytes.len(),
            });
        }
        let exp = bytes[8] as usize;
        let has_crumbs = (bytes[9] & 0x80) != 0;
        let width = (bytes[9] & 0x7F) as usize;
        if exp >= ALP_POW10.len() || !matches!(width, 1 | 2 | 4 | 8) {
            return Err(CodecError::InvalidFormat {
                reason: "invalid ALP exponent or byte width".into(),
            });
        }
        let scale = ALP_POW10[exp];
        let min_int = i64::from_le_bytes([
            bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15], bytes[16], bytes[17],
        ]);
        let crumb_bytes = if has_crumbs { count.div_ceil(4) } else { 0 };
        let data_bytes_len = count
            .checked_mul(width)
            .ok_or_else(|| CodecError::InvalidFormat {
                reason: "ALP count/width overflow".into(),
            })?;
        let crumb_pos =
            18usize
                .checked_add(data_bytes_len)
                .ok_or_else(|| CodecError::InvalidFormat {
                    reason: "ALP data offset overflow".into(),
                })?;
        let patch_hdr_pos =
            crumb_pos
                .checked_add(crumb_bytes)
                .ok_or_else(|| CodecError::InvalidFormat {
                    reason: "ALP crumb offset overflow".into(),
                })?;
        let min_required =
            patch_hdr_pos
                .checked_add(4)
                .ok_or_else(|| CodecError::InvalidFormat {
                    reason: "ALP header size overflow".into(),
                })?;
        if bytes.len() < min_required {
            return Err(CodecError::UnexpectedEof {
                expected: min_required,
                actual: bytes.len(),
            });
        }

        let data_bytes = &bytes[18..crumb_pos];
        let inv_check_base = min_int as i128;
        out_compact.reserve(rows.len());

        if width == 1 && !has_crumbs {
            let mut lut = [0.0f64; 256];
            if exp == 0 {
                for (b, slot) in lut.iter_mut().enumerate() {
                    *slot = ((inv_check_base + (b as i128)) as i64) as f64;
                }
            } else {
                for (b, slot) in lut.iter_mut().enumerate() {
                    *slot = (((inv_check_base + (b as i128)) as i64) as f64) / scale;
                }
            }
            for &ri_u32 in rows {
                let ri = ri_u32 as usize;
                if ri >= count {
                    return Err(CodecError::InvalidFormat {
                        reason: "gather_selected row index out of bounds".into(),
                    });
                }
                out_compact.push(lut[data_bytes[ri] as usize]);
            }
        } else {
            for &ri_u32 in rows {
                let ri = ri_u32 as usize;
                if ri >= count {
                    return Err(CodecError::InvalidFormat {
                        reason: "gather_selected row index out of bounds".into(),
                    });
                }
                let d: i128 = match width {
                    1 => data_bytes[ri] as i128,
                    2 => {
                        let o = ri * 2;
                        u16::from_le_bytes([data_bytes[o], data_bytes[o + 1]]) as i128
                    }
                    4 => {
                        let o = ri * 4;
                        u32::from_le_bytes([
                            data_bytes[o],
                            data_bytes[o + 1],
                            data_bytes[o + 2],
                            data_bytes[o + 3],
                        ]) as i128
                    }
                    _ => {
                        let o = ri * 8;
                        u64::from_le_bytes([
                            data_bytes[o],
                            data_bytes[o + 1],
                            data_bytes[o + 2],
                            data_bytes[o + 3],
                            data_bytes[o + 4],
                            data_bytes[o + 5],
                            data_bytes[o + 6],
                            data_bytes[o + 7],
                        ]) as i128
                    }
                };
                let val_int = (inv_check_base + d) as i64;
                let mut val = if exp == 0 {
                    val_int as f64
                } else {
                    (val_int as f64) / scale
                };
                if has_crumbs {
                    let packed = bytes[crumb_pos + (ri >> 2)];
                    let crumb = (packed >> ((ri & 3) * 2)) & 0x03;
                    let ulp_delta: i64 = match crumb {
                        0 => 0,
                        1 => 1,
                        2 => -1,
                        _ => 2,
                    };
                    if ulp_delta != 0 {
                        val = f64::from_bits(val.to_bits().wrapping_add_signed(ulp_delta));
                    }
                }
                out_compact.push(val);
            }
        }

        let patch_count = u32::from_le_bytes([
            bytes[patch_hdr_pos],
            bytes[patch_hdr_pos + 1],
            bytes[patch_hdr_pos + 2],
            bytes[patch_hdr_pos + 3],
        ]) as usize;
        if patch_count > 0 {
            let pos_patches = patch_hdr_pos + 4;
            let patch_bytes = patch_count
                .checked_mul(12)
                .ok_or_else(|| CodecError::InvalidFormat {
                    reason: "ALP patch count overflow".into(),
                })?;
            if bytes.len().saturating_sub(pos_patches) < patch_bytes {
                return Err(CodecError::UnexpectedEof {
                    expected: pos_patches.saturating_add(patch_bytes),
                    actual: bytes.len(),
                });
            }
            let mut pcur = pos_patches;
            for _ in 0..patch_count {
                let idx = u32::from_le_bytes([
                    bytes[pcur],
                    bytes[pcur + 1],
                    bytes[pcur + 2],
                    bytes[pcur + 3],
                ]);
                let raw_bits = u64::from_le_bytes([
                    bytes[pcur + 4],
                    bytes[pcur + 5],
                    bytes[pcur + 6],
                    bytes[pcur + 7],
                    bytes[pcur + 8],
                    bytes[pcur + 9],
                    bytes[pcur + 10],
                    bytes[pcur + 11],
                ]);
                pcur += 12;
                if (idx as usize) >= count {
                    return Err(CodecError::InvalidFormat {
                        reason: format!("ALP patch index {idx} out of bounds for len {count}"),
                    });
                }
                if let Ok(sel_pos) = rows.binary_search(&idx) {
                    out_compact[sel_pos] = f64::from_bits(raw_bits);
                }
            }
        }
        Ok(())
    }
}

/// Delta-of-delta + ZigZag LEB128 varint codec for nanosecond timestamps.
pub struct MonotonicTimestampCodec;

impl MonotonicTimestampCodec {
    fn push_varint_zigzag(out: &mut Vec<u8>, v: i128) {
        let mut zz = ((v << 1) ^ (v >> 127)) as u128;
        loop {
            let mut byte = (zz & 0x7F) as u8;
            zz >>= 7;
            if zz != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if zz == 0 {
                break;
            }
        }
    }

    fn read_varint_zigzag(bytes: &[u8], pos: &mut usize) -> Result<i128, CodecError> {
        let mut zz = 0u128;
        let mut shift = 0u32;
        loop {
            if *pos >= bytes.len() {
                return Err(CodecError::UnexpectedEof {
                    expected: *pos + 1,
                    actual: bytes.len(),
                });
            }
            let b = bytes[*pos];
            *pos += 1;
            zz |= ((b & 0x7F) as u128) << shift;
            if (b & 0x80) == 0 {
                break;
            }
            shift += 7;
            if shift >= 128 {
                return Err(CodecError::InvalidFormat {
                    reason: "varint overflow".into(),
                });
            }
        }
        Ok(((zz >> 1) as i128) ^ (-((zz & 1) as i128)))
    }

    /// Compress `timestamps` via delta-of-delta ZigZag varints (~1 byte/sample on periodic clocks!).
    pub fn encode(timestamps: &[u64]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(timestamps.len() as u32).to_le_bytes());
        if timestamps.is_empty() {
            return out;
        }
        out.extend_from_slice(&timestamps[0].to_le_bytes());
        let mut prev_ts = timestamps[0] as i128;
        let mut prev_delta = 0i128;
        for &ts in &timestamps[1..] {
            let delta = (ts as i128) - prev_ts;
            let dod = delta - prev_delta;
            Self::push_varint_zigzag(&mut out, dod);
            prev_ts = ts as i128;
            prev_delta = delta;
        }
        out
    }

    /// Reconstruct exact `u64` timestamps from [`MonotonicTimestampCodec::encode`].
    pub fn decode(bytes: &[u8]) -> Result<Vec<u64>, CodecError> {
        if bytes.len() < 4 {
            return Err(CodecError::UnexpectedEof {
                expected: 4,
                actual: bytes.len(),
            });
        }
        let mut len_b = [0u8; 4];
        len_b.copy_from_slice(&bytes[0..4]);
        let count = u32::from_le_bytes(len_b) as usize;
        if count == 0 {
            return Ok(Vec::new());
        }
        if bytes.len() < 12 {
            return Err(CodecError::UnexpectedEof {
                expected: 12,
                actual: bytes.len(),
            });
        }
        let mut first_b = [0u8; 8];
        first_b.copy_from_slice(&bytes[4..12]);
        let first = u64::from_le_bytes(first_b);
        // Each remaining timestamp consumes at least 1 varint byte; reject OOM bombs upfront!
        let remaining_varint_bytes = bytes.len() - 12;
        if count - 1 > remaining_varint_bytes {
            return Err(CodecError::UnexpectedEof {
                expected: 12usize.saturating_add(count - 1),
                actual: bytes.len(),
            });
        }
        let mut out = Vec::with_capacity(count);
        out.push(first);

        let mut pos = 12usize;
        let mut prev_ts = first as i128;
        let mut prev_delta = 0i128;
        for _ in 1..count {
            let dod = Self::read_varint_zigzag(bytes, &mut pos)?;
            let delta = prev_delta.wrapping_add(dod);
            let ts = prev_ts.wrapping_add(delta);
            out.push(ts as u64);
            prev_ts = ts;
            prev_delta = delta;
        }
        Ok(out)
    }
}

/// `FSST`-inspired 1-byte symbol table compressor for string columns with $O(1)$ random access.
pub struct SymbolDictCodec {
    symbols: Vec<Vec<u8>>,
    offsets: Vec<u32>,
    data: Vec<u8>,
}

impl SymbolDictCodec {
    /// Train up to 254 frequent 4-8 byte substring symbols and compress `strings` with random-access offsets.
    pub fn compress(strings: &[&str]) -> Self {
        use std::collections::HashMap;
        let mut freq: HashMap<&[u8], usize> = HashMap::new();
        for s in strings.iter().take(512) {
            let b = s.as_bytes();
            let mut i = 0usize;
            while i + 8 <= b.len() {
                *freq.entry(&b[i..i + 8]).or_insert(0) += 1;
                i += 4;
            }
        }
        let mut ranked: Vec<(&[u8], usize)> = freq.into_iter().filter(|&(_, c)| c >= 2).collect();
        ranked.sort_by_key(|b| std::cmp::Reverse(b.1));
        let symbols: Vec<Vec<u8>> = ranked
            .into_iter()
            .take(254)
            .map(|(s, _)| s.to_vec())
            .collect();

        let mut offsets = Vec::with_capacity(strings.len() + 1);
        let mut data = Vec::new();
        for s in strings {
            offsets.push(data.len() as u32);
            let b = s.as_bytes();
            let mut pos = 0usize;
            while pos < b.len() {
                if pos + 8 <= b.len()
                    && let Some(code) = symbols
                        .iter()
                        .position(|sym| sym.as_slice() == &b[pos..pos + 8])
                {
                    data.push(code as u8);
                    pos += 8;
                    continue;
                }
                // Escape literal byte via 0xFF
                data.push(0xFF);
                data.push(b[pos]);
                pos += 1;
            }
        }
        offsets.push(data.len() as u32);
        Self {
            symbols,
            offsets,
            data,
        }
    }

    /// Random-access decode of string `index` in $O(|s|)$ without decompressing surrounding rows!
    pub fn get(&self, index: usize) -> Option<String> {
        if index.saturating_add(1) >= self.offsets.len() {
            return None;
        }
        let start = self.offsets[index] as usize;
        let end = self.offsets[index + 1] as usize;
        if start > end || end > self.data.len() {
            return None;
        }
        let mut out = Vec::with_capacity(end - start);
        let mut pos = start;
        while pos < end {
            let code = self.data[pos];
            pos += 1;
            if code == 0xFF {
                if pos < end {
                    out.push(self.data[pos]);
                    pos += 1;
                }
            } else if let Some(sym) = self.symbols.get(code as usize) {
                out.extend_from_slice(sym);
            }
        }
        String::from_utf8(out).ok()
    }

    /// Total compressed footprint in bytes (dictionary + offset array + symbol stream).
    pub fn compressed_byte_size(&self) -> usize {
        let dict_bytes: usize = self.symbols.iter().map(|s| s.len() + 1).sum();
        dict_bytes + self.offsets.len() * 4 + self.data.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_alp_lossless_sensor_compression_and_nan_outlier_patching() {
        let mut readings: Vec<f64> = (0..1_000)
            .map(|i| 9.80 + ((i % 25) as f64) * 0.01)
            .collect();
        readings[42] = std::f64::consts::PI; // Irrational non-decimal outlier!
        readings[777] = f64::NAN; // NaN outlier!

        let raw_bytes = readings.len() * 8;
        let compressed = AlpCodec::encode(&readings);
        assert!(
            compressed.len() * 4 < raw_bytes,
            "ALP should achieve >4x compression on sensor decimals: {} vs {}",
            compressed.len(),
            raw_bytes
        );

        let decoded = AlpCodec::decode(&compressed).unwrap();
        assert_eq!(decoded.len(), readings.len());
        for (i, (&orig, &dec)) in readings.iter().zip(decoded.iter()).enumerate() {
            if orig.is_nan() {
                assert!(dec.is_nan(), "NaN preserved at {i}");
            } else {
                assert_eq!(orig.to_bits(), dec.to_bits(), "bit-exact mismatch at {i}");
            }
        }
    }

    #[test]
    fn test_monotonic_1khz_timestamp_delta_of_delta_compression() {
        // 1,000 samples at ~1 kHz (1_000_000 ns period +/- 20 ns jitter)
        let ts: Vec<u64> = (0..1_000)
            .map(|i| 1_700_000_000_000_000_000 + i * 1_000_000 + (i % 5) * 7)
            .collect();
        let compressed = MonotonicTimestampCodec::encode(&ts);
        assert!(
            compressed.len() * 6 < ts.len() * 8,
            "Delta-of-delta should achieve >6x compression: {} vs {}",
            compressed.len(),
            ts.len() * 8
        );
        assert_eq!(MonotonicTimestampCodec::decode(&compressed).unwrap(), ts);
    }

    #[test]
    fn test_fsst_symbol_dict_random_access_topic_compression() {
        let topics: Vec<String> = (0..500)
            .map(|i| {
                format!(
                    "jouledb://robot/humanoid_01/arm_left/joint_{:02}/torque",
                    i % 7
                )
            })
            .collect();
        let refs: Vec<&str> = topics.iter().map(String::as_str).collect();
        let raw_len: usize = refs.iter().map(|s| s.len()).sum();

        let dict = SymbolDictCodec::compress(&refs);
        assert!(
            dict.compressed_byte_size() * 2 < raw_len,
            "SymbolDict should achieve >2x compression on repetitive URIs: {} vs {}",
            dict.compressed_byte_size(),
            raw_len
        );
        assert_eq!(dict.get(0).unwrap(), topics[0]);
        assert_eq!(dict.get(253).unwrap(), topics[253]);
        assert_eq!(dict.get(499).unwrap(), topics[499]);
    }

    #[test]
    fn test_alp_decode_selected_bit_exact() {
        let mut vals: Vec<f64> = (0..1024)
            .map(|i| {
                let base = (i as f64) * 0.01 + 19.95;
                if i % 11 == 0 {
                    f64::from_bits(base.to_bits() + 1) // exercise ULP crumbs
                } else {
                    base
                }
            })
            .collect();
        vals[17] = std::f64::consts::PI; // exercise raw patch table
        vals[511] = f64::NAN;
        let encoded = AlpCodec::encode(&vals);
        let sel = vec![0u32, 11, 17, 42, 255, 511, 1023];
        let sparse = AlpCodec::decode_selected(&encoded, &sel).unwrap();
        assert_eq!(sparse.len(), vals.len());
        for &ri in &sel {
            let i = ri as usize;
            if vals[i].is_nan() {
                assert!(sparse[i].is_nan());
            } else {
                assert_eq!(vals[i].to_bits(), sparse[i].to_bits(), "mismatch at {i}");
            }
        }
    }
}
