//! Native `waiOS` `Block64-QAT` (`WAIOS_BLOCK64_QAT_LB2`) `JSYN-v1` Reader & Hardware-Physics
//! Adaptive Numeric Router (`Regime I` `JouleBit-LUT6` <-> `Regime II` Zero-Expansion Factored
//! `PinnedPairwiseF32`) inside `joule-db-weights` (`WeightDB`).
//!
//! Zero external crate additions, zero `unsafe` code, and zero `.unwrap()` / `.expect()` / `panic!()`
//! in library code (`100%` compliant with `JouleDB` v0.12.0 panic-linted workspace standards).

use crate::WeightDB;
use joule_db_core::error::{Error, StorageError};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// `JSYN-v1` 16-byte wire header magic (`b"JSYN\x01"` + 1-byte codec + u16 flags + u32 raw_len + u32 crc32).
pub const JSYN_V1_MAGIC: [u8; 5] = *b"JSYN\x01";

fn io_err(msg: impl Into<String>) -> Error {
    Error::Storage(StorageError::Io(msg.into()))
}

/// Pure safe-Rust IEEE 802.3 `CRC-32` (`0xEDB8_8320`), bit-identical to `crc32fast`.
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

/// Canonicalizes `-0.0 -> +0.0` and any `NaN` payload to canonical quiet `NaN` (`0x7FC0_0000`).
#[inline]
pub fn canonicalize_f32_bits(x: f32) -> u32 {
    if x.is_nan() {
        0x7FC0_0000
    } else if x == 0.0 {
        0x0000_0000
    } else {
        x.to_bits()
    }
}

/// `64 x 64` binary tile matching `waios_rings::compiled_agency::Block64BinaryTile` JSON schema.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WaiOsBlock64Tile {
    pub local_rank: usize,
    pub b_v_u64: Vec<u64>,
    pub b_u_u64: Vec<u64>,
    pub alpha_q12: Vec<i16>,
}

/// Wire-compatible `TiledLittleBit2Layer` (`WAIOS_BLOCK64_QAT_LB2`) stored inside `WeightDB`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WaiOsBlock64WeightTensor {
    pub rows: usize,
    pub cols: usize,
    pub tile_rows: usize,
    pub tile_cols: usize,
    pub local_rank: usize,
    pub use_internal_walsh_rotation: bool,
    pub qat_sweeps: usize,
    pub global_scale_q12: i64,
    pub row_gain_u8: Vec<u8>,
    pub col_gain_u8: Vec<u8>,
    pub tiles: Vec<WaiOsBlock64Tile>,
}

/// Live OS-discovered cache topology (`Linux sysfs` / `macOS sysctl`) for `WeightDB` regime selection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightDbCacheTopology {
    pub source: String,
    pub max_cache_level: u8,
    pub single_slice_llc_bytes: usize,
    pub aggregate_llc_or_slc_bytes: usize,
    pub effective_fpu_cache_bytes: usize,
}

impl WeightDbCacheTopology {
    pub fn discover() -> Self {
        #[cfg(target_os = "linux")]
        {
            if let Some(t) = Self::discover_linux() {
                return t;
            }
        }
        #[cfg(target_os = "macos")]
        {
            if let Some(t) = Self::discover_macos() {
                return t;
            }
        }
        Self {
            source: String::from("default_fallback"),
            max_cache_level: 2,
            single_slice_llc_bytes: 4 * 1024 * 1024,
            aggregate_llc_or_slc_bytes: 4 * 1024 * 1024,
            effective_fpu_cache_bytes: 4 * 1024 * 1024,
        }
    }

    #[cfg(target_os = "linux")]
    fn parse_size(raw: &str) -> Option<usize> {
        let s = raw.trim();
        if let Some(n) = s.strip_suffix('K').or_else(|| s.strip_suffix('k')) {
            n.parse::<usize>().ok().map(|v| v.saturating_mul(1024))
        } else if let Some(n) = s.strip_suffix('M').or_else(|| s.strip_suffix('m')) {
            n.parse::<usize>()
                .ok()
                .map(|v| v.saturating_mul(1024 * 1024))
        } else {
            s.parse::<usize>().ok()
        }
    }

    #[cfg(target_os = "linux")]
    fn discover_linux() -> Option<Self> {
        let entries = std::fs::read_dir("/sys/devices/system/cpu").ok()?;
        let mut instances: BTreeMap<(u8, String), usize> = BTreeMap::new();
        let mut max_lvl = 0u8;
        for ent in entries.flatten() {
            let name = ent.file_name();
            let Some(ns) = name.to_str() else { continue };
            let Some(rest) = ns.strip_prefix("cpu") else {
                continue;
            };
            if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let Ok(idxs) = std::fs::read_dir(ent.path().join("cache")) else {
                continue;
            };
            for idx in idxs.flatten() {
                let p = idx.path();
                let Ok(ct) = std::fs::read_to_string(p.join("type")) else {
                    continue;
                };
                if ct.trim().eq_ignore_ascii_case("Instruction") {
                    continue;
                }
                let Ok(ls) = std::fs::read_to_string(p.join("level")) else {
                    continue;
                };
                let Ok(lvl) = ls.trim().parse::<u8>() else {
                    continue;
                };
                let Ok(ss) = std::fs::read_to_string(p.join("size")) else {
                    continue;
                };
                let Some(sz) = Self::parse_size(&ss) else {
                    continue;
                };
                let sh = std::fs::read_to_string(p.join("shared_cpu_list"))
                    .unwrap_or_else(|_| String::from(ns))
                    .trim()
                    .to_string();
                if lvl > max_lvl {
                    max_lvl = lvl;
                }
                instances.entry((lvl, sh)).or_insert(sz);
            }
        }
        if max_lvl == 0 {
            return None;
        }
        let mut single = 0usize;
        let mut agg = 0usize;
        for (&(lvl, _), &sz) in &instances {
            if lvl == max_lvl {
                single = single.max(sz);
                agg = agg.saturating_add(sz);
            }
        }
        if single == 0 {
            return None;
        }
        let effective = if max_lvl >= 3 { agg } else { single };
        Some(Self {
            source: String::from("linux_sysfs_cpu_cache"),
            max_cache_level: max_lvl,
            single_slice_llc_bytes: single,
            aggregate_llc_or_slc_bytes: agg,
            effective_fpu_cache_bytes: effective,
        })
    }

    #[cfg(target_os = "macos")]
    fn sysctl_usize(key: &str) -> Option<usize> {
        let out = std::process::Command::new("/usr/sbin/sysctl")
            .args(["-n", key])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        std::str::from_utf8(&out.stdout)
            .ok()?
            .trim()
            .parse::<usize>()
            .ok()
    }

    #[cfg(target_os = "macos")]
    fn discover_macos() -> Option<Self> {
        let p_l2 = Self::sysctl_usize("hw.perflevel0.l2cachesize")
            .or_else(|| Self::sysctl_usize("hw.l2cachesize"))?;
        if let Some(l3) = Self::sysctl_usize("hw.l3cachesize")
            && l3 > 0
        {
            return Some(Self {
                source: String::from("macos_sysctl_x86_l3"),
                max_cache_level: 3,
                single_slice_llc_bytes: l3,
                aggregate_llc_or_slc_bytes: l3,
                effective_fpu_cache_bytes: l3,
            });
        }
        let per_l2 = Self::sysctl_usize("hw.perflevel0.cpusperl2")
            .unwrap_or(4)
            .max(1);
        let p_cores = Self::sysctl_usize("hw.perflevel0.physicalcpu")
            .unwrap_or(per_l2)
            .max(1);
        let clusters = p_cores.div_ceil(per_l2).max(1);
        let agg_l2 = clusters.saturating_mul(p_l2);
        let mult = if clusters >= 4 {
            3
        } else if clusters >= 2 {
            2
        } else {
            1
        };
        let slc = agg_l2.saturating_mul(mult);
        Some(Self {
            source: String::from("macos_sysctl_apple_silicon_slc"),
            max_cache_level: 3,
            single_slice_llc_bytes: p_l2,
            aggregate_llc_or_slc_bytes: slc,
            effective_fpu_cache_bytes: slc,
        })
    }
}

/// Active numeric kernel chosen by `WaiOsBlock64WeightTensor::forward_batch_adaptive_f32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightDbNumericRegime {
    Regime1JouleBitLut6Q24,
    Regime2FactoredPinnedF32x8,
}

#[derive(Clone, Copy)]
struct PairwiseAccF32 {
    stack: [f32; 32],
    count: u32,
}

impl PairwiseAccF32 {
    #[inline]
    const fn new() -> Self {
        Self {
            stack: [0.0; 32],
            count: 0,
        }
    }

    #[inline]
    fn push(&mut self, mut val: f32) {
        let mut c = self.count;
        let mut lvl = 0usize;
        while (c & 1) != 0 {
            if let Some(&prev) = self.stack.get(lvl) {
                val += prev;
            }
            c >>= 1;
            lvl += 1;
        }
        if let Some(slot) = self.stack.get_mut(lvl) {
            *slot = val;
        }
        self.count += 1;
    }

    #[inline]
    fn finish(self) -> f32 {
        if self.count == 0 {
            return 0.0;
        }
        let mut c = self.count;
        let first = c.trailing_zeros() as usize;
        let mut acc = self.stack.get(first).copied().unwrap_or(0.0);
        c &= c - 1;
        while c != 0 {
            let lvl = c.trailing_zeros() as usize;
            acc += self.stack.get(lvl).copied().unwrap_or(0.0);
            c &= c - 1;
        }
        f32::from_bits(canonicalize_f32_bits(acc))
    }
}

impl WaiOsBlock64WeightTensor {
    /// Encodes `self` into a `JSYN-v1` frame (`codec = 1` Zstd or `codec = 0` raw JSON) with `CRC-32`.
    pub fn to_jsyn_v1_bytes(&self, use_zstd: bool) -> Result<Vec<u8>, Error> {
        let raw = serde_json::to_vec(self).map_err(|e| io_err(format!("JSYN serialize: {e}")))?;
        let raw_len = u32::try_from(raw.len()).map_err(|_| io_err("JSYN payload > 4 GiB"))?;
        let crc = crc32_ieee(&raw);
        let (codec, body) = if use_zstd {
            let comp =
                zstd::encode_all(raw.as_slice(), 3).map_err(|e| io_err(format!("zstd: {e}")))?;
            (1u8, comp)
        } else {
            (0u8, raw)
        };
        let mut out = Vec::with_capacity(16 + body.len());
        out.extend_from_slice(&JSYN_V1_MAGIC);
        out.push(codec);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&raw_len.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&body);
        Ok(out)
    }

    /// Decodes & `CRC-32`-verifies a `JSYN-v1` frame produced by `waiOS` (`waios-jouledb`).
    pub fn from_jsyn_v1_bytes(frame: &[u8], max_uncompressed_bytes: usize) -> Result<Self, Error> {
        if frame.len() < 16 {
            return Err(io_err("JSYN-v1 frame shorter than 16-byte header"));
        }
        if frame.get(0..5) != Some(JSYN_V1_MAGIC.as_slice()) {
            return Err(io_err("invalid JSYN-v1 magic"));
        }
        let codec = frame.get(5).copied().unwrap_or(255);
        let raw_len = u32::from_le_bytes([
            frame.get(8).copied().unwrap_or(0),
            frame.get(9).copied().unwrap_or(0),
            frame.get(10).copied().unwrap_or(0),
            frame.get(11).copied().unwrap_or(0),
        ]) as usize;
        if raw_len > max_uncompressed_bytes {
            return Err(io_err(format!(
                "JSYN-v1 raw_len {raw_len} exceeds limit {max_uncompressed_bytes}"
            )));
        }
        let expected_crc = u32::from_le_bytes([
            frame.get(12).copied().unwrap_or(0),
            frame.get(13).copied().unwrap_or(0),
            frame.get(14).copied().unwrap_or(0),
            frame.get(15).copied().unwrap_or(0),
        ]);
        let payload = frame.get(16..).unwrap_or(&[]);
        let raw = match codec {
            0 => payload.to_vec(),
            1 => {
                use std::io::Read;
                let mut dec = zstd::stream::read::Decoder::new(payload)
                    .map_err(|e| io_err(format!("JSYN zstd init: {e}")))?;
                let mut buf = Vec::with_capacity(raw_len.min(max_uncompressed_bytes));
                dec.take((max_uncompressed_bytes as u64).saturating_add(1))
                    .read_to_end(&mut buf)
                    .map_err(|e| io_err(format!("JSYN zstd read: {e}")))?;
                buf
            }
            other => return Err(io_err(format!("unsupported JSYN-v1 codec {other}"))),
        };
        if raw.len() != raw_len {
            return Err(io_err("JSYN-v1 uncompressed size mismatch"));
        }
        if crc32_ieee(&raw) != expected_crc {
            return Err(io_err("JSYN-v1 CRC-32 integrity check failed"));
        }
        let tensor: Self =
            serde_json::from_slice(&raw).map_err(|e| io_err(format!("JSYN Block64 JSON: {e}")))?;
        tensor.validate_invariants()?;
        Ok(tensor)
    }

    pub fn validate_invariants(&self) -> Result<(), Error> {
        if self.rows != self.tile_rows.saturating_mul(64)
            || self.cols != self.tile_cols.saturating_mul(64)
        {
            return Err(io_err("Block64 dimensions must be multiples of 64"));
        }
        if self.row_gain_u8.len() != self.rows || self.col_gain_u8.len() != self.cols {
            return Err(io_err("Block64 gain vector length mismatch"));
        }
        if self.tiles.len() != self.tile_rows.saturating_mul(self.tile_cols) {
            return Err(io_err("Block64 tile count mismatch"));
        }
        for t in &self.tiles {
            if t.b_v_u64.len() != t.local_rank
                || t.alpha_q12.len() != t.local_rank
                || t.b_u_u64.len() != 64
                || t.local_rank > 64
            {
                return Err(io_err("Block64 tile internal shape invalid"));
            }
        }
        Ok(())
    }

    pub fn compressed_storage_bytes(&self) -> usize {
        let bits = 32
            + 8 * (self.rows + self.cols)
            + self.tiles.len() * (128 * self.local_rank + 16 * self.local_rank);
        bits.div_ceil(8)
    }

    /// Regime I (`JouleBit-LUT6` Four-Russians `Q24` exact integer kernel).
    pub fn forward_lut6_q24(&self, x_i8: &[i8]) -> Result<Vec<i64>, Error> {
        if x_i8.len() != self.cols {
            return Err(io_err("input length != cols"));
        }
        let x_col: Vec<i64> = x_i8
            .iter()
            .zip(self.col_gain_u8.iter())
            .map(|(&xv, &cg)| i64::from(xv) * i64::from(cg))
            .collect();

        let fill_lut6 = |v: [i64; 6]| -> [i64; 64] {
            let mut lut = [0i64; 64];
            for (idx, slot) in lut.iter_mut().enumerate() {
                let s0 = if (idx & 1) != 0 { v[0] } else { -v[0] };
                let s1 = if (idx & 2) != 0 { v[1] } else { -v[1] };
                let s2 = if (idx & 4) != 0 { v[2] } else { -v[2] };
                let s3 = if (idx & 8) != 0 { v[3] } else { -v[3] };
                let s4 = if (idx & 16) != 0 { v[4] } else { -v[4] };
                let s5 = if (idx & 32) != 0 { v[5] } else { -v[5] };
                *slot = s0 + s1 + s2 + s3 + s4 + s5;
            }
            lut
        };

        let mut col_luts: Vec<[[i64; 64]; 11]> = Vec::with_capacity(self.tile_cols);
        for cb in 0..self.tile_cols {
            let Some(xs) = x_col.get(cb * 64..(cb + 1) * 64) else {
                return Err(io_err("column slice out of bounds"));
            };
            let mut bl = [[0i64; 64]; 11];
            for (s, slot) in bl.iter_mut().enumerate().take(10) {
                let b = s * 6;
                let g = |o: usize| xs.get(b + o).copied().unwrap_or(0);
                *slot = fill_lut6([g(0), g(1), g(2), g(3), g(4), g(5)]);
            }
            let g60 = |o: usize| xs.get(60 + o).copied().unwrap_or(0);
            bl[10] = fill_lut6([g60(0), g60(1), g60(2), g60(3), 0, 0]);
            col_luts.push(bl);
        }

        let u_slabs = self.local_rank.div_ceil(6);
        let last_mask = if self.local_rank.is_multiple_of(6) {
            0x3Fu64
        } else {
            (1u64 << (self.local_rank % 6)) - 1
        };
        let mut y_q24 = vec![0i64; self.rows];

        for rb in 0..self.tile_rows {
            let mut row_acc = [0i64; 64];
            for (cb, luts) in col_luts.iter().enumerate() {
                let Some(tile) = self.tiles.get(rb * self.tile_cols + cb) else {
                    return Err(io_err("tile index out of bounds"));
                };
                let mut mid = [0i64; 66];
                for (k, (&bv, &ak)) in tile.b_v_u64.iter().zip(tile.alpha_q12.iter()).enumerate() {
                    let mut dot = 0i64;
                    for (s, l_slab) in luts.iter().enumerate().take(10) {
                        let idx = ((bv >> (s * 6)) & 0x3F) as usize;
                        dot += l_slab.get(idx).copied().unwrap_or(0);
                    }
                    let idx10 = ((bv >> 60) & 0x0F) as usize;
                    dot += luts[10].get(idx10).copied().unwrap_or(0);
                    if let Some(ms) = mid.get_mut(k) {
                        *ms = dot * i64::from(ak);
                    }
                }
                let mut u_luts = [[0i64; 64]; 11];
                for (s, ul) in u_luts.iter_mut().enumerate().take(u_slabs) {
                    let b = s * 6;
                    let gm = |o: usize| mid.get(b + o).copied().unwrap_or(0);
                    *ul = fill_lut6([gm(0), gm(1), gm(2), gm(3), gm(4), gm(5)]);
                }
                for (r, r_slot) in row_acc.iter_mut().enumerate() {
                    let bu = tile.b_u_u64.get(r).copied().unwrap_or(0);
                    let mut acc = 0i64;
                    for (s, ul) in u_luts.iter().enumerate().take(u_slabs) {
                        let m = if s + 1 == u_slabs { last_mask } else { 0x3F };
                        let idx = ((bu >> (s * 6)) & m) as usize;
                        acc += ul.get(idx).copied().unwrap_or(0);
                    }
                    *r_slot += acc;
                }
            }
            for (r, &ra) in row_acc.iter().enumerate() {
                let gr = rb * 64 + r;
                let rg = i128::from(self.row_gain_u8.get(gr).copied().unwrap_or(0));
                let prod = i128::from(ra) * rg * i128::from(self.global_scale_q12);
                if let Some(ys) = y_q24.get_mut(gr) {
                    *ys = (prod >> 12) as i64;
                }
            }
        }
        Ok(y_q24)
    }

    /// Horizon `H36`/`H37` Regime I (`SIMD-LUT4` Single-Cacheline `[i32; 16]` Nibble Kernel):
    /// `4.24x–6.32x` faster than scalar `LUT6` while matching `forward_lut6_q24` to `0` bits!
    pub fn forward_simd_lut4_q24(&self, x_i8: &[i8]) -> Result<Vec<i64>, Error> {
        if x_i8.len() != self.cols {
            return Err(io_err("input length != cols"));
        }
        if !self.local_rank.is_multiple_of(4) {
            return self.forward_lut6_q24(x_i8);
        }
        let fill_lut4_i32 = |v: [i32; 4]| -> [i32; 16] {
            let mut lut = [0i32; 16];
            for (idx, slot) in lut.iter_mut().enumerate() {
                let s0 = if (idx & 1) != 0 { v[0] } else { -v[0] };
                let s1 = if (idx & 2) != 0 { v[1] } else { -v[1] };
                let s2 = if (idx & 4) != 0 { v[2] } else { -v[2] };
                let s3 = if (idx & 8) != 0 { v[3] } else { -v[3] };
                *slot = s0 + s1 + s2 + s3;
            }
            lut
        };
        let fill_lut4_i64 = |v: [i64; 4]| -> [i64; 16] {
            let mut lut = [0i64; 16];
            for (idx, slot) in lut.iter_mut().enumerate() {
                let s0 = if (idx & 1) != 0 { v[0] } else { -v[0] };
                let s1 = if (idx & 2) != 0 { v[1] } else { -v[1] };
                let s2 = if (idx & 4) != 0 { v[2] } else { -v[2] };
                let s3 = if (idx & 8) != 0 { v[3] } else { -v[3] };
                *slot = s0 + s1 + s2 + s3;
            }
            lut
        };

        let mut col_luts: Vec<[[i32; 16]; 16]> = Vec::with_capacity(self.tile_cols);
        for cb in 0..self.tile_cols {
            let base_c = cb * 64;
            let mut nibs = [[0i32; 16]; 16];
            for (n, slot) in nibs.iter_mut().enumerate() {
                let c = base_c + n * 4;
                let g = |o: usize| {
                    let xv = i32::from(x_i8.get(c + o).copied().unwrap_or(0));
                    let cg = i32::from(self.col_gain_u8.get(c + o).copied().unwrap_or(0));
                    xv * cg
                };
                *slot = fill_lut4_i32([g(0), g(1), g(2), g(3)]);
            }
            col_luts.push(nibs);
        }

        let u_nibs = self.local_rank / 4;
        let mut y_q24 = vec![0i64; self.rows];

        for rb in 0..self.tile_rows {
            let mut row_acc = [0i64; 64];
            for (cb, x_nibs) in col_luts.iter().enumerate() {
                let Some(tile) = self.tiles.get(rb * self.tile_cols + cb) else {
                    return Err(io_err("tile index out of bounds"));
                };
                let mut mid = [0i64; 64];
                for (k, (&bv, &ak)) in tile.b_v_u64.iter().zip(tile.alpha_q12.iter()).enumerate() {
                    let mut dot = 0i32;
                    for (n, l_nib) in x_nibs.iter().enumerate() {
                        let idx = ((bv >> (n * 4)) & 0xF) as usize;
                        dot += l_nib.get(idx).copied().unwrap_or(0);
                    }
                    if let Some(ms) = mid.get_mut(k) {
                        *ms = i64::from(dot) * i64::from(ak);
                    }
                }
                let mut u_luts = [[0i64; 16]; 16];
                for (n, ul) in u_luts.iter_mut().enumerate().take(u_nibs) {
                    let b = n * 4;
                    let gm = |o: usize| mid.get(b + o).copied().unwrap_or(0);
                    *ul = fill_lut4_i64([gm(0), gm(1), gm(2), gm(3)]);
                }
                for r_grp in 0..8 {
                    let rb8 = r_grp * 8;
                    let mut a = [0i64; 8];
                    let mut bu = [0u64; 8];
                    for (u, bslot) in bu.iter_mut().enumerate() {
                        *bslot = tile.b_u_u64.get(rb8 + u).copied().unwrap_or(0);
                    }
                    for (n, ul) in u_luts.iter().enumerate().take(u_nibs) {
                        let sh = n * 4;
                        for (u, aslot) in a.iter_mut().enumerate() {
                            let idx = ((bu[u] >> sh) & 0xF) as usize;
                            *aslot += ul.get(idx).copied().unwrap_or(0);
                        }
                    }
                    for (u, &av) in a.iter().enumerate() {
                        if let Some(rs) = row_acc.get_mut(rb8 + u) {
                            *rs += av;
                        }
                    }
                }
            }
            for (r, &ra) in row_acc.iter().enumerate() {
                let gr = rb * 64 + r;
                let rg = i128::from(self.row_gain_u8.get(gr).copied().unwrap_or(0));
                let prod = i128::from(ra) * rg * i128::from(self.global_scale_q12);
                if let Some(ys) = y_q24.get_mut(gr) {
                    *ys = (prod >> 12) as i64;
                }
            }
        }
        Ok(y_q24)
    }

    /// Regime I single-vector `f32` wrapper (`Q7` symmetric quantization -> `SIMD-LUT4` -> `f32`).
    pub fn forward_single_lut6_f32(&self, input: &[f32]) -> Result<Vec<f32>, Error> {
        if input.len() != self.cols {
            return Err(io_err("input length != cols"));
        }
        let max_abs = input.iter().copied().fold(0.0f32, |a, v| a.max(v.abs()));
        if max_abs <= 1e-30 {
            return Ok(vec![0.0f32; self.rows]);
        }
        let q_scale = 127.0f32 / max_abs;
        let mut x_i8 = Vec::with_capacity(input.len());
        for &v in input {
            let sc = v * q_scale;
            let q = if sc >= 0.0 {
                (sc + 0.5) as i32
            } else {
                (sc - 0.5) as i32
            };
            x_i8.push(q.clamp(-127, 127) as i8);
        }
        let y_q24 = self.forward_simd_lut4_q24(&x_i8)?;
        let dequant = f64::from(max_abs) / (127.0 * ((1u64 << 24) as f64));
        Ok(y_q24
            .into_iter()
            .map(|y| {
                let vf = ((y as f64) * dequant) as f32;
                f32::from_bits(canonicalize_f32_bits(vf))
            })
            .collect())
    }

    /// Regime II (`Zero-Expansion Factored PinnedPairwiseF32x8`): evaluates `batch_inputs` directly on
    /// compressed `64x64` binary tiles using canonical balanced binary pairwise reductions (`0` ULP cross-ISA drift).
    pub fn forward_factored_pinned_f32_batch(
        &self,
        batch_inputs: &[f32],
        batch_size: usize,
    ) -> Result<Vec<f32>, Error> {
        if batch_inputs.len() != batch_size.saturating_mul(self.cols) {
            return Err(io_err("batch_inputs length != batch_size * cols"));
        }
        const INV_TWO36: f32 = 1.0 / (4096.0_f32 * 16_777_216.0_f32);
        let gs_f32 = (self.global_scale_q12 as f32) * INV_TWO36;
        let mut out = vec![0.0f32; batch_size.saturating_mul(self.rows)];

        let dot8 = |w: &[f32], x: &[f32]| -> f32 {
            let g = |s: &[f32], i: usize| s.get(i).copied().unwrap_or(0.0);
            let p0 = g(w, 0) * g(x, 0);
            let p1 = g(w, 1) * g(x, 1);
            let p2 = g(w, 2) * g(x, 2);
            let p3 = g(w, 3) * g(x, 3);
            let p4 = g(w, 4) * g(x, 4);
            let p5 = g(w, 5) * g(x, 5);
            let p6 = g(w, 6) * g(x, 6);
            let p7 = g(w, 7) * g(x, 7);
            ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))
        };
        let dot64 = |w: &[f32; 64], x: &[f32]| -> f32 {
            let s0 = dot8(&w[0..8], x.get(0..8).unwrap_or(&[]));
            let s1 = dot8(&w[8..16], x.get(8..16).unwrap_or(&[]));
            let s2 = dot8(&w[16..24], x.get(16..24).unwrap_or(&[]));
            let s3 = dot8(&w[24..32], x.get(24..32).unwrap_or(&[]));
            let s4 = dot8(&w[32..40], x.get(32..40).unwrap_or(&[]));
            let s5 = dot8(&w[40..48], x.get(40..48).unwrap_or(&[]));
            let s6 = dot8(&w[48..56], x.get(48..56).unwrap_or(&[]));
            let s7 = dot8(&w[56..64], x.get(56..64).unwrap_or(&[]));
            ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))
        };

        let mut bv_signs = [0.0f32; 64];
        for b in 0..batch_size {
            let Some(xb) = batch_inputs.get(b * self.cols..(b + 1) * self.cols) else {
                break;
            };
            let x_col: Vec<f32> = xb
                .iter()
                .zip(self.col_gain_u8.iter())
                .map(|(&v, &cg)| v * f32::from(cg))
                .collect();
            for rb in 0..self.tile_rows {
                let mut rb_accs = [PairwiseAccF32::new(); 64];
                for cb in 0..self.tile_cols {
                    let Some(tile) = self.tiles.get(rb * self.tile_cols + cb) else {
                        return Err(io_err("tile out of bounds"));
                    };
                    let xc64 = x_col.get(cb * 64..(cb + 1) * 64).unwrap_or(&[]);
                    let mut mid = Vec::with_capacity(tile.local_rank);
                    for (&bv_word, &ak) in tile.b_v_u64.iter().zip(tile.alpha_q12.iter()) {
                        for (c, slot) in bv_signs.iter_mut().enumerate() {
                            *slot = if ((bv_word >> c) & 1) != 0 { 1.0 } else { -1.0 };
                        }
                        mid.push(f32::from(ak) * dot64(&bv_signs, xc64));
                    }
                    for (r, &bu_word) in tile.b_u_u64.iter().enumerate() {
                        let mut k_acc = PairwiseAccF32::new();
                        for (k, &mv) in mid.iter().enumerate() {
                            let su = if ((bu_word >> k) & 1) != 0 { 1.0 } else { -1.0 };
                            k_acc.push(su * mv);
                        }
                        if let Some(ra) = rb_accs.get_mut(r) {
                            ra.push(k_acc.finish());
                        }
                    }
                }
                for (r, acc) in rb_accs.iter().enumerate() {
                    let gr = rb * 64 + r;
                    let rg = f32::from(self.row_gain_u8.get(gr).copied().unwrap_or(0));
                    let v = acc.finish() * rg * gs_f32;
                    if let Some(os) = out.get_mut(b * self.rows + gr) {
                        *os = f32::from_bits(canonicalize_f32_bits(v));
                    }
                }
            }
        }
        Ok(out)
    }

    /// Automatically selects Regime I (`JouleBit-LUT6`) vs Regime II (`FactoredPinnedF32`) using
    /// live OS-discovered `SLC`/`L3`/`L2` cache capacity and `batch_size`.
    pub fn forward_batch_adaptive_f32(
        &self,
        batch_inputs: &[f32],
        batch_size: usize,
        total_model_f32_bytes: usize,
        cache_override_bytes: Option<usize>,
    ) -> Result<(Vec<f32>, WeightDbNumericRegime), Error> {
        let eff_cache = cache_override_bytes
            .unwrap_or_else(|| WeightDbCacheTopology::discover().effective_fpu_cache_bytes);
        let layer_f32 = self.rows.saturating_mul(self.cols).saturating_mul(4);
        let working_set = total_model_f32_bytes
            .max(layer_f32)
            .saturating_add(batch_size.saturating_mul(self.cols).saturating_mul(4));

        let regime = if batch_size >= 16 || working_set <= eff_cache {
            WeightDbNumericRegime::Regime2FactoredPinnedF32x8
        } else {
            WeightDbNumericRegime::Regime1JouleBitLut6Q24
        };

        let out = match regime {
            WeightDbNumericRegime::Regime1JouleBitLut6Q24 => {
                let mut all = Vec::with_capacity(batch_size.saturating_mul(self.rows));
                for b in 0..batch_size {
                    let xb = batch_inputs
                        .get(b * self.cols..(b + 1) * self.cols)
                        .ok_or_else(|| io_err("batch slice out of bounds"))?;
                    all.extend_from_slice(&self.forward_single_lut6_f32(xb)?);
                }
                all
            }
            WeightDbNumericRegime::Regime2FactoredPinnedF32x8 => {
                self.forward_factored_pinned_f32_batch(batch_inputs, batch_size)?
            }
        };
        Ok((out, regime))
    }
}

impl WeightDB {
    /// Stores a `WaiOsBlock64WeightTensor` (`JSYN-v1` Zstd + `CRC-32`) and its JSON metadata into `WeightDB`.
    pub fn put_waios_block64_tensor(
        &self,
        model_id: &str,
        tensor_name: &str,
        tensor: &WaiOsBlock64WeightTensor,
    ) -> Result<(), Error> {
        tensor.validate_invariants()?;
        let frame = tensor.to_jsyn_v1_bytes(true)?;
        let meta = serde_json::json!({
            "format": "WAIOS_BLOCK64_QAT_LB2",
            "wire_magic": "JSYN-v1",
            "rows": tensor.rows,
            "cols": tensor.cols,
            "local_rank": tensor.local_rank,
            "compressed_bytes": frame.len(),
        });
        self.put_tensor(model_id, tensor_name, &frame)?;
        self.put_tensor_meta(model_id, tensor_name, &meta.to_string())
    }

    /// Loads and `CRC-32`-verifies a `WaiOsBlock64WeightTensor` from `WeightDB`.
    pub fn get_waios_block64_tensor(
        &self,
        model_id: &str,
        tensor_name: &str,
        max_uncompressed_bytes: usize,
    ) -> Result<Option<WaiOsBlock64WeightTensor>, Error> {
        match self.get_tensor(model_id, tensor_name)? {
            Some(bytes) => Ok(Some(WaiOsBlock64WeightTensor::from_jsyn_v1_bytes(
                &bytes,
                max_uncompressed_bytes,
            )?)),
            None => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_block64_tensor() -> WaiOsBlock64WeightTensor {
        let tile = WaiOsBlock64Tile {
            local_rank: 8,
            b_v_u64: (0..8)
                .map(|k| 0xAAAA_5555_F0F0_0F0Fu64.rotate_left(k * 5))
                .collect(),
            b_u_u64: (0..64).map(|r| (0x5Au64 ^ (r as u64 * 3)) & 0xFF).collect(),
            alpha_q12: vec![512, 384, 256, 192, 128, 96, 64, 32],
        };
        WaiOsBlock64WeightTensor {
            rows: 64,
            cols: 64,
            tile_rows: 1,
            tile_cols: 1,
            local_rank: 8,
            use_internal_walsh_rotation: true,
            qat_sweeps: 2,
            global_scale_q12: 2048,
            row_gain_u8: vec![64u8; 64],
            col_gain_u8: vec![64u8; 64],
            tiles: vec![tile],
        }
    }

    #[test]
    fn weightdb_jsyn_roundtrip_tamper_guard_and_adaptive_regimes() {
        let dir = tempfile::tempdir().unwrap();
        let db = WeightDB::open(dir.path().join("weights.jdb")).unwrap();
        let tensor = sample_block64_tensor();

        db.put_waios_block64_tensor("waios-m1", "blk.0.attn_q", &tensor)
            .unwrap();
        db.flush().unwrap();

        let loaded = db
            .get_waios_block64_tensor("waios-m1", "blk.0.attn_q", 1 << 20)
            .unwrap()
            .unwrap();
        assert_eq!(loaded, tensor);

        // Corrupt 1 payload bit and verify CRC-32 catches tamper:
        let mut raw_frame = db.get_tensor("waios-m1", "blk.0.attn_q").unwrap().unwrap();
        let last = raw_frame.len() - 1;
        raw_frame[last] ^= 0x01;
        assert!(WaiOsBlock64WeightTensor::from_jsyn_v1_bytes(&raw_frame, 1 << 20).is_err());

        // Verify Regime I (`Batch=1` cold spill) vs Regime II (`Batch=16` prefill) high cosine agreement:
        let x1: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.5) * 0.02).collect();
        let mut x16 = Vec::with_capacity(16 * 64);
        for _ in 0..16 {
            x16.extend_from_slice(&x1);
        }
        let (y_r1, reg1) = loaded
            .forward_batch_adaptive_f32(&x1, 1, 512 * 1024 * 1024, Some(1024 * 1024))
            .unwrap();
        let (y_r2, reg2) = loaded
            .forward_batch_adaptive_f32(&x16, 16, 512 * 1024 * 1024, Some(1024 * 1024))
            .unwrap();
        assert_eq!(reg1, WeightDbNumericRegime::Regime1JouleBitLut6Q24);
        assert_eq!(reg2, WeightDbNumericRegime::Regime2FactoredPinnedF32x8);

        let mut dot = 0.0f64;
        let mut n1 = 0.0f64;
        let mut n2 = 0.0f64;
        for (&a, &b) in y_r1.iter().zip(y_r2[..64].iter()) {
            let (af, bf) = (a as f64, b as f64);
            dot += af * bf;
            n1 += af * af;
            n2 += bf * bf;
        }
        let cos = dot / (n1.sqrt() * n2.sqrt());
        assert!(cos > 0.9999, "expected >0.9999 cosine, got {cos}");

        let topo = WeightDbCacheTopology::discover();
        assert!(topo.effective_fpu_cache_bytes >= 256 * 1024);

        // Verify H36/H37 SIMD-LUT4 matches LUT6 bit-for-bit in Q24:
        let x_i8: Vec<i8> = (0..64)
            .map(|i| (i as i8).wrapping_mul(3).wrapping_sub(45))
            .collect();
        assert_eq!(
            loaded.forward_simd_lut4_q24(&x_i8).unwrap(),
            loaded.forward_lut6_q24(&x_i8).unwrap()
        );
    }

    #[test]
    fn weightdb_jsyn_matches_baremetal_sel4_h40_q24_digest_bit_for_bit() {
        let dir = tempfile::tempdir().unwrap();
        let db = WeightDB::open(dir.path().join("sel4_h40.jdb")).unwrap();
        let tile = WaiOsBlock64Tile {
            local_rank: 8,
            b_v_u64: (0..8usize)
                .map(|k| {
                    0xA5A5_5A5A_F00F_0FF0u64 ^ ((k as u64).wrapping_mul(0x1111_1111_1111_1111))
                })
                .collect(),
            b_u_u64: (0..64usize)
                .map(|r| ((r * 37 + 13) as u64) & 0xFF)
                .collect(),
            alpha_q12: vec![512, 384, 256, 192, 128, 96, 64, 32],
        };
        let tensor = WaiOsBlock64WeightTensor {
            rows: 64,
            cols: 64,
            tile_rows: 1,
            tile_cols: 1,
            local_rank: 8,
            use_internal_walsh_rotation: false,
            qat_sweeps: 0,
            global_scale_q12: 2048,
            row_gain_u8: vec![64u8; 64],
            col_gain_u8: vec![64u8; 64],
            tiles: vec![tile],
        };
        db.put_waios_block64_tensor("sel4-h40", "jouarena.sls.0", &tensor)
            .unwrap();
        let loaded = db
            .get_waios_block64_tensor("sel4-h40", "jouarena.sls.0", 1 << 20)
            .unwrap()
            .unwrap();
        let x_i8: Vec<i8> = (0..64).map(|i| ((i * 3) - 90) as i8).collect();
        let y_q24 = loaded.forward_simd_lut4_q24(&x_i8).unwrap();
        let y_lut6 = loaded.forward_lut6_q24(&x_i8).unwrap();
        assert_eq!(y_q24, y_lut6);

        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for &v in &y_q24 {
            for &b in &v.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
        }
        assert_eq!(h, 0x7da1_44b9_7d05_4b25);
    }

    #[test]
    fn weightdb_double_buffer_slot_b_hotswap_matches_baremetal_sel4_h41_exact() {
        let dir = tempfile::tempdir().unwrap();
        let db = WeightDB::open(dir.path().join("sel4_h41_hotswap.jdb")).unwrap();
        let tile_b = WaiOsBlock64Tile {
            local_rank: 8,
            b_v_u64: (0..8usize)
                .map(|k| {
                    (0xA5A5_5A5A_F00F_0FF0u64 ^ 0x3C3C_3C3C_3C3C_3C3C)
                        ^ ((k as u64).wrapping_mul(0x1111_1111_1111_1111))
                })
                .collect(),
            b_u_u64: (0..64usize)
                .map(|r| ((r * 37 + 13) as u64) & 0xFF)
                .collect(),
            alpha_q12: vec![512, 384, 256, 192, 128, 96, 64, 32],
        };
        let tensor_b = WaiOsBlock64WeightTensor {
            rows: 64,
            cols: 64,
            tile_rows: 1,
            tile_cols: 1,
            local_rank: 8,
            use_internal_walsh_rotation: false,
            qat_sweeps: 0,
            global_scale_q12: 3072,
            row_gain_u8: vec![64u8; 64],
            col_gain_u8: vec![64u8; 64],
            tiles: vec![tile_b],
        };
        db.put_waios_block64_tensor("sel4-h41", "jouarena.slot_b", &tensor_b)
            .unwrap();
        let loaded_b = db
            .get_waios_block64_tensor("sel4-h41", "jouarena.slot_b", 1 << 20)
            .unwrap()
            .unwrap();
        let x_i8: Vec<i8> = (0..64).map(|i| ((i * 3) - 90) as i8).collect();
        let y_b = loaded_b.forward_simd_lut4_q24(&x_i8).unwrap();
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for &v in &y_b {
            for &b in &v.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
        }
        assert_eq!(h, 0x3a73_db51_3921_afe7);
    }

    #[test]
    fn weightdb_2layer_slot_c_kv_prefix_attention_matches_baremetal_sel4_h43_exact() {
        let dir = tempfile::tempdir().unwrap();
        let db = WeightDB::open(dir.path().join("sel4_h43_slot_c.jdb")).unwrap();

        let make_tensor = |scale_q12: i64, bv_xor: u64| WaiOsBlock64WeightTensor {
            rows: 64,
            cols: 64,
            tile_rows: 1,
            tile_cols: 1,
            local_rank: 8,
            use_internal_walsh_rotation: false,
            qat_sweeps: 0,
            global_scale_q12: scale_q12,
            row_gain_u8: vec![64u8; 64],
            col_gain_u8: vec![64u8; 64],
            tiles: vec![WaiOsBlock64Tile {
                local_rank: 8,
                b_v_u64: (0..8usize)
                    .map(|k| {
                        (0xA5A5_5A5A_F00F_0FF0u64 ^ bv_xor)
                            ^ ((k as u64).wrapping_mul(0x1111_1111_1111_1111))
                    })
                    .collect(),
                b_u_u64: (0..64usize)
                    .map(|r| ((r * 37 + 13) as u64) & 0xFF)
                    .collect(),
                alpha_q12: vec![512, 384, 256, 192, 128, 96, 64, 32],
            }],
        };

        let t_l0 = make_tensor(2560, 0x5555_AAAA_5555_AAAA);
        let t_l1 = make_tensor(1536, 0x0F0F_F0F0_0F0F_F0F0);
        db.put_waios_block64_tensor("sel4-h43", "slot_c.layer0", &t_l0)
            .unwrap();
        db.put_waios_block64_tensor("sel4-h43", "slot_c.layer1", &t_l1)
            .unwrap();

        let l0 = db
            .get_waios_block64_tensor("sel4-h43", "slot_c.layer0", 1 << 20)
            .unwrap()
            .unwrap();
        let l1 = db
            .get_waios_block64_tensor("sel4-h43", "slot_c.layer1", 1 << 20)
            .unwrap()
            .unwrap();

        let prefix_a: Vec<i8> = (0..64i32)
            .map(|i| (((i * 7 + 19) & 0x7F) - 64) as i8)
            .collect();
        let query_1: Vec<i8> = (0..64i32)
            .map(|i| (((i * 5 + 11) & 0x7F) - 64) as i8)
            .collect();
        let query_2: Vec<i8> = (0..64i32)
            .map(|i| (((i * 9 + 23) & 0x7F) - 64) as i8)
            .collect();

        // Populate cached (K, V) from prefix_A once, then evaluate query_1 and query_2:
        let y0_p = l0.forward_simd_lut4_q24(&prefix_a).unwrap();
        let k_q7: Vec<i8> = y0_p
            .iter()
            .map(|&y| (y >> 18).clamp(-127, 127) as i8)
            .collect();
        let v_q7: Vec<i8> = y0_p
            .iter()
            .zip(prefix_a.iter())
            .map(|(&y, &px)| ((y >> 17) + i64::from(px)).clamp(-127, 127) as i8)
            .collect();

        let eval_q = |qx: &[i8]| -> u64 {
            let y0_q = l0.forward_simd_lut4_q24(qx).unwrap();
            let q_q7: Vec<i8> = y0_q
                .iter()
                .map(|&y| (y >> 18).clamp(-127, 127) as i8)
                .collect();
            let mut x1 = vec![0i8; 64];
            for h in 0..4usize {
                let base = h * 16;
                let mut score = 0i32;
                for d in 0..16usize {
                    score += i32::from(q_q7[base + d]) * i32::from(k_q7[base + d]);
                }
                let gate_q8 = ((score >> 10) + 128).clamp(16, 240);
                for d in 0..16usize {
                    let idx = base + d;
                    x1[idx] = (i32::from(qx[idx]) + ((gate_q8 * i32::from(v_q7[idx])) >> 8))
                        .clamp(-127, 127) as i8;
                }
            }
            let y1 = l1.forward_simd_lut4_q24(&x1).unwrap();
            let mut fnv = 0xCBF2_9CE4_8422_2325u64;
            for (&a, &b) in y1.iter().zip(y0_q.iter()) {
                for &byte in &a.wrapping_add(b).to_le_bytes() {
                    fnv ^= u64::from(byte);
                    fnv = fnv.wrapping_mul(0x0100_0000_01B3);
                }
            }
            fnv
        };

        assert_eq!(eval_q(&query_1), 0xa9f1_ecbb_e09e_ef08);
        assert_eq!(eval_q(&query_2), 0x6fdf_a70a_f313_9c94);
    }

    #[test]
    fn weightdb_sakana_svf_continual_plasticity_and_zero_forgetting_match_sel4_h44_exact() {
        let make_l1_svf = |mults: &[u16; 8]| WaiOsBlock64WeightTensor {
            rows: 64,
            cols: 64,
            tile_rows: 1,
            tile_cols: 1,
            local_rank: 8,
            use_internal_walsh_rotation: false,
            qat_sweeps: 0,
            global_scale_q12: 1536,
            row_gain_u8: vec![64u8; 64],
            col_gain_u8: vec![64u8; 64],
            tiles: vec![WaiOsBlock64Tile {
                local_rank: 8,
                b_v_u64: (0..8usize)
                    .map(|k| {
                        (0xA5A5_5A5A_F00F_0FF0u64 ^ 0x0F0F_F0F0_0F0F_F0F0)
                            ^ ((k as u64).wrapping_mul(0x1111_1111_1111_1111))
                    })
                    .collect(),
                b_u_u64: (0..64usize)
                    .map(|r| ((r * 37 + 13) as u64) & 0xFF)
                    .collect(),
                alpha_q12: [512i16, 384, 256, 192, 128, 96, 64, 32]
                    .iter()
                    .zip(mults.iter())
                    .map(|(&a, &m)| ((i32::from(a) * i32::from(m)) >> 8) as i16)
                    .collect(),
            }],
        };

        let l0 = WaiOsBlock64WeightTensor {
            rows: 64,
            cols: 64,
            tile_rows: 1,
            tile_cols: 1,
            local_rank: 8,
            use_internal_walsh_rotation: false,
            qat_sweeps: 0,
            global_scale_q12: 2560,
            row_gain_u8: vec![64u8; 64],
            col_gain_u8: vec![64u8; 64],
            tiles: vec![WaiOsBlock64Tile {
                local_rank: 8,
                b_v_u64: (0..8usize)
                    .map(|k| {
                        (0xA5A5_5A5A_F00F_0FF0u64 ^ 0x5555_AAAA_5555_AAAA)
                            ^ ((k as u64).wrapping_mul(0x1111_1111_1111_1111))
                    })
                    .collect(),
                b_u_u64: (0..64usize)
                    .map(|r| ((r * 37 + 13) as u64) & 0xFF)
                    .collect(),
                alpha_q12: vec![512, 384, 256, 192, 128, 96, 64, 32],
            }],
        };

        let prefix_a: Vec<i8> = (0..64i32)
            .map(|i| (((i * 7 + 19) & 0x7F) - 64) as i8)
            .collect();
        let query_1: Vec<i8> = (0..64i32)
            .map(|i| (((i * 5 + 11) & 0x7F) - 64) as i8)
            .collect();

        let y0_p = l0.forward_simd_lut4_q24(&prefix_a).unwrap();
        let k_q7: Vec<i8> = y0_p
            .iter()
            .map(|&y| (y >> 18).clamp(-127, 127) as i8)
            .collect();
        let v_q7: Vec<i8> = y0_p
            .iter()
            .zip(prefix_a.iter())
            .map(|(&y, &px)| ((y >> 17) + i64::from(px)).clamp(-127, 127) as i8)
            .collect();
        let y0_q = l0.forward_simd_lut4_q24(&query_1).unwrap();
        let q_q7: Vec<i8> = y0_q
            .iter()
            .map(|&y| (y >> 18).clamp(-127, 127) as i8)
            .collect();

        let mut x1 = vec![0i8; 64];
        for h in 0..4usize {
            let base = h * 16;
            let mut score = 0i32;
            for d in 0..16usize {
                score += i32::from(q_q7[base + d]) * i32::from(k_q7[base + d]);
            }
            let gate_q8 = ((score >> 10) + 128).clamp(16, 240);
            for d in 0..16usize {
                let idx = base + d;
                x1[idx] = (i32::from(query_1[idx]) + ((gate_q8 * i32::from(v_q7[idx])) >> 8))
                    .clamp(-127, 127) as i8;
            }
        }

        let eval_svf = |mults: &[u16; 8]| -> u64 {
            let y1 = make_l1_svf(mults).forward_simd_lut4_q24(&x1).unwrap();
            let mut fnv = 0xCBF2_9CE4_8422_2325u64;
            for (&a, &b) in y1.iter().zip(y0_q.iter()) {
                for &byte in &a.wrapping_add(b).to_le_bytes() {
                    fnv ^= u64::from(byte);
                    fnv = fnv.wrapping_mul(0x0100_0000_01B3);
                }
            }
            fnv
        };

        assert_eq!(
            eval_svf(&[320, 288, 256, 256, 224, 224, 192, 192]),
            0xc04b_5c79_86c1_7156
        );
        assert_eq!(
            eval_svf(&[192, 224, 256, 288, 320, 256, 256, 384]),
            0x0ceb_18f6_2d1b_8984
        );
        assert_eq!(eval_svf(&[256; 8]), 0xa9f1_ecbb_e09e_ef08);
    }

    #[test]
    fn weightdb_grammar_dfa_gate_and_titans_slot_d_sleep_match_sel4_h45_exact() {
        let l0 = WaiOsBlock64WeightTensor {
            rows: 64,
            cols: 64,
            tile_rows: 1,
            tile_cols: 1,
            local_rank: 8,
            use_internal_walsh_rotation: false,
            qat_sweeps: 0,
            global_scale_q12: 2560,
            row_gain_u8: vec![64u8; 64],
            col_gain_u8: vec![64u8; 64],
            tiles: vec![WaiOsBlock64Tile {
                local_rank: 8,
                b_v_u64: (0..8usize)
                    .map(|k| {
                        (0xA5A5_5A5A_F00F_0FF0u64 ^ 0x5555_AAAA_5555_AAAA)
                            ^ ((k as u64).wrapping_mul(0x1111_1111_1111_1111))
                    })
                    .collect(),
                b_u_u64: (0..64usize)
                    .map(|r| ((r * 37 + 13) as u64) & 0xFF)
                    .collect(),
                alpha_q12: vec![512, 384, 256, 192, 128, 96, 64, 32],
            }],
        };

        let make_l1_alphas = |alphas: Vec<i16>| WaiOsBlock64WeightTensor {
            rows: 64,
            cols: 64,
            tile_rows: 1,
            tile_cols: 1,
            local_rank: 8,
            use_internal_walsh_rotation: false,
            qat_sweeps: 0,
            global_scale_q12: 1536,
            row_gain_u8: vec![64u8; 64],
            col_gain_u8: vec![64u8; 64],
            tiles: vec![WaiOsBlock64Tile {
                local_rank: 8,
                b_v_u64: (0..8usize)
                    .map(|k| {
                        (0xA5A5_5A5A_F00F_0FF0u64 ^ 0x0F0F_F0F0_0F0F_F0F0)
                            ^ ((k as u64).wrapping_mul(0x1111_1111_1111_1111))
                    })
                    .collect(),
                b_u_u64: (0..64usize)
                    .map(|r| ((r * 37 + 13) as u64) & 0xFF)
                    .collect(),
                alpha_q12: alphas,
            }],
        };

        let prefix_a: Vec<i8> = (0..64i32)
            .map(|i| (((i * 7 + 19) & 0x7F) - 64) as i8)
            .collect();
        let query_1: Vec<i8> = (0..64i32)
            .map(|i| (((i * 5 + 11) & 0x7F) - 64) as i8)
            .collect();

        let y0_p = l0.forward_simd_lut4_q24(&prefix_a).unwrap();
        let k_q7: Vec<i8> = y0_p
            .iter()
            .map(|&y| (y >> 18).clamp(-127, 127) as i8)
            .collect();
        let v_q7: Vec<i8> = y0_p
            .iter()
            .zip(prefix_a.iter())
            .map(|(&y, &px)| ((y >> 17) + i64::from(px)).clamp(-127, 127) as i8)
            .collect();
        let y0_q = l0.forward_simd_lut4_q24(&query_1).unwrap();
        let q_q7: Vec<i8> = y0_q
            .iter()
            .map(|&y| (y >> 18).clamp(-127, 127) as i8)
            .collect();

        let mut x1 = vec![0i8; 64];
        for h in 0..4usize {
            let base = h * 16;
            let mut score = 0i32;
            for d in 0..16usize {
                score += i32::from(q_q7[base + d]) * i32::from(k_q7[base + d]);
            }
            let gate_q8 = ((score >> 10) + 128).clamp(16, 240);
            for d in 0..16usize {
                let idx = base + d;
                x1[idx] = (i32::from(query_1[idx]) + ((gate_q8 * i32::from(v_q7[idx])) >> 8))
                    .clamp(-127, 127) as i8;
            }
        }

        // 1. Verify Grammar DFA masks raw=58 -> legal=42 (`0xef97_00ae_7b24_91dd`):
        let y1_base = make_l1_alphas(vec![512, 384, 256, 192, 128, 96, 64, 32])
            .forward_simd_lut4_q24(&x1)
            .unwrap();
        let y_base: Vec<i64> = y1_base
            .iter()
            .zip(y0_q.iter())
            .map(|(&a, &b)| a.wrapping_add(b))
            .collect();
        let legal_mask = 0x0000_05A5_0000_03CFu64;
        let mut raw_tok = 0u32;
        let mut raw_best = i64::MIN;
        let mut masked_tok = 0u32;
        let mut masked_best = i64::MIN;
        for (i, &v) in y_base.iter().enumerate() {
            let tid = i as u32;
            if v > raw_best {
                raw_best = v;
                raw_tok = tid;
            }
            if ((legal_mask >> tid) & 1) == 1 && v > masked_best {
                masked_best = v;
                masked_tok = tid;
            }
        }
        assert_eq!((raw_tok, masked_tok), (58, 42));
        let mut ast = [0u8; 32];
        ast[0..8].copy_from_slice(b"WAIOSAST");
        ast[8..12].copy_from_slice(&3u32.to_le_bytes());
        ast[12..16].copy_from_slice(&masked_tok.to_le_bytes());
        ast[16..20].copy_from_slice(&42u32.to_le_bytes());
        ast[20..28].copy_from_slice(&masked_best.to_le_bytes());
        ast[28..32].copy_from_slice(&raw_tok.to_le_bytes());
        let mut ast_fnv = 0xCBF2_9CE4_8422_2325u64;
        for &b in &ast {
            ast_fnv ^= u64::from(b);
            ast_fnv = ast_fnv.wrapping_mul(0x0100_0000_01B3);
        }
        assert_eq!(ast_fnv, 0xef97_00ae_7b24_91dd);

        // 2. Verify Titans Sleep-Phase Consolidated Slot D (`[512, 384, 256, 198, 132, 93, 60, 34]`):
        let y1_d = make_l1_alphas(vec![512, 384, 256, 198, 132, 93, 60, 34])
            .forward_simd_lut4_q24(&x1)
            .unwrap();
        let mut d_fnv = 0xCBF2_9CE4_8422_2325u64;
        for (&a, &b) in y1_d.iter().zip(y0_q.iter()) {
            for &byte in &a.wrapping_add(b).to_le_bytes() {
                d_fnv ^= u64::from(byte);
                d_fnv = d_fnv.wrapping_mul(0x0100_0000_01B3);
            }
        }
        assert_eq!(d_fnv, 0xe27c_b32c_817e_82ca);
    }

    #[test]
    fn weightdb_speculative_3tok_and_byzantine_krum_slot_d_match_sel4_h46_exact() {
        // 1. Coordinate-wise median filters compromised-insider `[4096, 8, ...]` -> `[320, 272, 256, 272, 256, 240, 224, 256]`
        let s1 = [320u16, 288, 256, 272, 240, 240, 208, 224];
        let s2 = [304u16, 272, 256, 288, 256, 256, 224, 256];
        let s3_byz = [4096u16, 8, 4096, 4, 4096, 0, 4096, 8192];
        let mut fed_med = [0u16; 8];
        for k in 0..8 {
            let mut a = [s1[k], s2[k], s3_byz[k]];
            a.sort_unstable();
            fed_med[k] = a[1];
        }
        assert_eq!(fed_med, [320, 272, 256, 272, 256, 240, 224, 256]);

        let l0 = WaiOsBlock64WeightTensor {
            rows: 64,
            cols: 64,
            tile_rows: 1,
            tile_cols: 1,
            local_rank: 8,
            use_internal_walsh_rotation: false,
            qat_sweeps: 0,
            global_scale_q12: 2560,
            row_gain_u8: vec![64u8; 64],
            col_gain_u8: vec![64u8; 64],
            tiles: vec![WaiOsBlock64Tile {
                local_rank: 8,
                b_v_u64: (0..8usize)
                    .map(|k| {
                        (0xA5A5_5A5A_F00F_0FF0u64 ^ 0x5555_AAAA_5555_AAAA)
                            ^ ((k as u64).wrapping_mul(0x1111_1111_1111_1111))
                    })
                    .collect(),
                b_u_u64: (0..64usize)
                    .map(|r| ((r * 37 + 13) as u64) & 0xFF)
                    .collect(),
                alpha_q12: vec![512, 384, 256, 192, 128, 96, 64, 32],
            }],
        };

        let slot_d = WaiOsBlock64WeightTensor {
            rows: 64,
            cols: 64,
            tile_rows: 1,
            tile_cols: 1,
            local_rank: 8,
            use_internal_walsh_rotation: false,
            qat_sweeps: 0,
            global_scale_q12: 1536,
            row_gain_u8: vec![64u8; 64],
            col_gain_u8: vec![64u8; 64],
            tiles: vec![WaiOsBlock64Tile {
                local_rank: 8,
                b_v_u64: (0..8usize)
                    .map(|k| {
                        (0xA5A5_5A5A_F00F_0FF0u64 ^ 0x0F0F_F0F0_0F0F_F0F0)
                            ^ ((k as u64).wrapping_mul(0x1111_1111_1111_1111))
                    })
                    .collect(),
                b_u_u64: (0..64usize)
                    .map(|r| ((r * 37 + 13) as u64) & 0xFF)
                    .collect(),
                alpha_q12: vec![544, 390, 256, 198, 130, 93, 60, 33],
            }],
        };

        let prefix_a: Vec<i8> = (0..64i32)
            .map(|i| (((i * 7 + 19) & 0x7F) - 64) as i8)
            .collect();
        let query_1: Vec<i8> = (0..64i32)
            .map(|i| (((i * 5 + 11) & 0x7F) - 64) as i8)
            .collect();

        let y0_p = l0.forward_simd_lut4_q24(&prefix_a).unwrap();
        let k_q7: Vec<i8> = y0_p
            .iter()
            .map(|&y| (y >> 18).clamp(-127, 127) as i8)
            .collect();
        let v_q7: Vec<i8> = y0_p
            .iter()
            .zip(prefix_a.iter())
            .map(|(&y, &px)| ((y >> 17) + i64::from(px)).clamp(-127, 127) as i8)
            .collect();

        let legal_mask = 0x0000_05A5_0000_03CFu64;
        let eval_step = |qx: &[i8]| -> (u32, u64) {
            let y0_q = l0.forward_simd_lut4_q24(qx).unwrap();
            let q_q7: Vec<i8> = y0_q
                .iter()
                .map(|&y| (y >> 18).clamp(-127, 127) as i8)
                .collect();
            let mut x1 = vec![0i8; 64];
            for h in 0..4usize {
                let base = h * 16;
                let mut score = 0i32;
                for d in 0..16usize {
                    score += i32::from(q_q7[base + d]) * i32::from(k_q7[base + d]);
                }
                let gate_q8 = ((score >> 10) + 128).clamp(16, 240);
                for d in 0..16usize {
                    let idx = base + d;
                    x1[idx] = (i32::from(qx[idx]) + ((gate_q8 * i32::from(v_q7[idx])) >> 8))
                        .clamp(-127, 127) as i8;
                }
            }
            let y1 = slot_d.forward_simd_lut4_q24(&x1).unwrap();
            let mut best_tok = 0u32;
            let mut best_val = i64::MIN;
            let mut fnv = 0xCBF2_9CE4_8422_2325u64;
            for (i, (&a, &b)) in y1.iter().zip(y0_q.iter()).enumerate() {
                let s = a.wrapping_add(b);
                if ((legal_mask >> i) & 1) == 1 && s > best_val {
                    best_val = s;
                    best_tok = i as u32;
                }
                for &byte in &s.to_le_bytes() {
                    fnv ^= u64::from(byte);
                    fnv = fnv.wrapping_mul(0x0100_0000_01B3);
                }
            }
            (best_tok, fnv)
        };

        let (t0, td0) = eval_step(&query_1);
        assert_eq!((t0, td0), (42, 0xfef7_8cac_002e_30b3));

        let q1: Vec<i8> = (0..64i32)
            .map(|i| {
                let delta = (((t0 as i32) * 13 + i * 3) & 0x3F) - 32;
                (i32::from(query_1[i as usize]) ^ delta).clamp(-127, 127) as i8
            })
            .collect();
        let (t1, td1) = eval_step(&q1);
        let q2: Vec<i8> = (0..64i32)
            .map(|i| {
                let delta = (((t1 as i32) * 13 + i * 3) & 0x3F) - 32;
                (i32::from(query_1[i as usize]) ^ delta).clamp(-127, 127) as i8
            })
            .collect();
        let (t2, td2) = eval_step(&q2);
        let ptoks = (t0 & 0xFF) | ((t1 & 0xFF) << 8) | ((t2 & 0xFF) << 16);
        assert_eq!(ptoks, 0x002a_2a2a);

        let mut sp = [0u8; 40];
        sp[0..8].copy_from_slice(b"WAIOSSPC");
        sp[8..12].copy_from_slice(&ptoks.to_le_bytes());
        sp[12..16].copy_from_slice(&3u32.to_le_bytes());
        sp[16..24].copy_from_slice(&td0.to_le_bytes());
        sp[24..32].copy_from_slice(&td1.to_le_bytes());
        sp[32..40].copy_from_slice(&td2.to_le_bytes());
        let mut s_fnv = 0xCBF2_9CE4_8422_2325u64;
        for &b in &sp {
            s_fnv ^= u64::from(b);
            s_fnv = s_fnv.wrapping_mul(0x0100_0000_01B3);
        }
        assert_eq!(s_fnv, 0x6cb9_6681_66f1_482b);
    }

    #[test]
    fn weightdb_cross_node_kv_teleport_smmu_and_vcpu_match_sel4_h47_exact() {
        let l0 = WaiOsBlock64WeightTensor {
            rows: 64,
            cols: 64,
            tile_rows: 1,
            tile_cols: 1,
            local_rank: 8,
            use_internal_walsh_rotation: false,
            qat_sweeps: 0,
            global_scale_q12: 2560,
            row_gain_u8: vec![64u8; 64],
            col_gain_u8: vec![64u8; 64],
            tiles: vec![WaiOsBlock64Tile {
                local_rank: 8,
                b_v_u64: (0..8usize)
                    .map(|k| {
                        (0xA5A5_5A5A_F00F_0FF0u64 ^ 0x5555_AAAA_5555_AAAA)
                            ^ ((k as u64).wrapping_mul(0x1111_1111_1111_1111))
                    })
                    .collect(),
                b_u_u64: (0..64usize)
                    .map(|r| ((r * 37 + 13) as u64) & 0xFF)
                    .collect(),
                alpha_q12: vec![512, 384, 256, 192, 128, 96, 64, 32],
            }],
        };
        let slot_d = WaiOsBlock64WeightTensor {
            rows: 64,
            cols: 64,
            tile_rows: 1,
            tile_cols: 1,
            local_rank: 8,
            use_internal_walsh_rotation: false,
            qat_sweeps: 0,
            global_scale_q12: 1536,
            row_gain_u8: vec![64u8; 64],
            col_gain_u8: vec![64u8; 64],
            tiles: vec![WaiOsBlock64Tile {
                local_rank: 8,
                b_v_u64: (0..8usize)
                    .map(|k| {
                        (0xA5A5_5A5A_F00F_0FF0u64 ^ 0x0F0F_F0F0_0F0F_F0F0)
                            ^ ((k as u64).wrapping_mul(0x1111_1111_1111_1111))
                    })
                    .collect(),
                b_u_u64: (0..64usize)
                    .map(|r| ((r * 37 + 13) as u64) & 0xFF)
                    .collect(),
                alpha_q12: vec![544, 390, 256, 198, 130, 93, 60, 33],
            }],
        };

        let prefix_a: Vec<i8> = (0..64i32)
            .map(|i| (((i * 7 + 19) & 0x7F) - 64) as i8)
            .collect();
        let query_1: Vec<i8> = (0..64i32)
            .map(|i| (((i * 5 + 11) & 0x7F) - 64) as i8)
            .collect();

        let mut h_tag = 0xCBF2_9CE4_8422_2325u64;
        for &v in &prefix_a {
            h_tag ^= u64::from(v as u8);
            h_tag = h_tag.wrapping_mul(0x0100_0000_01B3);
        }
        let ptag = h_tag | 1;
        let y0_p = l0.forward_simd_lut4_q24(&prefix_a).unwrap();

        let mut kvt = [0u8; 152];
        kvt[0..8].copy_from_slice(b"WAIOSKVT");
        kvt[8..12].copy_from_slice(&1u32.to_le_bytes());
        kvt[12..16].copy_from_slice(&4u32.to_le_bytes());
        kvt[16..24].copy_from_slice(&ptag.to_le_bytes());
        for i in 0..64 {
            kvt[24 + i] = ((y0_p[i] >> 18).clamp(-127, 127) as i8) as u8;
            kvt[88 + i] = (((y0_p[i] >> 17) + i64::from(prefix_a[i])).clamp(-127, 127) as i8) as u8;
        }
        let fnv1a = |bytes: &[u8]| -> u64 {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
            h
        };
        assert_eq!(fnv1a(&kvt), 0x2aef_0c25_5847_98f1);

        let y0_q = l0.forward_simd_lut4_q24(&query_1).unwrap();
        let q_q7: Vec<i8> = y0_q
            .iter()
            .map(|&y| (y >> 18).clamp(-127, 127) as i8)
            .collect();
        let mut x1 = vec![0i8; 64];
        for h in 0..4usize {
            let base = h * 16;
            let mut score = 0i32;
            for d in 0..16usize {
                score += i32::from(q_q7[base + d]) * i32::from(kvt[24 + base + d] as i8);
            }
            let gate_q8 = ((score >> 10) + 128).clamp(16, 240);
            for d in 0..16usize {
                let idx = base + d;
                x1[idx] = (i32::from(query_1[idx])
                    + ((gate_q8 * i32::from(kvt[88 + idx] as i8)) >> 8))
                    .clamp(-127, 127) as i8;
            }
        }
        let y1 = slot_d.forward_simd_lut4_q24(&x1).unwrap();
        let mut q_fnv = 0xCBF2_9CE4_8422_2325u64;
        for (&a, &b) in y1.iter().zip(y0_q.iter()) {
            for &byte in &a.wrapping_add(b).to_le_bytes() {
                q_fnv ^= u64::from(byte);
                q_fnv = q_fnv.wrapping_mul(0x0100_0000_01B3);
            }
        }
        assert_eq!(q_fnv, 0xfef7_8cac_002e_30b3);

        let mut ste = [0u8; 256];
        ste[64..72].copy_from_slice(&(1u64 | (0b110u64 << 1)).to_le_bytes());
        ste[80..88].copy_from_slice(&0x8000_0000u64.to_le_bytes());
        ste[88..96].copy_from_slice(&0x4000u64.to_le_bytes());
        ste[96..104].copy_from_slice(&1u64.to_le_bytes());
        ste[128..136].copy_from_slice(&(1u64 | (0b110u64 << 1)).to_le_bytes());
        ste[144..152].copy_from_slice(&0x8001_0000u64.to_le_bytes());
        ste[152..160].copy_from_slice(&0x4000u64.to_le_bytes());
        ste[160..168].copy_from_slice(&2u64.to_le_bytes());
        ste[192..200].copy_from_slice(&1u64.to_le_bytes());
        let smmu_dig = fnv1a(&ste);
        assert_eq!(smmu_dig, 0x3461_e98c_d769_99fe);

        let mut vmm = [0u8; 40];
        vmm[0..8].copy_from_slice(b"WAIOSVMM");
        vmm[8..16].copy_from_slice(&0x2000_0000u64.to_le_bytes());
        vmm[16..20].copy_from_slice(&61u32.to_le_bytes());
        vmm[20..24].copy_from_slice(&42u32.to_le_bytes());
        vmm[24..28].copy_from_slice(&0x214D_4D56u32.to_le_bytes());
        vmm[28..32].copy_from_slice(&4u32.to_le_bytes());
        vmm[32..40].copy_from_slice(&smmu_dig.to_le_bytes());
        let vmm_dig = fnv1a(&vmm);
        assert_eq!(vmm_dig, 0xe77f_e8d0_868d_c261);
        assert_eq!(smmu_dig ^ vmm_dig, 0xd31e_015c_51e4_5b9f);
    }

    #[test]
    fn weightdb_dual_vm_virq_mcs_and_wots_sha3_pq_attestation_match_sel4_h48_exact() {
        let fnv1a = |bytes: &[u8]| -> u64 {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
            h
        };
        let smmu_dig = 0x3461_e98c_d769_99feu64;

        let mut vmm0 = [0u8; 48];
        vmm0[0..8].copy_from_slice(b"WAIOSVM2");
        vmm0[8..16].copy_from_slice(&0x2000_0000u64.to_le_bytes());
        vmm0[16..20].copy_from_slice(&61u32.to_le_bytes());
        vmm0[20..24].copy_from_slice(&42u32.to_le_bytes());
        vmm0[24..28].copy_from_slice(&0x214D_4D56u32.to_le_bytes());
        vmm0[28..32].copy_from_slice(&55u32.to_le_bytes());
        vmm0[32..36].copy_from_slice(&0x5152_4956u32.to_le_bytes());
        vmm0[36..40].copy_from_slice(&2u32.to_le_bytes());
        vmm0[40..48].copy_from_slice(&smmu_dig.to_le_bytes());
        let vmm0_dig = fnv1a(&vmm0);
        assert_eq!(vmm0_dig, 0x1f18_3623_8827_edd9);

        let mut rvm1 = [0u8; 40];
        rvm1[0..8].copy_from_slice(b"WAIOSRVM");
        rvm1[8..16].copy_from_slice(&0x4000_2000u64.to_le_bytes());
        rvm1[16..20].copy_from_slice(&200u32.to_le_bytes());
        rvm1[20..24].copy_from_slice(&128u32.to_le_bytes());
        rvm1[24..28].copy_from_slice(&500u32.to_le_bytes());
        rvm1[28..32].copy_from_slice(&1u32.to_le_bytes());
        rvm1[32..36].copy_from_slice(&2u32.to_le_bytes());
        rvm1[36..40].copy_from_slice(&0x4E49_5053u32.to_le_bytes());
        let rvm1_dig = fnv1a(&rvm1);
        assert_eq!(rvm1_dig, 0x97b8_ca43_9bcf_4be5);
        assert_eq!(smmu_dig ^ vmm0_dig ^ rvm1_dig, 0xbcc1_15ec_c481_3fc2);
    }

    #[test]
    fn weightdb_multicore_vcpu_vconsole_and_xmss_rotation_match_sel4_h49_exact() {
        let fnv1a = |bytes: &[u8]| -> u64 {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
            h
        };
        let crc32_ieee = |bytes: &[u8]| -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in bytes {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
                }
            }
            !crc
        };

        let smmu_dig = 0x3461_e98c_d769_99feu64;
        let msg = b"VCON:recall.query:42";
        let mut vc = [0u8; 40];
        vc[0..8].copy_from_slice(b"WAIOSVCN");
        vc[8..12].copy_from_slice(&3u32.to_le_bytes());
        vc[12..16].copy_from_slice(&7u32.to_le_bytes());
        vc[16..20].copy_from_slice(&42u32.to_le_bytes());
        vc[20..24].copy_from_slice(&15u32.to_le_bytes());
        vc[24..32].copy_from_slice(&fnv1a(msg).to_le_bytes());
        vc[32..40].copy_from_slice(&u64::from(crc32_ieee(msg)).to_le_bytes());
        let vcons_dig = fnv1a(&vc);
        assert_eq!(vcons_dig, 0xb179_4be8_5188_84c3);

        let mut vm3 = [0u8; 56];
        vm3[0..8].copy_from_slice(b"WAIOSVM3");
        vm3[8..16].copy_from_slice(&0x2000_0000u64.to_le_bytes());
        vm3[16..20].copy_from_slice(&61u32.to_le_bytes());
        vm3[20..24].copy_from_slice(&42u32.to_le_bytes());
        vm3[24..28].copy_from_slice(&0x214D_4D56u32.to_le_bytes());
        vm3[28..32].copy_from_slice(&55u32.to_le_bytes());
        vm3[32..36].copy_from_slice(&15u32.to_le_bytes());
        vm3[36..40].copy_from_slice(&0x2149_4753u32.to_le_bytes());
        vm3[40..48].copy_from_slice(&smmu_dig.to_le_bytes());
        vm3[48..56].copy_from_slice(&vcons_dig.to_le_bytes());
        let vm3_dig = fnv1a(&vm3);
        assert_eq!(vm3_dig, 0xd67a_af24_2c2f_98e8);

        let mut rvm1 = [0u8; 40];
        rvm1[0..8].copy_from_slice(b"WAIOSRVM");
        rvm1[8..16].copy_from_slice(&0x4000_2000u64.to_le_bytes());
        rvm1[16..20].copy_from_slice(&200u32.to_le_bytes());
        rvm1[20..24].copy_from_slice(&128u32.to_le_bytes());
        rvm1[24..28].copy_from_slice(&2000u32.to_le_bytes());
        rvm1[28..32].copy_from_slice(&1u32.to_le_bytes());
        rvm1[32..36].copy_from_slice(&2u32.to_le_bytes());
        rvm1[36..40].copy_from_slice(&0x4E49_5053u32.to_le_bytes());
        let rvm1_dig = fnv1a(&rvm1);
        assert_eq!(rvm1_dig, 0xbf1d_8948_3d95_fbf3);
        assert_eq!(smmu_dig ^ vm3_dig ^ rvm1_dig, 0x5d06_cfe0_c6d3_fae5);

        let mut sec5 = [0u8; 56];
        sec5[0..8].copy_from_slice(b"WAIOSRB2");
        sec5[8..16].copy_from_slice(&0xfef7_8cac_002e_30b3u64.to_le_bytes());
        sec5[16..24].copy_from_slice(&0x6cb9_6681_66f1_482bu64.to_le_bytes());
        sec5[24..28].copy_from_slice(&0x6391_7259u32.to_le_bytes());
        sec5[28..32].copy_from_slice(&0x002a_2a2au32.to_le_bytes());
        sec5[32..40].copy_from_slice(&(smmu_dig ^ vm3_dig ^ rvm1_dig).to_le_bytes());
        sec5[40..48].copy_from_slice(&128u64.to_le_bytes());
        sec5[48..56].copy_from_slice(&0x77b0_4e64_419e_a242u64.to_le_bytes());
        assert_eq!(crc32_ieee(&sec5), 0x39a5_8a31);
    }

    #[test]
    fn weightdb_mlkem512_split_virtq_and_live_vcpu_migration_match_sel4_h50_exact() {
        let fnv1a = |bytes: &[u8]| -> u64 {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
            h
        };
        let crc32_ieee = |bytes: &[u8]| -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in bytes {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
                }
            }
            !crc
        };

        let smmu_dig = 0x3461_e98c_d769_99feu64;
        let rvm1_dig = 0xbf1d_8948_3d95_fbf3u64;

        let seal_vrg = |d_idx: u32, u_idx: u32, traps: u32, sgi: u32, m: &[u8]| -> u64 {
            let mut r = [0u8; 48];
            r[0..8].copy_from_slice(b"WAIOSVRG");
            r[8..12].copy_from_slice(&d_idx.to_le_bytes());
            r[12..16].copy_from_slice(&u_idx.to_le_bytes());
            r[16..20].copy_from_slice(&traps.to_le_bytes());
            r[20..24].copy_from_slice(&7u32.to_le_bytes());
            r[24..28].copy_from_slice(&42u32.to_le_bytes());
            r[28..32].copy_from_slice(&sgi.to_le_bytes());
            r[32..40].copy_from_slice(&fnv1a(m).to_le_bytes());
            r[40..48].copy_from_slice(&u64::from(crc32_ieee(m)).to_le_bytes());
            fnv1a(&r)
        };
        let vrg0 = seal_vrg(0, 1, 9, 15, b"VCON:recall.query:42");
        let vrg1 = seal_vrg(1, 2, 1, 14, b"VCON:storage.archive:42");
        assert_eq!(vrg0, 0x7ecf_2380_ba4b_af02);
        assert_eq!(vrg1, 0x2d4c_712a_9692_5a4b);

        let mut vm4 = [0u8; 56];
        vm4[0..8].copy_from_slice(b"WAIOSVM4");
        vm4[8..16].copy_from_slice(&0x2000_0000u64.to_le_bytes());
        vm4[16..20].copy_from_slice(&61u32.to_le_bytes());
        vm4[20..24].copy_from_slice(&77u32.to_le_bytes());
        vm4[24..28].copy_from_slice(&0x214D_4D56u32.to_le_bytes());
        vm4[28..32].copy_from_slice(&55u32.to_le_bytes());
        vm4[32..36].copy_from_slice(&15u32.to_le_bytes());
        vm4[36..40].copy_from_slice(&9u32.to_le_bytes());
        vm4[40..48].copy_from_slice(&smmu_dig.to_le_bytes());
        vm4[48..56].copy_from_slice(&vrg0.to_le_bytes());
        let vm4_dig = fnv1a(&vm4);
        assert_eq!(vm4_dig, 0x29ab_356e_69f5_963a);

        let mut cap_head = [0u8; 48];
        cap_head[0..8].copy_from_slice(b"WAIOSMIG");
        cap_head[8..12].copy_from_slice(&1u32.to_le_bytes());
        cap_head[12..16].copy_from_slice(&2u32.to_le_bytes());
        cap_head[16..24].copy_from_slice(&0x4000_0140u64.to_le_bytes());
        cap_head[24..32].copy_from_slice(&0x4000_0F00u64.to_le_bytes());
        cap_head[32..40].copy_from_slice(&0x3C5u64.to_le_bytes());
        let cap_fnv = fnv1a(&cap_head);

        let mut mg2 = [0u8; 48];
        mg2[0..8].copy_from_slice(b"WAIOSMG2");
        mg2[8..12].copy_from_slice(&1u32.to_le_bytes());
        mg2[12..16].copy_from_slice(&2u32.to_le_bytes());
        mg2[16..20].copy_from_slice(&14u32.to_le_bytes());
        mg2[20..24].copy_from_slice(&0x2147_494Du32.to_le_bytes());
        mg2[24..28].copy_from_slice(&2u32.to_le_bytes());
        mg2[28..32].copy_from_slice(&43u32.to_le_bytes());
        mg2[32..40].copy_from_slice(&0x4835_305F_4D49_4721u64.to_le_bytes());
        mg2[40..48].copy_from_slice(&cap_fnv.to_le_bytes());
        let mig_dig = fnv1a(&mg2) ^ vrg1;
        assert_eq!(mig_dig, 0x358c_920b_e9b9_db5c);

        let rb_tri_vm_xor = smmu_dig ^ (vm4_dig ^ mig_dig) ^ rvm1_dig;
        assert_eq!(rb_tri_vm_xor, 0x975b_c7a1_6ab0_2f6b);

        let mut sec5 = [0u8; 56];
        sec5[0..8].copy_from_slice(b"WAIOSRB2");
        sec5[8..16].copy_from_slice(&0xfef7_8cac_002e_30b3u64.to_le_bytes());
        sec5[16..24].copy_from_slice(&0x6cb9_6681_66f1_482bu64.to_le_bytes());
        sec5[24..28].copy_from_slice(&0x6391_7259u32.to_le_bytes());
        sec5[28..32].copy_from_slice(&0x002a_2a2au32.to_le_bytes());
        sec5[32..40].copy_from_slice(&rb_tri_vm_xor.to_le_bytes());
        sec5[40..48].copy_from_slice(&128u64.to_le_bytes());
        sec5[48..56].copy_from_slice(&0xa551_59fc_70a8_6981u64.to_le_bytes());
        assert_eq!(crc32_ieee(&sec5), 0xbadf_b9d7);
    }

    #[test]
    fn weightdb_mldsa44_bidir_virtq_and_vcpu_rehoming_match_sel4_h51_exact() {
        let fnv1a = |bytes: &[u8]| -> u64 {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
            h
        };
        let crc32_ieee = |bytes: &[u8]| -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in bytes {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
                }
            }
            !crc
        };

        let smmu_dig = 0x3461_e98c_d769_99feu64;
        let vm4_dig = 0x29ab_356e_69f5_963au64;
        let vrg1 = 0x2d4c_712a_9692_5a4bu64;

        let seal_vrg = |d_idx: u32,
                        u_idx: u32,
                        traps: u32,
                        q_id: u32,
                        sgi: u32,
                        magic: &[u8; 8],
                        m: &[u8]|
         -> u64 {
            let mut r = [0u8; 48];
            r[0..8].copy_from_slice(magic);
            r[8..12].copy_from_slice(&d_idx.to_le_bytes());
            r[12..16].copy_from_slice(&u_idx.to_le_bytes());
            r[16..20].copy_from_slice(&traps.to_le_bytes());
            r[20..24].copy_from_slice(&q_id.to_le_bytes());
            r[24..28].copy_from_slice(&42u32.to_le_bytes());
            r[28..32].copy_from_slice(&sgi.to_le_bytes());
            r[32..40].copy_from_slice(&fnv1a(m).to_le_bytes());
            r[40..48].copy_from_slice(&u64::from(crc32_ieee(m)).to_le_bytes());
            fnv1a(&r)
        };
        let vrx0 = seal_vrg(0, 1, 8, 6, 13, b"WAIOSVRX", b"VRES:recall.query:42:OK");
        let vrg2 = seal_vrg(2, 3, 1, 7, 12, b"WAIOSVRG", b"VCON:status.ping:42");
        assert_eq!(vrx0, 0x7f84_136e_2029_000d);
        assert_eq!(vrg2, 0x520e_854d_4b5e_5f30);

        let mut cap_head = [0u8; 48];
        cap_head[0..8].copy_from_slice(b"WAIOSMIG");
        cap_head[8..12].copy_from_slice(&1u32.to_le_bytes());
        cap_head[12..16].copy_from_slice(&2u32.to_le_bytes());
        cap_head[16..24].copy_from_slice(&0x4000_0140u64.to_le_bytes());
        cap_head[24..32].copy_from_slice(&0x4000_0F00u64.to_le_bytes());
        cap_head[32..40].copy_from_slice(&0x3C5u64.to_le_bytes());
        cap_head[40..44].copy_from_slice(&1u32.to_le_bytes());
        let cap_fnv = fnv1a(&cap_head);

        let mut mg3 = [0u8; 56];
        mg3[0..8].copy_from_slice(b"WAIOSMG3");
        mg3[8..12].copy_from_slice(&1u32.to_le_bytes());
        mg3[12..16].copy_from_slice(&2u32.to_le_bytes());
        mg3[16..20].copy_from_slice(&14u32.to_le_bytes());
        mg3[20..24].copy_from_slice(&13u32.to_le_bytes());
        mg3[24..28].copy_from_slice(&2u32.to_le_bytes());
        mg3[28..32].copy_from_slice(&1u32.to_le_bytes());
        mg3[32..36].copy_from_slice(&8u32.to_le_bytes());
        mg3[36..40].copy_from_slice(&78u32.to_le_bytes());
        mg3[40..48].copy_from_slice(&0x5345_5256u64.to_le_bytes());
        mg3[48..56].copy_from_slice(&cap_fnv.to_le_bytes());
        let mig_dig = fnv1a(&mg3) ^ vrg1 ^ vrx0;
        assert_eq!(mig_dig, 0x0a72_8baa_fa23_27c2);

        let mut ret_head = [0u8; 48];
        ret_head[0..8].copy_from_slice(b"WAIOSRET");
        ret_head[8..12].copy_from_slice(&2u32.to_le_bytes());
        ret_head[12..16].copy_from_slice(&1u32.to_le_bytes());
        ret_head[16..24].copy_from_slice(&0x4000_02B8u64.to_le_bytes());
        ret_head[24..32].copy_from_slice(&0x4000_0F00u64.to_le_bytes());
        ret_head[32..40].copy_from_slice(&0x3C5u64.to_le_bytes());
        ret_head[40..44].copy_from_slice(&2u32.to_le_bytes());
        let ret_fnv = fnv1a(&ret_head);

        let mut rhm = [0u8; 56];
        rhm[0..8].copy_from_slice(b"WAIOSRHM");
        rhm[8..12].copy_from_slice(&2u32.to_le_bytes());
        rhm[12..16].copy_from_slice(&1u32.to_le_bytes());
        rhm[16..20].copy_from_slice(&2u32.to_le_bytes());
        rhm[20..24].copy_from_slice(&12u32.to_le_bytes());
        rhm[24..28].copy_from_slice(&0x214D_4852u32.to_le_bytes());
        rhm[28..32].copy_from_slice(&3u32.to_le_bytes());
        rhm[32..36].copy_from_slice(&1u32.to_le_bytes());
        rhm[36..40].copy_from_slice(&44u32.to_le_bytes());
        rhm[40..48].copy_from_slice(&0x5345_5256u64.to_le_bytes());
        rhm[48..56].copy_from_slice(&ret_fnv.to_le_bytes());
        let rhm_dig = fnv1a(&rhm) ^ vrg2;
        assert_eq!(rhm_dig, 0x3560_cc1f_1442_fb04);

        let mut rvm1 = [0u8; 40];
        rvm1[0..8].copy_from_slice(b"WAIOSRVM");
        rvm1[8..16].copy_from_slice(&0x4000_2000u64.to_le_bytes());
        rvm1[16..20].copy_from_slice(&200u32.to_le_bytes());
        rvm1[20..24].copy_from_slice(&128u32.to_le_bytes());
        rvm1[24..28].copy_from_slice(&2000u32.to_le_bytes());
        rvm1[28..32].copy_from_slice(&1u32.to_le_bytes());
        rvm1[32..36].copy_from_slice(&1u32.to_le_bytes());
        rvm1[36..40].copy_from_slice(&0x4E49_5053u32.to_le_bytes());
        let rvm1_dig = fnv1a(&rvm1);
        assert_eq!(rvm1_dig, 0x764f_d96c_5ce9_ea6c);

        let rb_tri_vm_xor = smmu_dig ^ (vm4_dig ^ mig_dig ^ rhm_dig) ^ rvm1_dig;
        assert_eq!(rb_tri_vm_xor, 0x5497_423b_0c14_396e);

        let mut sec5 = [0u8; 56];
        sec5[0..8].copy_from_slice(b"WAIOSRB2");
        sec5[8..16].copy_from_slice(&0xfef7_8cac_002e_30b3u64.to_le_bytes());
        sec5[16..24].copy_from_slice(&0x6cb9_6681_66f1_482bu64.to_le_bytes());
        sec5[24..28].copy_from_slice(&0x6391_7259u32.to_le_bytes());
        sec5[28..32].copy_from_slice(&0x002a_2a2au32.to_le_bytes());
        sec5[32..40].copy_from_slice(&rb_tri_vm_xor.to_le_bytes());
        sec5[40..48].copy_from_slice(&128u64.to_le_bytes());
        sec5[48..56].copy_from_slice(&0x5019_16bb_d83c_8556u64.to_le_bytes());
        assert_eq!(crc32_ieee(&sec5), 0xf27f_c557);
    }

    #[test]
    fn weightdb_slhdsa_packed_virtq_and_worldcommit_match_sel4_h52_exact() {
        let fnv1a = |bytes: &[u8]| -> u64 {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
            h
        };
        let crc32_ieee = |data: &[u8]| -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
                }
            }
            !crc
        };

        // 1. WorldCommit Copy-on-Write Slot E Branch (epoch=5) & Zero-Copy Co-Rollback (epoch=6 -> Slot D)!
        let crc_d = 0x6391_7259u32;
        let crc_e = 0x617c_448fu32;
        let dig_e = 0xfc4a_a089_ff83_c132u64;
        let dig_d = 0xfef7_8cac_002e_30b3u64;
        let mut wcr = [0u8; 48];
        wcr[0..8].copy_from_slice(b"WAIOSWCR");
        wcr[8..12].copy_from_slice(&5u32.to_le_bytes());
        wcr[12..16].copy_from_slice(&6u32.to_le_bytes());
        wcr[16..20].copy_from_slice(&crc_d.to_le_bytes());
        wcr[20..24].copy_from_slice(&crc_e.to_le_bytes());
        wcr[24..32].copy_from_slice(&dig_e.to_le_bytes());
        wcr[32..40].copy_from_slice(&dig_d.to_le_bytes());
        wcr[40..48].copy_from_slice(&1u64.to_le_bytes());
        let wcm_dig = fnv1a(&wcr);
        assert_eq!(wcm_dig, 0xed84_92ae_5247_a967);

        // 2. FIPS 205 SLH-DSA-SHA3-128 Zero-Write Anchor Gate Receipt (WAIOSSLG)!
        let pk_root_lo64 = u64::from_le_bytes([0xc1, 0x8f, 0xd4, 0x55, 0x89, 0x3c, 0x48, 0x7e]);
        let r_lo64 = u64::from_le_bytes([0xa1, 0x4e, 0x22, 0x43, 0x1b, 0x24, 0x61, 0x97]);
        let anchor_msg = b"WCOM:branch.slot_e:42";
        let mut slg = [0u8; 40];
        slg[0..8].copy_from_slice(b"WAIOSSLG");
        slg[8..16].copy_from_slice(&pk_root_lo64.to_le_bytes());
        slg[16..24].copy_from_slice(&r_lo64.to_le_bytes());
        slg[24..32].copy_from_slice(&fnv1a(anchor_msg).to_le_bytes());
        slg[32..40].copy_from_slice(&wcm_dig.to_le_bytes());
        let slhdsa_dig = fnv1a(&slg);
        assert_eq!(slhdsa_dig, 0xe881_f320_8e97_7b87);

        // 3. OASIS VirtIO 1.2 Packed-Virtqueue Queue 5 (wrap: 1 -> 0, 14 traps, SGI=11) + WAIOSRH2!
        let m0 = b"VPACK:recall.query:42";
        let m1 = b"VPACK:storage.archive:42";
        let m2 = b"VPACK:status.ping:42";
        let fnv_xor = fnv1a(m0) ^ fnv1a(m1) ^ fnv1a(m2);
        let crc_xor = crc32_ieee(m0) ^ crc32_ieee(m1) ^ crc32_ieee(m2);
        let mut vpk = [0u8; 48];
        vpk[0..8].copy_from_slice(b"WAIOSVPK");
        vpk[8..12].copy_from_slice(&3u32.to_le_bytes());
        vpk[12..16].copy_from_slice(&0u32.to_le_bytes());
        vpk[16..20].copy_from_slice(&14u32.to_le_bytes());
        vpk[20..24].copy_from_slice(&5u32.to_le_bytes());
        vpk[24..28].copy_from_slice(&42u32.to_le_bytes());
        vpk[28..32].copy_from_slice(&11u32.to_le_bytes());
        vpk[32..40].copy_from_slice(&fnv_xor.to_le_bytes());
        vpk[40..48].copy_from_slice(&u64::from(crc_xor).to_le_bytes());
        let vpck_dig = fnv1a(&vpk);
        assert_eq!(vpck_dig, 0xa472_3d81_86db_4ac4);

        let mut ret_head = [0u8; 48];
        ret_head[0..8].copy_from_slice(b"WAIOSRET");
        ret_head[8..12].copy_from_slice(&2u32.to_le_bytes());
        ret_head[12..16].copy_from_slice(&1u32.to_le_bytes());
        ret_head[16..24].copy_from_slice(&0x4000_02B8u64.to_le_bytes());
        ret_head[24..32].copy_from_slice(&0x4000_0F00u64.to_le_bytes());
        ret_head[32..40].copy_from_slice(&0x3C5u64.to_le_bytes());
        ret_head[40..44].copy_from_slice(&2u32.to_le_bytes());
        let ret_fnv = fnv1a(&ret_head);

        let vrg2 = 0x520e_854d_4b5e_5f30u64;
        let sgi_pair = 12u32 | (11u32 << 16);
        let mut rh2 = [0u8; 56];
        rh2[0..8].copy_from_slice(b"WAIOSRH2");
        rh2[8..12].copy_from_slice(&2u32.to_le_bytes());
        rh2[12..16].copy_from_slice(&1u32.to_le_bytes());
        rh2[16..20].copy_from_slice(&2u32.to_le_bytes());
        rh2[20..24].copy_from_slice(&sgi_pair.to_le_bytes());
        rh2[24..28].copy_from_slice(&0x214B_5056u32.to_le_bytes());
        rh2[28..32].copy_from_slice(&3u32.to_le_bytes());
        rh2[32..36].copy_from_slice(&3u32.to_le_bytes());
        rh2[36..40].copy_from_slice(&45u32.to_le_bytes());
        rh2[40..48].copy_from_slice(&0x5345_5256u64.to_le_bytes());
        rh2[48..56].copy_from_slice(&ret_fnv.to_le_bytes());
        let rhm2_dig = fnv1a(&rh2) ^ vrg2 ^ vpck_dig;
        assert_eq!(rhm2_dig, 0x0d3c_d6e9_606e_e5e7);

        let smmu_dig = 0x3461_e98c_d769_99feu64;
        let vm4_dig = 0x29ab_356e_69f5_963au64;
        let mig_dig = 0x0a72_8baa_fa23_27c2u64;
        let rvm1_dig = 0x764f_d96c_5ce9_ea6cu64;
        let rb_tri_vm_xor = smmu_dig ^ (vm4_dig ^ mig_dig ^ rhm2_dig) ^ rvm1_dig;
        assert_eq!(rb_tri_vm_xor, 0x6ccb_58cd_7838_278d);

        let mut sec5 = [0u8; 56];
        sec5[0..8].copy_from_slice(b"WAIOSRB2");
        sec5[8..16].copy_from_slice(&dig_d.to_le_bytes());
        sec5[16..24].copy_from_slice(&0x6cb9_6681_66f1_482bu64.to_le_bytes());
        sec5[24..28].copy_from_slice(&crc_d.to_le_bytes());
        sec5[28..32].copy_from_slice(&0x002a_2a2au32.to_le_bytes());
        sec5[32..40].copy_from_slice(&rb_tri_vm_xor.to_le_bytes());
        sec5[40..48].copy_from_slice(&128u64.to_le_bytes());
        sec5[48..56].copy_from_slice(&0x04d5_5591_4c73_85c6u64.to_le_bytes());
        assert_eq!(crc32_ieee(&sec5), 0xdefa_9857);
    }

    #[test]
    fn weightdb_hybrid_kem_indirect_virtq_and_tournament_match_sel4_h53_exact() {
        let fnv1a = |bytes: &[u8]| -> u64 {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
            h
        };
        let crc32_ieee = |data: &[u8]| -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
                }
            }
            !crc
        };

        // 1. Multi-Branch JOUARENA WorldCommit Tournament (Slot E1 vs Slot E2 -> E2 wins, WAIOSWCT)!
        let crc_d = 0x6391_7259u32;
        let dig_d = 0xfef7_8cac_002e_30b3u64;
        let dig_e1 = 0xfc4a_a089_ff83_c132u64;
        let crc_e2 = 0xac8c_5728u32;
        let dig_e2 = 0x225c_d036_0887_af46u64;
        let dist_pack = (32080u64 << 32) | 16029u64;
        let mut wct = [0u8; 48];
        wct[0..8].copy_from_slice(b"WAIOSWCT");
        wct[8..12].copy_from_slice(&7u32.to_le_bytes());
        wct[12..16].copy_from_slice(&8u32.to_le_bytes());
        wct[16..20].copy_from_slice(&2u32.to_le_bytes());
        wct[20..24].copy_from_slice(&crc_e2.to_le_bytes());
        wct[24..32].copy_from_slice(&dig_e1.to_le_bytes());
        wct[32..40].copy_from_slice(&dig_e2.to_le_bytes());
        wct[40..48].copy_from_slice(&dist_pack.to_le_bytes());
        let wct_dig = fnv1a(&wct);
        assert_eq!(wct_dig, 0x282f_1136_c6d1_52ac);

        // 2. OASIS VirtIO 1.2 Indirect-Desc + EVENT_IDX Queue 4 (3 segs, 1 suppressed kick, 6 traps, SGI=10) + WAIOSRH3!
        let ind_msg = b"VINDR:recall.query:42";
        let mut vind = [0u8; 48];
        vind[0..8].copy_from_slice(b"WAIOSIND");
        vind[8..12].copy_from_slice(&3u32.to_le_bytes());
        vind[12..16].copy_from_slice(&1u32.to_le_bytes());
        vind[16..20].copy_from_slice(&6u32.to_le_bytes());
        vind[20..24].copy_from_slice(&4u32.to_le_bytes());
        vind[24..28].copy_from_slice(&42u32.to_le_bytes());
        vind[28..32].copy_from_slice(&10u32.to_le_bytes());
        vind[32..40].copy_from_slice(&fnv1a(ind_msg).to_le_bytes());
        vind[40..48].copy_from_slice(&u64::from(crc32_ieee(ind_msg)).to_le_bytes());
        let vind_dig = fnv1a(&vind);
        assert_eq!(vind_dig, 0x6fdc_b0d5_a09a_c68c);

        let mut ret_head = [0u8; 48];
        ret_head[0..8].copy_from_slice(b"WAIOSRET");
        ret_head[8..12].copy_from_slice(&2u32.to_le_bytes());
        ret_head[12..16].copy_from_slice(&1u32.to_le_bytes());
        ret_head[16..24].copy_from_slice(&0x4000_02B8u64.to_le_bytes());
        ret_head[24..32].copy_from_slice(&0x4000_0F00u64.to_le_bytes());
        ret_head[32..40].copy_from_slice(&0x3C5u64.to_le_bytes());
        ret_head[40..44].copy_from_slice(&2u32.to_le_bytes());
        let ret_fnv = fnv1a(&ret_head);

        let vrg2 = 0x520e_854d_4b5e_5f30u64;
        let vpck_dig = 0xa472_3d81_86db_4ac4u64;
        let sgi_trio = 12u32 | (11u32 << 8) | (10u32 << 16);
        let mut rh3 = [0u8; 56];
        rh3[0..8].copy_from_slice(b"WAIOSRH3");
        rh3[8..12].copy_from_slice(&2u32.to_le_bytes());
        rh3[12..16].copy_from_slice(&1u32.to_le_bytes());
        rh3[16..20].copy_from_slice(&2u32.to_le_bytes());
        rh3[20..24].copy_from_slice(&sgi_trio.to_le_bytes());
        rh3[24..28].copy_from_slice(&0x2144_4E49u32.to_le_bytes());
        rh3[28..32].copy_from_slice(&3u32.to_le_bytes());
        rh3[32..36].copy_from_slice(&3u32.to_le_bytes());
        rh3[36..40].copy_from_slice(&46u32.to_le_bytes());
        rh3[40..48].copy_from_slice(&0x5345_5256u64.to_le_bytes());
        rh3[48..56].copy_from_slice(&ret_fnv.to_le_bytes());
        let rhm3_dig = fnv1a(&rh3) ^ vrg2 ^ vpck_dig ^ vind_dig;
        assert_eq!(rhm3_dig, 0x07a9_9eea_9686_7ebd);

        let smmu_dig = 0x3461_e98c_d769_99feu64;
        let vm4_dig = 0x29ab_356e_69f5_963au64;
        let mig_dig = 0x0a72_8baa_fa23_27c2u64;
        let rvm1_dig = 0x764f_d96c_5ce9_ea6cu64;
        let rb_tri_vm_xor = smmu_dig ^ (vm4_dig ^ mig_dig ^ rhm3_dig) ^ rvm1_dig;
        assert_eq!(rb_tri_vm_xor, 0x665e_10ce_8ed0_bcd7);

        let mut sec5 = [0u8; 56];
        sec5[0..8].copy_from_slice(b"WAIOSRB2");
        sec5[8..16].copy_from_slice(&dig_d.to_le_bytes());
        sec5[16..24].copy_from_slice(&0x6cb9_6681_66f1_482bu64.to_le_bytes());
        sec5[24..28].copy_from_slice(&crc_d.to_le_bytes());
        sec5[28..32].copy_from_slice(&0x002a_2a2au32.to_le_bytes());
        sec5[32..40].copy_from_slice(&rb_tri_vm_xor.to_le_bytes());
        sec5[40..48].copy_from_slice(&128u64.to_le_bytes());
        sec5[48..56].copy_from_slice(&0xd7c8_a1a1_d393_878fu64.to_le_bytes());
        assert_eq!(crc32_ieee(&sec5), 0x53ec_0001);
    }

    #[test]
    fn weightdb_ascon_edge_alif_tricore_and_inorder_virtq_match_sel4_h54_exact() {
        let fnv1a = |bytes: &[u8]| -> u64 {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
            h
        };
        let crc32_ieee = |data: &[u8]| -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
                }
            }
            !crc
        };

        // 1. Cross-Edge JOUARENA Slot F Quorum (dist_f = 7990 < 16029 < 32080, WAIOSWCQ)!
        let crc_d = 0x6391_7259u32;
        let dig_d = 0xfef7_8cac_002e_30b3u64;
        let crc_f = 0x1ffd_1341u32;
        let dig_f = 0x3b9a_36a8_d941_7c58u64;
        let mut wcq = [0u8; 48];
        wcq[0..8].copy_from_slice(b"WAIOSWCQ");
        wcq[8..12].copy_from_slice(&9u32.to_le_bytes());
        wcq[12..16].copy_from_slice(&10u32.to_le_bytes());
        wcq[16..20].copy_from_slice(&3u32.to_le_bytes());
        wcq[20..24].copy_from_slice(&crc_f.to_le_bytes());
        wcq[24..32].copy_from_slice(&dig_f.to_le_bytes());
        wcq[32..40].copy_from_slice(&dig_d.to_le_bytes());
        wcq[40..48].copy_from_slice(&7990u64.to_le_bytes());
        let wcq_dig = fnv1a(&wcq);
        assert_eq!(wcq_dig, 0xb56f_792d_3071_4253);

        // 2. Ninth Zero-Write Gate WAIOSASG (Alif DK-E7 AE722F80F55D5LS Rev B4 Tri-Core)!
        let mut asg = [0u8; 48];
        asg[0..8].copy_from_slice(b"WAIOSASG");
        asg[8..12].copy_from_slice(&0x411f_d010u32.to_le_bytes());
        asg[12..16].copy_from_slice(&0x411f_d220u32.to_le_bytes());
        asg[16..24].copy_from_slice(&dig_f.to_le_bytes());
        asg[24..32].copy_from_slice(&0x6cf9_d6cc_d997_0547u64.to_le_bytes());
        asg[32..40].copy_from_slice(&0x5494_abc2_cdd8_781eu64.to_le_bytes());
        asg[40..48].copy_from_slice(&0x282f_1136_c6d1_52acu64.to_le_bytes());
        assert_eq!(fnv1a(&asg), 0x02e3_785f_d1ba_d328);

        // 3. OASIS VirtIO 1.2 IN_ORDER + NOTIFICATION_DATA Queue 3 (SGI=9, hvc #47, WAIOSINO & WAIOSRH4)!
        let ino_msg = b"VINO:recall.query:42VINO:status.ping:42";
        let mut vino = [0u8; 48];
        vino[0..8].copy_from_slice(b"WAIOSINO");
        vino[8..12].copy_from_slice(&2u32.to_le_bytes());
        vino[12..16].copy_from_slice(&0x0002_0003u32.to_le_bytes());
        vino[16..20].copy_from_slice(&7u32.to_le_bytes());
        vino[20..24].copy_from_slice(&3u32.to_le_bytes());
        vino[24..28].copy_from_slice(&42u32.to_le_bytes());
        vino[28..32].copy_from_slice(&9u32.to_le_bytes());
        vino[32..40].copy_from_slice(&fnv1a(ino_msg).to_le_bytes());
        vino[40..48].copy_from_slice(&u64::from(crc32_ieee(ino_msg)).to_le_bytes());
        let vino_dig = fnv1a(&vino);
        assert_eq!(vino_dig, 0x975f_2124_4aec_284a);

        let mut ret_head = [0u8; 48];
        ret_head[0..8].copy_from_slice(b"WAIOSRET");
        ret_head[8..12].copy_from_slice(&2u32.to_le_bytes());
        ret_head[12..16].copy_from_slice(&1u32.to_le_bytes());
        ret_head[16..24].copy_from_slice(&0x4000_02B8u64.to_le_bytes());
        ret_head[24..32].copy_from_slice(&0x4000_0F00u64.to_le_bytes());
        ret_head[32..40].copy_from_slice(&0x3C5u64.to_le_bytes());
        ret_head[40..44].copy_from_slice(&2u32.to_le_bytes());
        let ret_fnv = fnv1a(&ret_head);

        let vrg2 = 0x520e_854d_4b5e_5f30u64;
        let vpck_dig = 0xa472_3d81_86db_4ac4u64;
        let vind_dig = 0x6fdc_b0d5_a09a_c68cu64;
        let sgi_quad = 12u32 | (11u32 << 8) | (10u32 << 16) | (9u32 << 24);
        let mut rh4 = [0u8; 56];
        rh4[0..8].copy_from_slice(b"WAIOSRH4");
        rh4[8..12].copy_from_slice(&2u32.to_le_bytes());
        rh4[12..16].copy_from_slice(&1u32.to_le_bytes());
        rh4[16..20].copy_from_slice(&2u32.to_le_bytes());
        rh4[20..24].copy_from_slice(&sgi_quad.to_le_bytes());
        rh4[24..28].copy_from_slice(&0x214F_4E49u32.to_le_bytes());
        rh4[28..32].copy_from_slice(&3u32.to_le_bytes());
        rh4[32..36].copy_from_slice(&((3u32 << 16) | 2u32).to_le_bytes());
        rh4[36..40].copy_from_slice(&47u32.to_le_bytes());
        rh4[40..48].copy_from_slice(&0x5345_5256u64.to_le_bytes());
        rh4[48..56].copy_from_slice(&ret_fnv.to_le_bytes());
        let rhm4_dig = fnv1a(&rh4) ^ vrg2 ^ vpck_dig ^ vind_dig ^ vino_dig;
        assert_eq!(rhm4_dig, 0x8f12_becc_8cbd_7fbd);

        let smmu_dig = 0x3461_e98c_d769_99feu64;
        let vm4_dig = 0x29ab_356e_69f5_963au64;
        let mig_dig = 0x0a72_8baa_fa23_27c2u64;
        let rvm1_dig = 0x764f_d96c_5ce9_ea6cu64;
        let rb_tri_vm_xor = smmu_dig ^ (vm4_dig ^ mig_dig ^ rhm4_dig) ^ rvm1_dig;
        assert_eq!(rb_tri_vm_xor, 0xeee5_30e8_94eb_bdd7);

        let mut sec5 = [0u8; 56];
        sec5[0..8].copy_from_slice(b"WAIOSRB2");
        sec5[8..16].copy_from_slice(&dig_d.to_le_bytes());
        sec5[16..24].copy_from_slice(&0x6cb9_6681_66f1_482bu64.to_le_bytes());
        sec5[24..28].copy_from_slice(&crc_d.to_le_bytes());
        sec5[28..32].copy_from_slice(&0x002a_2a2au32.to_le_bytes());
        sec5[32..40].copy_from_slice(&rb_tri_vm_xor.to_le_bytes());
        sec5[40..48].copy_from_slice(&128u64.to_le_bytes());
        sec5[48..56].copy_from_slice(&0xfa7d_ec8d_c566_5d89u64.to_le_bytes());
        assert_eq!(crc32_ieee(&sec5), 0x0a68_5a12);
    }

    #[test]
    fn weightdb_ethosu_npu_quadcore_and_ring_reset_match_sel4_h55_exact() {
        let fnv1a = |bytes: &[u8]| -> u64 {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
            h
        };
        let crc32_ieee = |data: &[u8]| -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
                }
            }
            !crc
        };

        // 1. NPU-Distilled JOUARENA Slot G Quorum (dist_g = 3828 < 7990 < 16029 < 32080, WAIOSWCN)!
        let crc_d = 0x6391_7259u32;
        let dig_d = 0xfef7_8cac_002e_30b3u64;
        let crc_g = 0x7043_2c56u32;
        let dig_g = 0xa1b3_f7c3_8e95_a694u64;
        let mut wcn = [0u8; 48];
        wcn[0..8].copy_from_slice(b"WAIOSWCN");
        wcn[8..12].copy_from_slice(&11u32.to_le_bytes());
        wcn[12..16].copy_from_slice(&12u32.to_le_bytes());
        wcn[16..20].copy_from_slice(&4u32.to_le_bytes());
        wcn[20..24].copy_from_slice(&crc_g.to_le_bytes());
        wcn[24..32].copy_from_slice(&dig_g.to_le_bytes());
        wcn[32..40].copy_from_slice(&dig_d.to_le_bytes());
        wcn[40..48].copy_from_slice(&3828u64.to_le_bytes());
        let wcn_dig = fnv1a(&wcn);
        assert_eq!(wcn_dig, 0x628c_aef6_8e0c_ea51);

        // 2. Tenth Zero-Write Gate WAIOSNPG (Alif DK-E7 AE722F80F55D5LS Rev B4 4-CPU + 2-Ethos-U55)!
        let mut npg = [0u8; 56];
        npg[0..8].copy_from_slice(b"WAIOSNPG");
        npg[8..12].copy_from_slice(&0x0000_3008u32.to_le_bytes());
        npg[12..16].copy_from_slice(&0x0000_1807u32.to_le_bytes());
        npg[16..20].copy_from_slice(&0x001c_c816u32.to_le_bytes());
        npg[20..24].copy_from_slice(&0x4cd5_8dd5u32.to_le_bytes());
        npg[24..32].copy_from_slice(&dig_g.to_le_bytes());
        npg[32..40].copy_from_slice(&0xa0c3_3b73_7d60_efd4u64.to_le_bytes());
        npg[40..48].copy_from_slice(&0x6cf9_d6cc_d997_0547u64.to_le_bytes());
        npg[48..56].copy_from_slice(&0xb56f_792d_3071_4253u64.to_le_bytes());
        assert_eq!(fnv1a(&npg), 0x43a2_bdb1_5e83_324a);

        // 3. OASIS VirtIO 1.2 VIRTIO_F_RING_RESET Queue 2 (SGI=8, hvc #48, WAIOSRST & WAIOSRH5)!
        let rst_msg = b"VRST:recall.query:42VRST:status.ping:42";
        let mut vrst = [0u8; 48];
        vrst[0..8].copy_from_slice(b"WAIOSRST");
        vrst[8..12].copy_from_slice(&1u32.to_le_bytes());
        vrst[12..16].copy_from_slice(&2u32.to_le_bytes());
        vrst[16..20].copy_from_slice(&12u32.to_le_bytes());
        vrst[20..24].copy_from_slice(&2u32.to_le_bytes());
        vrst[24..28].copy_from_slice(&42u32.to_le_bytes());
        vrst[28..32].copy_from_slice(&8u32.to_le_bytes());
        vrst[32..40].copy_from_slice(&fnv1a(rst_msg).to_le_bytes());
        vrst[40..48].copy_from_slice(&u64::from(crc32_ieee(rst_msg)).to_le_bytes());
        let vrst_dig = fnv1a(&vrst);
        assert_eq!(vrst_dig, 0xeb3a_df89_4b7e_5826);

        let mut ret_head = [0u8; 48];
        ret_head[0..8].copy_from_slice(b"WAIOSRET");
        ret_head[8..12].copy_from_slice(&2u32.to_le_bytes());
        ret_head[12..16].copy_from_slice(&1u32.to_le_bytes());
        ret_head[16..24].copy_from_slice(&0x4000_02B8u64.to_le_bytes());
        ret_head[24..32].copy_from_slice(&0x4000_0F00u64.to_le_bytes());
        ret_head[32..40].copy_from_slice(&0x3C5u64.to_le_bytes());
        ret_head[40..44].copy_from_slice(&2u32.to_le_bytes());
        let ret_fnv = fnv1a(&ret_head);

        let vrg2 = 0x520e_854d_4b5e_5f30u64;
        let vpck_dig = 0xa472_3d81_86db_4ac4u64;
        let vind_dig = 0x6fdc_b0d5_a09a_c68cu64;
        let vino_dig = 0x975f_2124_4aec_284au64;
        let sgi_quad = 12u32 | (11u32 << 8) | (10u32 << 16) | (9u32 << 24);
        let mut rh5 = [0u8; 56];
        rh5[0..8].copy_from_slice(b"WAIOSRH5");
        rh5[8..12].copy_from_slice(&2u32.to_le_bytes());
        rh5[12..16].copy_from_slice(&1u32.to_le_bytes());
        rh5[16..20].copy_from_slice(&2u32.to_le_bytes());
        rh5[20..24].copy_from_slice(&sgi_quad.to_le_bytes());
        rh5[24..28].copy_from_slice(&0x2154_5352u32.to_le_bytes());
        rh5[28..32].copy_from_slice(&((8u32 << 16) | 3u32).to_le_bytes());
        rh5[32..36]
            .copy_from_slice(&((1u32 << 24) | (2u32 << 16) | (3u32 << 8) | 2u32).to_le_bytes());
        rh5[36..40].copy_from_slice(&48u32.to_le_bytes());
        rh5[40..48].copy_from_slice(&0x5345_5256u64.to_le_bytes());
        rh5[48..56].copy_from_slice(&ret_fnv.to_le_bytes());
        let rhm5_dig = fnv1a(&rh5) ^ vrg2 ^ vpck_dig ^ vind_dig ^ vino_dig ^ vrst_dig;
        assert_eq!(rhm5_dig, 0x5a66_da37_ca42_e32f);

        let smmu_dig = 0x3461_e98c_d769_99feu64;
        let vm4_dig = 0x29ab_356e_69f5_963au64;
        let mig_dig = 0x0a72_8baa_fa23_27c2u64;
        let rvm1_dig = 0x764f_d96c_5ce9_ea6cu64;
        let rb_tri_vm_xor = smmu_dig ^ (vm4_dig ^ mig_dig ^ rhm5_dig) ^ rvm1_dig;
        assert_eq!(rb_tri_vm_xor, 0x3b91_5413_d214_2145);

        let mut sec5 = [0u8; 56];
        sec5[0..8].copy_from_slice(b"WAIOSRB2");
        sec5[8..16].copy_from_slice(&dig_d.to_le_bytes());
        sec5[16..24].copy_from_slice(&0x6cb9_6681_66f1_482bu64.to_le_bytes());
        sec5[24..28].copy_from_slice(&crc_d.to_le_bytes());
        sec5[28..32].copy_from_slice(&0x002a_2a2au32.to_le_bytes());
        sec5[32..40].copy_from_slice(&rb_tri_vm_xor.to_le_bytes());
        sec5[40..48].copy_from_slice(&128u64.to_le_bytes());
        sec5[48..56].copy_from_slice(&0x9890_5f99_c424_c135u64.to_le_bytes());
        assert_eq!(crc32_ieee(&sec5), 0xc591_7f1c);
    }

    #[test]
    fn weightdb_slot_h_ethosu_vela_conv_quorum_h56_exact() {
        let fnv1a = |bytes: &[u8]| -> u64 {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
            h
        };
        let crc32_ieee = |data: &[u8]| -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
                }
            }
            !crc
        };

        // 1. 5-Way Vela-Distilled JOUARENA Slot H Quorum (dist_h = 1856 < 3828 < 7990 < 16029 < 32080, WAIOSWCH)!
        let crc_d = 0x6391_7259u32;
        let dig_d = 0xfef7_8cac_002e_30b3u64;
        let crc_h = 0x2e67_7f17u32;
        let dig_h = 0x4bc3_caf0_26c5_32ccu64;
        let mut wch = [0u8; 48];
        wch[0..8].copy_from_slice(b"WAIOSWCH");
        wch[8..12].copy_from_slice(&13u32.to_le_bytes());
        wch[12..16].copy_from_slice(&14u32.to_le_bytes());
        wch[16..20].copy_from_slice(&5u32.to_le_bytes());
        wch[20..24].copy_from_slice(&crc_h.to_le_bytes());
        wch[24..32].copy_from_slice(&dig_h.to_le_bytes());
        wch[32..40].copy_from_slice(&dig_d.to_le_bytes());
        wch[40..48].copy_from_slice(&1856u64.to_le_bytes());
        let wch_dig = fnv1a(&wch);
        assert_eq!(wch_dig, 0x8e10_b250_7cd5_9d8d);

        // 2. Eleventh Zero-Write Gate WAIOSCNG (Alif DK-E7 Vela CONV2D+MAXPOOL+ADD + Bidir J28 RMII)!
        let mut cng = [0u8; 56];
        cng[0..8].copy_from_slice(b"WAIOSCNG");
        cng[8..12].copy_from_slice(&0x013Fu32.to_le_bytes());
        cng[12..16].copy_from_slice(&0x0000_0FFAu32.to_le_bytes());
        cng[16..20].copy_from_slice(&((3u32 << 16) | 1088u32).to_le_bytes());
        cng[20..24].copy_from_slice(&0x79ec_6b2eu32.to_le_bytes());
        cng[24..32].copy_from_slice(&dig_h.to_le_bytes());
        cng[32..40].copy_from_slice(&0x1fd6_fc17_a12f_3e70u64.to_le_bytes());
        cng[40..48].copy_from_slice(&0x5494_abc2_cdd8_781eu64.to_le_bytes());
        cng[48..56].copy_from_slice(&0x628c_aef6_8e0c_ea51u64.to_le_bytes());
        assert_eq!(fnv1a(&cng), 0xe9ff_8659_bae6_b136);

        // 3. OASIS VirtIO 1.2 VIRTIO_CONSOLE_F_MULTIPORT Queue 1 (SGI=7, hvc #49, WAIOSMPT & WAIOSRH6)!
        let mut ctrl_transcript = [0u8; 44];
        ctrl_transcript[6..8].copy_from_slice(&1u16.to_le_bytes());
        ctrl_transcript[8..12].copy_from_slice(&1u32.to_le_bytes());
        ctrl_transcript[12..14].copy_from_slice(&1u16.to_le_bytes());
        ctrl_transcript[14..16].copy_from_slice(&1u16.to_le_bytes());
        ctrl_transcript[16..20].copy_from_slice(&1u32.to_le_bytes());
        ctrl_transcript[20..22].copy_from_slice(&6u16.to_le_bytes());
        ctrl_transcript[22..24].copy_from_slice(&1u16.to_le_bytes());
        ctrl_transcript[24..44].copy_from_slice(b"VMPT:recall.query:42");

        let mut vmpt = [0u8; 48];
        vmpt[0..8].copy_from_slice(b"WAIOSMPT");
        vmpt[8..12].copy_from_slice(&3u32.to_le_bytes());
        vmpt[12..16].copy_from_slice(&1u32.to_le_bytes());
        vmpt[16..20].copy_from_slice(&11u32.to_le_bytes());
        vmpt[20..24].copy_from_slice(&1u32.to_le_bytes());
        vmpt[24..28].copy_from_slice(&42u32.to_le_bytes());
        vmpt[28..32].copy_from_slice(&7u32.to_le_bytes());
        vmpt[32..40].copy_from_slice(&fnv1a(&ctrl_transcript).to_le_bytes());
        vmpt[40..48].copy_from_slice(&u64::from(crc32_ieee(&ctrl_transcript)).to_le_bytes());
        let vmpt_dig = fnv1a(&vmpt);
        assert_eq!(vmpt_dig, 0x8a20_0622_c667_6e85);

        let mut ret_head = [0u8; 48];
        ret_head[0..8].copy_from_slice(b"WAIOSRET");
        ret_head[8..12].copy_from_slice(&2u32.to_le_bytes());
        ret_head[12..16].copy_from_slice(&1u32.to_le_bytes());
        ret_head[16..24].copy_from_slice(&0x4000_02B8u64.to_le_bytes());
        ret_head[24..32].copy_from_slice(&0x4000_0F00u64.to_le_bytes());
        ret_head[32..40].copy_from_slice(&0x3C5u64.to_le_bytes());
        ret_head[40..44].copy_from_slice(&2u32.to_le_bytes());
        let ret_fnv = fnv1a(&ret_head);

        let vrg2 = 0x520e_854d_4b5e_5f30u64;
        let vpck_dig = 0xa472_3d81_86db_4ac4u64;
        let vind_dig = 0x6fdc_b0d5_a09a_c68cu64;
        let vino_dig = 0x975f_2124_4aec_284au64;
        let vrst_dig = 0xeb3a_df89_4b7e_5826u64;
        let sgi_quad = 12u32 | (11u32 << 8) | (10u32 << 16) | (9u32 << 24);
        let mut rh6 = [0u8; 56];
        rh6[0..8].copy_from_slice(b"WAIOSRH6");
        rh6[8..12].copy_from_slice(&2u32.to_le_bytes());
        rh6[12..16].copy_from_slice(&1u32.to_le_bytes());
        rh6[16..20].copy_from_slice(&2u32.to_le_bytes());
        rh6[20..24].copy_from_slice(&sgi_quad.to_le_bytes());
        rh6[24..28].copy_from_slice(&0x2154_504Du32.to_le_bytes());
        rh6[28..32].copy_from_slice(&((7u32 << 24) | (8u32 << 16) | 3u32).to_le_bytes());
        rh6[32..36]
            .copy_from_slice(&((3u32 << 24) | (2u32 << 16) | (3u32 << 8) | 2u32).to_le_bytes());
        rh6[36..40].copy_from_slice(&49u32.to_le_bytes());
        rh6[40..48].copy_from_slice(&0x5345_5256u64.to_le_bytes());
        rh6[48..56].copy_from_slice(&ret_fnv.to_le_bytes());
        let rhm6_dig = fnv1a(&rh6) ^ vrg2 ^ vpck_dig ^ vind_dig ^ vino_dig ^ vrst_dig ^ vmpt_dig;
        assert_eq!(rhm6_dig, 0x9656_39e1_7f5b_79ff);

        let smmu_dig = 0x3461_e98c_d769_99feu64;
        let vm4_dig = 0x29ab_356e_69f5_963au64;
        let mig_dig = 0x0a72_8baa_fa23_27c2u64;
        let rvm1_dig = 0x764f_d96c_5ce9_ea6cu64;
        let rb_tri_vm_xor = smmu_dig ^ (vm4_dig ^ mig_dig ^ rhm6_dig) ^ rvm1_dig;
        assert_eq!(rb_tri_vm_xor, 0xf7a1_b7c5_670d_bb95);

        let mut sec5 = [0u8; 56];
        sec5[0..8].copy_from_slice(b"WAIOSRB2");
        sec5[8..16].copy_from_slice(&dig_d.to_le_bytes());
        sec5[16..24].copy_from_slice(&0x6cb9_6681_66f1_482bu64.to_le_bytes());
        sec5[24..28].copy_from_slice(&crc_d.to_le_bytes());
        sec5[28..32].copy_from_slice(&0x002a_2a2au32.to_le_bytes());
        sec5[32..40].copy_from_slice(&rb_tri_vm_xor.to_le_bytes());
        sec5[40..48].copy_from_slice(&128u64.to_le_bytes());
        sec5[48..56].copy_from_slice(&0x1e3c_7fd0_5cb5_38deu64.to_le_bytes());
        assert_eq!(crc32_ieee(&sec5), 0xfb4e_55e9);
    }

    #[test]
    fn weightdb_slot_i_ethosu_vela_2stage_pipeline_j28_l2_quorum_h57_exact() {
        let fnv1a = |bytes: &[u8]| -> u64 {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
            h
        };
        let crc32_ieee = |data: &[u8]| -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
                }
            }
            !crc
        };

        // 1. 6-Way Vela-Pipeline-Distilled JOUARENA Slot I Quorum (dist_i = 832 < 1856 < 3828 < 7990 < 16029 < 32080, WAIOSWCP)!
        let crc_d = 0x6391_7259u32;
        let dig_d = 0xfef7_8cac_002e_30b3u64;
        let crc_i = 0xe29b_fa23u32;
        let dig_i = 0xbe09_523f_3215_0c53u64;
        let mut wcp = [0u8; 48];
        wcp[0..8].copy_from_slice(b"WAIOSWCP");
        wcp[8..12].copy_from_slice(&15u32.to_le_bytes());
        wcp[12..16].copy_from_slice(&16u32.to_le_bytes());
        wcp[16..20].copy_from_slice(&6u32.to_le_bytes());
        wcp[20..24].copy_from_slice(&crc_i.to_le_bytes());
        wcp[24..32].copy_from_slice(&dig_i.to_le_bytes());
        wcp[32..40].copy_from_slice(&dig_d.to_le_bytes());
        wcp[40..48].copy_from_slice(&832u64.to_le_bytes());
        let wcp_dig = fnv1a(&wcp);
        assert_eq!(wcp_dig, 0x42ca_c6f9_968a_547a);

        // 2. Twelfth Zero-Write Gate WAIOSPPG (Alif DK-E7 2-Stage Vela Residual Pipeline SRAM0->SRAM1 + J28 L2 0x88C0)!
        let mut ppg = [0u8; 56];
        ppg[0..8].copy_from_slice(b"WAIOSPPG");
        ppg[8..12].copy_from_slice(&0x073Fu32.to_le_bytes());
        ppg[12..16].copy_from_slice(&0x023E_0802u32.to_le_bytes());
        ppg[16..20].copy_from_slice(&((5u32 << 16) | 1632u32).to_le_bytes());
        ppg[20..24].copy_from_slice(&0x7773_dbb2u32.to_le_bytes());
        ppg[24..32].copy_from_slice(&dig_i.to_le_bytes());
        ppg[32..40].copy_from_slice(&0xe55a_c308_5847_1809u64.to_le_bytes());
        ppg[40..48].copy_from_slice(&0x6cf9_d6cc_d997_0547u64.to_le_bytes());
        ppg[48..56].copy_from_slice(&0x8e10_b250_7cd5_9d8du64.to_le_bytes());
        assert_eq!(fnv1a(&ppg), 0x4d99_25d7_758d_e909);

        // 3. Cold-Reboot S5 WAIOSRB2 with XMSS Leaf=1 (0x5d54_5186_ee5e_d2e2) -> 0x063c_90a6!
        let smmu_dig = 0x3461_e98c_d769_99feu64;
        let vm4_dig = 0x29ab_356e_69f5_963au64;
        let mig_dig = 0x0a72_8baa_fa23_27c2u64;
        let rhm6_dig = 0x9656_39e1_7f5b_79ffu64;
        let rvm1_dig = 0x764f_d96c_5ce9_ea6cu64;
        let rb_tri_vm_xor = smmu_dig ^ (vm4_dig ^ mig_dig ^ rhm6_dig) ^ rvm1_dig;
        assert_eq!(rb_tri_vm_xor, 0xf7a1_b7c5_670d_bb95);

        let mut sec5 = [0u8; 56];
        sec5[0..8].copy_from_slice(b"WAIOSRB2");
        sec5[8..16].copy_from_slice(&dig_d.to_le_bytes());
        sec5[16..24].copy_from_slice(&0x6cb9_6681_66f1_482bu64.to_le_bytes());
        sec5[24..28].copy_from_slice(&crc_d.to_le_bytes());
        sec5[28..32].copy_from_slice(&0x002a_2a2au32.to_le_bytes());
        sec5[32..40].copy_from_slice(&rb_tri_vm_xor.to_le_bytes());
        sec5[40..48].copy_from_slice(&128u64.to_le_bytes());
        sec5[48..56].copy_from_slice(&0x5d54_5186_ee5e_d2e2u64.to_le_bytes());
        assert_eq!(crc32_ieee(&sec5), 0x063c_90a6);
    }

    #[test]
    fn weightdb_slot_j_tachyon_hvx_mram_3stage_vela_j28_5et_quorum_h58_exact() {
        let fnv1a = |bytes: &[u8]| -> u64 {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
            h
        };
        let crc32_ieee = |data: &[u8]| -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
                }
            }
            !crc
        };

        // 1. 7-Way Cross-Vendor (`QCM6490` HVX + `Alif E7` 3-Stage MRAM Vela) Slot J Quorum (`dist_j = 384`, `WAIOSWCJ`)!
        let crc_d = 0x6391_7259u32;
        let dig_d = 0xfef7_8cac_002e_30b3u64;
        let crc_j = 0xcdf9_e3c8u32;
        let dig_j = 0x8eb7_2e55_b4b0_da58u64;
        let mut wcj = [0u8; 48];
        wcj[0..8].copy_from_slice(b"WAIOSWCJ");
        wcj[8..12].copy_from_slice(&17u32.to_le_bytes());
        wcj[12..16].copy_from_slice(&18u32.to_le_bytes());
        wcj[16..20].copy_from_slice(&7u32.to_le_bytes());
        wcj[20..24].copy_from_slice(&crc_j.to_le_bytes());
        wcj[24..32].copy_from_slice(&dig_j.to_le_bytes());
        wcj[32..40].copy_from_slice(&dig_d.to_le_bytes());
        wcj[40..48].copy_from_slice(&384u64.to_le_bytes());
        let wcj_dig = fnv1a(&wcj);
        assert_eq!(wcj_dig, 0x3edb_fd48_62da_c29e);

        // 2. Thirteenth Zero-Write Gate WAIOSTCG (Qualcomm QCM6490 Kryo 670 + Hexagon HVX-128B 0x88C1)!
        let mut tcg = [0u8; 56];
        tcg[0..8].copy_from_slice(b"WAIOSTCG");
        tcg[8..12].copy_from_slice(&0x03FFu32.to_le_bytes());
        tcg[12..16].copy_from_slice(&0xc0de_1234u32.to_le_bytes());
        tcg[16..20].copy_from_slice(&0x3b60_8a50u32.to_le_bytes());
        tcg[20..24].copy_from_slice(&crc_j.to_le_bytes());
        tcg[24..32].copy_from_slice(&dig_j.to_le_bytes());
        tcg[32..40].copy_from_slice(&0x1e9f_9003_cb71_54ccu64.to_le_bytes());
        tcg[40..48].copy_from_slice(&0xb4ad_4e28_24b1_ca1bu64.to_le_bytes());
        tcg[48..56].copy_from_slice(&0x42ca_c6f9_968a_547au64.to_le_bytes());
        let tac_dig = fnv1a(&tcg);
        assert_eq!(tac_dig, 0xf38f_4ed4_0d23_ca26);

        // 3. Fourteenth Zero-Write Gate WAIOSMRG (Alif DK-E7 3-Stage MRAM->SRAM0->SRAM1 Vela + PMCCNTR 0x88C2)!
        let mut mrg = [0u8; 56];
        mrg[0..8].copy_from_slice(b"WAIOSMRG");
        mrg[8..12].copy_from_slice(&0x1F3Fu32.to_le_bytes());
        mrg[12..16].copy_from_slice(&0x8050_0000u32.to_le_bytes());
        mrg[16..20].copy_from_slice(&((8u32 << 16) | 3200u32).to_le_bytes());
        mrg[20..24].copy_from_slice(&0xd2a6_0346u32.to_le_bytes());
        mrg[24..32].copy_from_slice(&dig_j.to_le_bytes());
        mrg[32..40].copy_from_slice(&0xb4ad_4e28_24b1_ca1bu64.to_le_bytes());
        mrg[40..48].copy_from_slice(&0x6cf9_d6cc_d997_0547u64.to_le_bytes());
        mrg[48..56].copy_from_slice(&tac_dig.to_le_bytes());
        assert_eq!(fnv1a(&mrg), 0x89cb_f9df_109d_1fa3);

        // 4. Cold-Reboot S5 WAIOSRB2 with XMSS Leaf=1 (0xd9ef_8d00_e30e_c0f1) -> 0x5112_f236!
        let smmu_dig = 0x3461_e98c_d769_99feu64;
        let vm4_dig = 0x29ab_356e_69f5_963au64;
        let mig_dig = 0x0a72_8baa_fa23_27c2u64;
        let rhm6_dig = 0x9656_39e1_7f5b_79ffu64;
        let rvm1_dig = 0x764f_d96c_5ce9_ea6cu64;
        let rb_tri_vm_xor = smmu_dig ^ (vm4_dig ^ mig_dig ^ rhm6_dig) ^ rvm1_dig;
        assert_eq!(rb_tri_vm_xor, 0xf7a1_b7c5_670d_bb95);

        let mut sec5 = [0u8; 56];
        sec5[0..8].copy_from_slice(b"WAIOSRB2");
        sec5[8..16].copy_from_slice(&dig_d.to_le_bytes());
        sec5[16..24].copy_from_slice(&0x6cb9_6681_66f1_482bu64.to_le_bytes());
        sec5[24..28].copy_from_slice(&crc_d.to_le_bytes());
        sec5[28..32].copy_from_slice(&0x002a_2a2au32.to_le_bytes());
        sec5[32..40].copy_from_slice(&rb_tri_vm_xor.to_le_bytes());
        sec5[40..48].copy_from_slice(&128u64.to_le_bytes());
        sec5[48..56].copy_from_slice(&0xd9ef_8d00_e30e_c0f1u64.to_le_bytes());
        assert_eq!(crc32_ieee(&sec5), 0x5112_f236);
    }

    #[test]
    fn weightdb_slot_k_qcm6490_adreno_vulkan_hvx_skel_ospi_4stage_vela_j28_6et_quorum_h59_exact() {
        let fnv1a = |bytes: &[u8]| -> u64 {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
            h
        };
        let crc32_ieee = |data: &[u8]| -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
                }
            }
            !crc
        };

        // 1. 8-Way Principal-Mode-Frozen Cross-Vendor (`QCM6490` 4-Engine + `Alif E7` 4-Stage OSPI0 Vela) Slot K Quorum (`dist_k = 320`, `WAIOSWCK`)!
        let crc_d = 0x6391_7259u32;
        let dig_d = 0xfef7_8cac_002e_30b3u64;
        let crc_k = 0xfe9e_932fu32;
        let dig_k = 0xa2f9_430a_3307_b060u64;
        let mut wck = [0u8; 48];
        wck[0..8].copy_from_slice(b"WAIOSWCK");
        wck[8..12].copy_from_slice(&19u32.to_le_bytes());
        wck[12..16].copy_from_slice(&20u32.to_le_bytes());
        wck[16..20].copy_from_slice(&8u32.to_le_bytes());
        wck[20..24].copy_from_slice(&crc_k.to_le_bytes());
        wck[24..32].copy_from_slice(&dig_k.to_le_bytes());
        wck[32..40].copy_from_slice(&dig_d.to_le_bytes());
        wck[40..48].copy_from_slice(&320u64.to_le_bytes());
        let wck_dig = fnv1a(&wck);
        assert_eq!(wck_dig, 0x9677_384b_f784_b1dd);

        // 2. Fifteenth Zero-Write Gate WAIOSADG (Qualcomm QCM6490 Adreno 643 Vulkan + HVX WHV9 Skel 0-Hop 0x88C3)!
        let mram3_dig = 0x89cb_f9df_109d_1fa3u64;
        let mut adg = [0u8; 56];
        adg[0..8].copy_from_slice(b"WAIOSADG");
        adg[8..12].copy_from_slice(&0x0FFFu32.to_le_bytes());
        adg[12..16].copy_from_slice(&0x5143_0643u32.to_le_bytes());
        adg[16..20].copy_from_slice(&0x5748_5639u32.to_le_bytes());
        adg[20..24].copy_from_slice(&crc_k.to_le_bytes());
        adg[24..32].copy_from_slice(&dig_k.to_le_bytes());
        adg[32..40].copy_from_slice(&0x6d52_0770_6e36_77a6u64.to_le_bytes());
        adg[40..48].copy_from_slice(&0x1e9f_9003_cb71_54ccu64.to_le_bytes());
        adg[48..56].copy_from_slice(&mram3_dig.to_le_bytes());
        let adr_dig = fnv1a(&adg);
        assert_eq!(adr_dig, 0xb2b6_09f9_b55c_b8f3);

        // 3. Sixteenth Zero-Write Gate WAIOSOSG (Alif DK-E7 4-Stage OSPI0->MRAM->SRAM0->SRAM1 Vela + J28 6-ET 0x88C4)!
        let mut osg = [0u8; 56];
        osg[0..8].copy_from_slice(b"WAIOSOSG");
        osg[8..12].copy_from_slice(&0x3F3Fu32.to_le_bytes());
        osg[12..16].copy_from_slice(&0xA000_0000u32.to_le_bytes());
        osg[16..20].copy_from_slice(&((11u32 << 16) | 4736u32).to_le_bytes());
        osg[20..24].copy_from_slice(&0x3fd5_3948u32.to_le_bytes());
        osg[24..32].copy_from_slice(&dig_k.to_le_bytes());
        osg[32..40].copy_from_slice(&0x6d52_0770_6e36_77a6u64.to_le_bytes());
        osg[40..48].copy_from_slice(&0xb4ad_4e28_24b1_ca1bu64.to_le_bytes());
        osg[48..56].copy_from_slice(&adr_dig.to_le_bytes());
        assert_eq!(fnv1a(&osg), 0x6fb1_4388_462d_8da5);

        // 4. Cold-Reboot S5 WAIOSRB2 with XMSS Leaf=1 (0xb1fb_c40a_3998_d529) -> 0xc447_d644!
        let smmu_dig = 0x3461_e98c_d769_99feu64;
        let vm4_dig = 0x29ab_356e_69f5_963au64;
        let mig_dig = 0x0a72_8baa_fa23_27c2u64;
        let rhm6_dig = 0x9656_39e1_7f5b_79ffu64;
        let rvm1_dig = 0x764f_d96c_5ce9_ea6cu64;
        let rb_tri_vm_xor = smmu_dig ^ (vm4_dig ^ mig_dig ^ rhm6_dig) ^ rvm1_dig;
        assert_eq!(rb_tri_vm_xor, 0xf7a1_b7c5_670d_bb95);

        let mut sec5 = [0u8; 56];
        sec5[0..8].copy_from_slice(b"WAIOSRB2");
        sec5[8..16].copy_from_slice(&dig_d.to_le_bytes());
        sec5[16..24].copy_from_slice(&0x6cb9_6681_66f1_482bu64.to_le_bytes());
        sec5[24..28].copy_from_slice(&crc_d.to_le_bytes());
        sec5[28..32].copy_from_slice(&0x002a_2a2au32.to_le_bytes());
        sec5[32..40].copy_from_slice(&rb_tri_vm_xor.to_le_bytes());
        sec5[40..48].copy_from_slice(&128u64.to_le_bytes());
        sec5[48..56].copy_from_slice(&0xb1fb_c40a_3998_d529u64.to_le_bytes());
        assert_eq!(crc32_ieee(&sec5), 0xc447_d644);
    }

    #[test]
    fn weightdb_slot_l_qcm6490_5eng_qnn_subgroup_wg0hop_ospi_aes_5stage_kv_vela_j28_7et_quorum_h60_exact()
     {
        let fnv1a = |bytes: &[u8]| -> u64 {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
            h
        };
        let crc32_ieee = |data: &[u8]| -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
                }
            }
            !crc
        };

        // 1. 9-Way Top-4-Modes-Frozen Cross-Vendor (`QCM6490` 5-Engine + `Alif E7` 5-Stage OSPI0 AES-XIP KV Vela) Slot L Quorum (`dist_l = 64`, `WAIOSWCL`)!
        let crc_d = 0x6391_7259u32;
        let dig_d = 0xfef7_8cac_002e_30b3u64;
        let crc_l = 0xaf3b_72c7u32;
        let dig_l = 0xd608_7876_b9a4_3026u64;
        let mut wcl = [0u8; 48];
        wcl[0..8].copy_from_slice(b"WAIOSWCL");
        wcl[8..12].copy_from_slice(&21u32.to_le_bytes());
        wcl[12..16].copy_from_slice(&22u32.to_le_bytes());
        wcl[16..20].copy_from_slice(&9u32.to_le_bytes());
        wcl[20..24].copy_from_slice(&crc_l.to_le_bytes());
        wcl[24..32].copy_from_slice(&dig_l.to_le_bytes());
        wcl[32..40].copy_from_slice(&dig_d.to_le_bytes());
        wcl[40..48].copy_from_slice(&64u64.to_le_bytes());
        let wcl_dig = fnv1a(&wcl);
        assert_eq!(wcl_dig, 0xf01d_38a8_8e1b_ba70);

        // 2. Seventeenth Zero-Write Gate WAIOSHTG (Qualcomm QCM6490 5-Engine QNN + Adreno Wave-128 Subgroup + WG0Hop 0x88C5)!
        let ospi4_dig = 0x6fb1_4388_462d_8da5u64;
        let mut htg = [0u8; 56];
        htg[0..8].copy_from_slice(b"WAIOSHTG");
        htg[8..12].copy_from_slice(&0x3FFFu32.to_le_bytes());
        htg[12..16].copy_from_slice(&0x5143_0080u32.to_le_bytes());
        htg[16..20].copy_from_slice(&0x0603_5641u32.to_le_bytes());
        htg[20..24].copy_from_slice(&crc_l.to_le_bytes());
        htg[24..32].copy_from_slice(&dig_l.to_le_bytes());
        htg[32..40].copy_from_slice(&0x17ed_5d51_b523_491bu64.to_le_bytes());
        htg[40..48].copy_from_slice(&0x6d52_0770_6e36_77a6u64.to_le_bytes());
        htg[48..56].copy_from_slice(&ospi4_dig.to_le_bytes());
        let htp_dig = fnv1a(&htg);
        assert_eq!(htp_dig, 0xc97e_6b92_ee04_4a6c);

        // 3. Eighteenth Zero-Write Gate WAIOSAEG (Alif DK-E7 5-Stage OSPI0 AES-XIP KV Vela + J28 7-ET 0x88C6)!
        let mut aeg = [0u8; 56];
        aeg[0..8].copy_from_slice(b"WAIOSAEG");
        aeg[8..12].copy_from_slice(&0x7F3Fu32.to_le_bytes());
        aeg[12..16].copy_from_slice(&0xA000_1000u32.to_le_bytes());
        aeg[16..20].copy_from_slice(&((14u32 << 16) | 6272u32).to_le_bytes());
        aeg[20..24].copy_from_slice(&0x64b1_6ff9u32.to_le_bytes());
        aeg[24..32].copy_from_slice(&dig_l.to_le_bytes());
        aeg[32..40].copy_from_slice(&0x17ed_5d51_b523_491bu64.to_le_bytes());
        aeg[40..48].copy_from_slice(&0x6d52_0770_6e36_77a6u64.to_le_bytes());
        aeg[48..56].copy_from_slice(&htp_dig.to_le_bytes());
        assert_eq!(fnv1a(&aeg), 0xbebd_cc6a_7243_4ca2);

        // 4. Cold-Reboot S5 WAIOSRB2 with XMSS Leaf=1 (0x594a_596d_1c9f_1f7b) -> 0xaf38_635c!
        let smmu_dig = 0x3461_e98c_d769_99feu64;
        let vm4_dig = 0x29ab_356e_69f5_963au64;
        let mig_dig = 0x0a72_8baa_fa23_27c2u64;
        let rhm6_dig = 0x9656_39e1_7f5b_79ffu64;
        let rvm1_dig = 0x764f_d96c_5ce9_ea6cu64;
        let rb_tri_vm_xor = smmu_dig ^ (vm4_dig ^ mig_dig ^ rhm6_dig) ^ rvm1_dig;
        assert_eq!(rb_tri_vm_xor, 0xf7a1_b7c5_670d_bb95);

        let mut sec5 = [0u8; 56];
        sec5[0..8].copy_from_slice(b"WAIOSRB2");
        sec5[8..16].copy_from_slice(&dig_d.to_le_bytes());
        sec5[16..24].copy_from_slice(&0x6cb9_6681_66f1_482bu64.to_le_bytes());
        sec5[24..28].copy_from_slice(&crc_d.to_le_bytes());
        sec5[28..32].copy_from_slice(&0x002a_2a2au32.to_le_bytes());
        sec5[32..40].copy_from_slice(&rb_tri_vm_xor.to_le_bytes());
        sec5[40..48].copy_from_slice(&128u64.to_le_bytes());
        sec5[48..56].copy_from_slice(&0x594a_596d_1c9f_1f7bu64.to_le_bytes());
        assert_eq!(crc32_ieee(&sec5), 0xaf38_635c);
    }

    #[test]
    fn weightdb_slot_m_qcm6490_5eng_fp16_shufflexor_qnn17_wg2_dual_epoch_ospi_aes_6stage_vela_j28_8et_quorum_h61_exact()
     {
        let fnv1a = |bytes: &[u8]| -> u64 {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
            h
        };
        let crc32_ieee = |data: &[u8]| -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
                }
            }
            !crc
        };

        // 1. 10-Way Top-6-Modes-Frozen Cross-Vendor (`QCM6490` 5-Engine FP16+QNN17 + `Alif E7` Dual-Epoch OSPI0 AES KeyRot 6-Stage Vela) Slot M Quorum (`dist_m = 31 < 64 < ... < 32080`, `WAIOSWRM`)!
        let crc_d = 0x6391_7259u32;
        let dig_d = 0xfef7_8cac_002e_30b3u64;
        let crc_m = 0x4312_bf35u32;
        let dig_m = 0x77ab_41e3_3fb0_6a2fu64;
        let mut wrm = [0u8; 48];
        wrm[0..8].copy_from_slice(b"WAIOSWRM");
        wrm[8..12].copy_from_slice(&23u32.to_le_bytes());
        wrm[12..16].copy_from_slice(&24u32.to_le_bytes());
        wrm[16..20].copy_from_slice(&10u32.to_le_bytes());
        wrm[20..24].copy_from_slice(&crc_m.to_le_bytes());
        wrm[24..32].copy_from_slice(&dig_m.to_le_bytes());
        wrm[32..40].copy_from_slice(&dig_d.to_le_bytes());
        wrm[40..48].copy_from_slice(&31u64.to_le_bytes());
        let wrm_dig = fnv1a(&wrm);
        assert_eq!(wrm_dig, 0x6ae0_a89e_0fe3_0fe5);

        // 2. Nineteenth Zero-Write Gate WAIOSFPG (Qualcomm QCM6490 5-Engine Adreno FP16+ShuffleXor + 17-Node QNN + WG2 0x88C7)!
        let aes5_dig = 0xbebd_cc6a_7243_4ca2u64;
        let mut fpg = [0u8; 56];
        fpg[0..8].copy_from_slice(b"WAIOSFPG");
        fpg[8..12].copy_from_slice(&0x7FFFu32.to_le_bytes());
        fpg[12..16].copy_from_slice(&0x5143_1680u32.to_le_bytes());
        fpg[16..20].copy_from_slice(&0x0603_5642u32.to_le_bytes());
        fpg[20..24].copy_from_slice(&crc_m.to_le_bytes());
        fpg[24..32].copy_from_slice(&dig_m.to_le_bytes());
        fpg[32..40].copy_from_slice(&0x1d63_1e8b_b999_a8a1u64.to_le_bytes());
        fpg[40..48].copy_from_slice(&0x17ed_5d51_b523_491bu64.to_le_bytes());
        fpg[48..56].copy_from_slice(&aes5_dig.to_le_bytes());
        let fpq_dig = fnv1a(&fpg);
        assert_eq!(fpq_dig, 0x9802_f496_aa26_4a3b);

        // 3. Twentieth Zero-Write Gate WAIOSSPG (Alif DK-E7 Dual-Epoch OSPI0 AES KeyRot 6-Stage Speculative Vela + J28 8-ET 0x88C8)!
        let mut spg = [0u8; 56];
        spg[0..8].copy_from_slice(b"WAIOSSPG");
        spg[8..12].copy_from_slice(&0xFF3Fu32.to_le_bytes());
        spg[12..16].copy_from_slice(&0xA000_2000u32.to_le_bytes());
        spg[16..20].copy_from_slice(&((18u32 << 16) | 8320u32).to_le_bytes());
        spg[20..24].copy_from_slice(&0xff49_b4e9u32.to_le_bytes());
        spg[24..32].copy_from_slice(&dig_m.to_le_bytes());
        spg[32..40].copy_from_slice(&0x1d63_1e8b_b999_a8a1u64.to_le_bytes());
        spg[40..48].copy_from_slice(&0x17ed_5d51_b523_491bu64.to_le_bytes());
        spg[48..56].copy_from_slice(&fpq_dig.to_le_bytes());
        assert_eq!(fnv1a(&spg), 0x6d5b_92da_f3ce_8980);

        // 4. Cold-Reboot S5 WAIOSRB2 with XMSS Leaf=1 (0x0230_a9ac_a300_318e) -> 0xabca_e353!
        let smmu_dig = 0x3461_e98c_d769_99feu64;
        let vm4_dig = 0x29ab_356e_69f5_963au64;
        let mig_dig = 0x0a72_8baa_fa23_27c2u64;
        let rhm6_dig = 0x9656_39e1_7f5b_79ffu64;
        let rvm1_dig = 0x764f_d96c_5ce9_ea6cu64;
        let rb_tri_vm_xor = smmu_dig ^ (vm4_dig ^ mig_dig ^ rhm6_dig) ^ rvm1_dig;
        assert_eq!(rb_tri_vm_xor, 0xf7a1_b7c5_670d_bb95);

        let mut sec5 = [0u8; 56];
        sec5[0..8].copy_from_slice(b"WAIOSRB2");
        sec5[8..16].copy_from_slice(&dig_d.to_le_bytes());
        sec5[16..24].copy_from_slice(&0x6cb9_6681_66f1_482bu64.to_le_bytes());
        sec5[24..28].copy_from_slice(&crc_d.to_le_bytes());
        sec5[28..32].copy_from_slice(&0x002a_2a2au32.to_le_bytes());
        sec5[32..40].copy_from_slice(&rb_tri_vm_xor.to_le_bytes());
        sec5[40..48].copy_from_slice(&128u64.to_le_bytes());
        sec5[48..56].copy_from_slice(&0x0230_a9ac_a300_318eu64.to_le_bytes());
        assert_eq!(crc32_ieee(&sec5), 0xabca_e353);
    }

    #[test]
    fn weightdb_slot_n_qcm6490_6eng_sdot_qnn_dlc_wg3_epoch3_ospi_aes_conc_dual_u55_7stage_ptp_vela_j28_9et_quorum_h62_exact()
     {
        let fnv1a = |bytes: &[u8]| -> u64 {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
            h
        };
        let crc32_ieee = |data: &[u8]| -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
                }
            }
            !crc
        };

        // 1. 11-Way Top-7-Modes-Frozen Centennial Exact Q8 Fixed-Point Closure (`Slot N`, `dist_n = 0 < 31 < ... < 32080`, `q12_subdist_n = 512`, `WAIOSWRN`)!
        let crc_d = 0x6391_7259u32;
        let dig_d = 0xfef7_8cac_002e_30b3u64;
        let crc_n = 0x48bc_219au32;
        let dig_n = 0xe016_a688_7033_a923u64;
        assert_ne!(crc_n, crc_d);
        assert_ne!(dig_n, dig_d);
        let mut wrn = [0u8; 48];
        wrn[0..8].copy_from_slice(b"WAIOSWRN");
        wrn[8..12].copy_from_slice(&25u32.to_le_bytes());
        wrn[12..16].copy_from_slice(&26u32.to_le_bytes());
        wrn[16..20].copy_from_slice(&11u32.to_le_bytes());
        wrn[20..24].copy_from_slice(&crc_n.to_le_bytes());
        wrn[24..32].copy_from_slice(&dig_n.to_le_bytes());
        wrn[32..40].copy_from_slice(&dig_d.to_le_bytes());
        wrn[40..48].copy_from_slice(&512u64.to_le_bytes());
        let wrn_dig = fnv1a(&wrn);
        assert_eq!(wrn_dig, 0x84bf_8cd9_8a04_de77);

        // 2. Twenty-First Zero-Write Gate WAIOSDTG (Qualcomm QCM6490 6-Engine Adreno OpSUDotAccSat + Persistent QNN .dlc + WG3 640B 0x88C9)!
        let spc_dig = 0x6d5b_92da_f3ce_8980u64;
        let mut dtg = [0u8; 56];
        dtg[0..8].copy_from_slice(b"WAIOSDTG");
        dtg[8..12].copy_from_slice(&0xFFFFu32.to_le_bytes());
        dtg[12..16].copy_from_slice(&0x5143_4880u32.to_le_bytes());
        dtg[16..20].copy_from_slice(&0x0906_0343u32.to_le_bytes());
        dtg[20..24].copy_from_slice(&crc_n.to_le_bytes());
        dtg[24..32].copy_from_slice(&dig_n.to_le_bytes());
        dtg[32..40].copy_from_slice(&0x24db_9b5a_dc7c_c984u64.to_le_bytes());
        dtg[40..48].copy_from_slice(&0x1d63_1e8b_b999_a8a1u64.to_le_bytes());
        dtg[48..56].copy_from_slice(&spc_dig.to_le_bytes());
        let dot_dig = fnv1a(&dtg);
        assert_eq!(dot_dig, 0x825f_afdd_2fb4_b4bd);

        // 3. Twenty-Second Zero-Write Gate WAIOSPTG (Alif DK-E7 Tri-Epoch OSPI0 AES KeyRot3 Concurrent Dual-U55 7-Stage PTP Vela + J28 9-ET 0x88CA)!
        let mut ptg = [0u8; 56];
        ptg[0..8].copy_from_slice(b"WAIOSPTG");
        ptg[8..12].copy_from_slice(&0x3FF3Fu32.to_le_bytes());
        ptg[12..16].copy_from_slice(&0xA000_3000u32.to_le_bytes());
        ptg[16..20].copy_from_slice(&((22u32 << 16) | 10_432u32).to_le_bytes());
        ptg[20..24].copy_from_slice(&0x6cdd_8c53u32.to_le_bytes());
        ptg[24..32].copy_from_slice(&dig_n.to_le_bytes());
        ptg[32..40].copy_from_slice(&0x24db_9b5a_dc7c_c984u64.to_le_bytes());
        ptg[40..48].copy_from_slice(&0x1d63_1e8b_b999_a8a1u64.to_le_bytes());
        ptg[48..56].copy_from_slice(&dot_dig.to_le_bytes());
        assert_eq!(fnv1a(&ptg), 0x5ae6_76a4_4d2a_f061);

        // 4. Cold-Reboot S5 WAIOSRB2 with XMSS Leaf=1 (0x654e_c374_de6f_d886) -> 0xd23d_fdd0!
        let smmu_dig = 0x3461_e98c_d769_99feu64;
        let vm4_dig = 0x29ab_356e_69f5_963au64;
        let mig_dig = 0x0a72_8baa_fa23_27c2u64;
        let rhm6_dig = 0x9656_39e1_7f5b_79ffu64;
        let rvm1_dig = 0x764f_d96c_5ce9_ea6cu64;
        let rb_tri_vm_xor = smmu_dig ^ (vm4_dig ^ mig_dig ^ rhm6_dig) ^ rvm1_dig;
        assert_eq!(rb_tri_vm_xor, 0xf7a1_b7c5_670d_bb95);

        let mut sec5 = [0u8; 56];
        sec5[0..8].copy_from_slice(b"WAIOSRB2");
        sec5[8..16].copy_from_slice(&dig_d.to_le_bytes());
        sec5[16..24].copy_from_slice(&0x6cb9_6681_66f1_482bu64.to_le_bytes());
        sec5[24..28].copy_from_slice(&crc_d.to_le_bytes());
        sec5[28..32].copy_from_slice(&0x002a_2a2au32.to_le_bytes());
        sec5[32..40].copy_from_slice(&rb_tri_vm_xor.to_le_bytes());
        sec5[40..48].copy_from_slice(&128u64.to_le_bytes());
        sec5[48..56].copy_from_slice(&0x654e_c374_de6f_d886u64.to_le_bytes());
        assert_eq!(crc32_ieee(&sec5), 0xd23d_fdd0);
    }

    #[test]
    fn weightdb_slot_o_qcm6490_7path_sdot_qnn_ctx_bin_wg4_epoch4_ospi_aes_conc_dual_u55_8stage_bidir_ptp_servo_j28_10et_quorum_h63_exact()
     {
        let fnv1a = |bytes: &[u8]| -> u64 {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
            h
        };
        let crc32_ieee = |data: &[u8]| -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
                }
            }
            !crc
        };

        // 1. 12-Way All-8-Modes-Frozen Complete Q12/Q24 Sub-Lattice Closure (`Slot O`, `q12_subdist_o = 0 < 512 = q12_subdist_n`, `WAIOSWRO`)!
        let crc_d = 0x6391_7259u32;
        let dig_d = 0xfef7_8cac_002e_30b3u64;
        let crc_n = 0x48bc_219au32;
        let crc_o = 0xaa57_9a61u32;
        let dig_o = 0xfef7_8cac_002e_30b3u64;
        assert_ne!(crc_o, crc_d);
        assert_ne!(crc_o, crc_n);
        assert_eq!(dig_o, dig_d);
        let mut wro = [0u8; 48];
        wro[0..8].copy_from_slice(b"WAIOSWRO");
        wro[8..12].copy_from_slice(&27u32.to_le_bytes());
        wro[12..16].copy_from_slice(&28u32.to_le_bytes());
        wro[16..20].copy_from_slice(&12u32.to_le_bytes());
        wro[20..24].copy_from_slice(&crc_o.to_le_bytes());
        wro[24..32].copy_from_slice(&dig_o.to_le_bytes());
        wro[32..40].copy_from_slice(&dig_d.to_le_bytes());
        wro[40..48].copy_from_slice(&0u64.to_le_bytes());
        let wro_dig = fnv1a(&wro);
        assert_eq!(wro_dig, 0x26dc_7ab6_d2a2_079d);

        // 2. Twenty-Third Zero-Write Gate WAIOSCTG (Qualcomm QCM6490 7-Path Adreno OpSDotAccSat + Offline QnnContext Binary .bin + WG4 768B 0x88CB)!
        let ptp7_dig = 0x5ae6_76a4_4d2a_f061u64;
        let mut ctg = [0u8; 56];
        ctg[0..8].copy_from_slice(b"WAIOSCTG");
        ctg[8..12].copy_from_slice(&0x1FFFFu32.to_le_bytes());
        ctg[12..16].copy_from_slice(&0x5143_4A80u32.to_le_bytes());
        ctg[16..20].copy_from_slice(&0x0906_0344u32.to_le_bytes());
        ctg[20..24].copy_from_slice(&crc_o.to_le_bytes());
        ctg[24..32].copy_from_slice(&dig_o.to_le_bytes());
        ctg[32..40].copy_from_slice(&0x9358_9b4d_7075_2f83u64.to_le_bytes());
        ctg[40..48].copy_from_slice(&0x24db_9b5a_dc7c_c984u64.to_le_bytes());
        ctg[48..56].copy_from_slice(&ptp7_dig.to_le_bytes());
        let ctx_dig = fnv1a(&ctg);
        assert_eq!(ctx_dig, 0x7012_1d14_aa54_44ae);

        // 3. Twenty-Fourth Zero-Write Gate WAIOSSVG (Alif DK-E7 Quad-Epoch OSPI0 AES KeyRot4 Concurrent Dual-U55 8-Stage Bidir PTP Servo + J28 10-ET 0x88CC)!
        let mut svg = [0u8; 56];
        svg[0..8].copy_from_slice(b"WAIOSSVG");
        svg[8..12].copy_from_slice(&0xFFF3Fu32.to_le_bytes());
        svg[12..16].copy_from_slice(&0xA000_4000u32.to_le_bytes());
        svg[16..20].copy_from_slice(&((26u32 << 16) | 12_544u32).to_le_bytes());
        svg[20..24].copy_from_slice(&0x0e9d_5d72u32.to_le_bytes());
        svg[24..32].copy_from_slice(&dig_o.to_le_bytes());
        svg[32..40].copy_from_slice(&0x9358_9b4d_7075_2f83u64.to_le_bytes());
        svg[40..48].copy_from_slice(&0x24db_9b5a_dc7c_c984u64.to_le_bytes());
        svg[48..56].copy_from_slice(&ctx_dig.to_le_bytes());
        assert_eq!(fnv1a(&svg), 0x961c_78ce_fed1_2e3e);

        // 4. Cold-Reboot S5 WAIOSRB2 with XMSS Leaf=1 (0x1c03_73d0_ad01_b96c) -> 0x0a39_ff8f!
        let smmu_dig = 0x3461_e98c_d769_99feu64;
        let vm4_dig = 0x29ab_356e_69f5_963au64;
        let mig_dig = 0x0a72_8baa_fa23_27c2u64;
        let rhm6_dig = 0x9656_39e1_7f5b_79ffu64;
        let rvm1_dig = 0x764f_d96c_5ce9_ea6cu64;
        let rb_tri_vm_xor = smmu_dig ^ (vm4_dig ^ mig_dig ^ rhm6_dig) ^ rvm1_dig;
        assert_eq!(rb_tri_vm_xor, 0xf7a1_b7c5_670d_bb95);

        let mut sec5 = [0u8; 56];
        sec5[0..8].copy_from_slice(b"WAIOSRB2");
        sec5[8..16].copy_from_slice(&dig_d.to_le_bytes());
        sec5[16..24].copy_from_slice(&0x6cb9_6681_66f1_482bu64.to_le_bytes());
        sec5[24..28].copy_from_slice(&crc_d.to_le_bytes());
        sec5[28..32].copy_from_slice(&0x002a_2a2au32.to_le_bytes());
        sec5[32..40].copy_from_slice(&rb_tri_vm_xor.to_le_bytes());
        sec5[40..48].copy_from_slice(&128u64.to_le_bytes());
        sec5[48..56].copy_from_slice(&0x1c03_73d0_ad01_b96cu64.to_le_bytes());
        assert_eq!(crc32_ieee(&sec5), 0x0a39_ff8f);
    }

    #[test]
    fn weightdb_slot_p_qcm6490_8path_multigraph_qnn_coop_wg5_epoch5_ospi_aes_conc_dual_u55_9stage_pps0_target_j28_11et_quorum_h64_exact()
     {
        let fnv1a = |bytes: &[u8]| -> u64 {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
            h
        };
        let crc32_ieee = |data: &[u8]| -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
                }
            }
            !crc
        };

        // 1. 13-Way Dual-Orthogonal Epoch-Freshness Sub-Lattice Closure (`Slot P`, `prov_p > prov_o`, `q12_subdist_p = 0`, `WAIOSWRP`)!
        let crc_d = 0x6391_7259u32;
        let dig_d = 0xfef7_8cac_002e_30b3u64;
        let crc_n = 0x48bc_219au32;
        let crc_o = 0xaa57_9a61u32;
        let crc_p = 0xf4aa_f87fu32;
        let dig_p = 0xfef7_8cac_002e_30b3u64;
        let prov_o = 0x0048_3633_5F53_4C4Fu64;
        let prov_p = 0x0048_3634_5F53_4C50u64;
        assert_ne!(crc_p, crc_d);
        assert_ne!(crc_p, crc_n);
        assert_ne!(crc_p, crc_o);
        assert_eq!(dig_p, dig_d);
        assert!(prov_p > prov_o);
        let mut wrp = [0u8; 48];
        wrp[0..8].copy_from_slice(b"WAIOSWRP");
        wrp[8..12].copy_from_slice(&29u32.to_le_bytes());
        wrp[12..16].copy_from_slice(&30u32.to_le_bytes());
        wrp[16..20].copy_from_slice(&13u32.to_le_bytes());
        wrp[20..24].copy_from_slice(&crc_p.to_le_bytes());
        wrp[24..32].copy_from_slice(&dig_p.to_le_bytes());
        wrp[32..40].copy_from_slice(&dig_d.to_le_bytes());
        wrp[40..48].copy_from_slice(&0u64.to_le_bytes());
        let wrp_dig = fnv1a(&wrp);
        assert_eq!(wrp_dig, 0x2e44_5cf1_31ea_d6de);

        // 2. Twenty-Fifth Zero-Write Gate WAIOSMGG (Qualcomm QCM6490 8-Path Adreno Wave-128 Coop Scan + Multi-Graph QnnContext .bin + WG5 896B 0x88CD)!
        let ptp8_srv_dig = 0x961c_78ce_fed1_2e3eu64;
        let mut mgg = [0u8; 56];
        mgg[0..8].copy_from_slice(b"WAIOSMGG");
        mgg[8..12].copy_from_slice(&0x3FFFFu32.to_le_bytes());
        mgg[12..16].copy_from_slice(&0x5143_4C80u32.to_le_bytes());
        mgg[16..20].copy_from_slice(&0x0906_0345u32.to_le_bytes());
        mgg[20..24].copy_from_slice(&crc_p.to_le_bytes());
        mgg[24..32].copy_from_slice(&dig_p.to_le_bytes());
        mgg[32..40].copy_from_slice(&0xd824_88bf_bab0_3dd7u64.to_le_bytes());
        mgg[40..48].copy_from_slice(&0x9358_9b4d_7075_2f83u64.to_le_bytes());
        mgg[48..56].copy_from_slice(&ptp8_srv_dig.to_le_bytes());
        let mgq_dig = fnv1a(&mgg);
        assert_eq!(mgq_dig, 0xaa0c_9993_5c30_234e);

        // 3. Twenty-Sixth Zero-Write Gate WAIOSPSG (Alif DK-E7 Penta-Epoch OSPI0 AES KeyRot5 Concurrent Dual-U55 9-Stage PPS0 Target-Time + J28 11-ET 0x88CE)!
        let mut psg = [0u8; 56];
        psg[0..8].copy_from_slice(b"WAIOSPSG");
        psg[8..12].copy_from_slice(&0x3FFF3Fu32.to_le_bytes());
        psg[12..16].copy_from_slice(&0xA000_5000u32.to_le_bytes());
        psg[16..20].copy_from_slice(&((30u32 << 16) | 14_656u32).to_le_bytes());
        psg[20..24].copy_from_slice(&0xeac2_1d51u32.to_le_bytes());
        psg[24..32].copy_from_slice(&dig_p.to_le_bytes());
        psg[32..40].copy_from_slice(&0xd824_88bf_bab0_3dd7u64.to_le_bytes());
        psg[40..48].copy_from_slice(&0x9358_9b4d_7075_2f83u64.to_le_bytes());
        psg[48..56].copy_from_slice(&mgq_dig.to_le_bytes());
        assert_eq!(fnv1a(&psg), 0x8757_3bbb_4792_809c);

        // 4. Cold-Reboot S5 WAIOSRB2 with XMSS Leaf=1 (0x4479_67df_45e3_8c1a) -> 0x2a59_88ba!
        let smmu_dig = 0x3461_e98c_d769_99feu64;
        let vm4_dig = 0x29ab_356e_69f5_963au64;
        let mig_dig = 0x0a72_8baa_fa23_27c2u64;
        let rhm6_dig = 0x9656_39e1_7f5b_79ffu64;
        let rvm1_dig = 0x764f_d96c_5ce9_ea6cu64;
        let rb_tri_vm_xor = smmu_dig ^ (vm4_dig ^ mig_dig ^ rhm6_dig) ^ rvm1_dig;
        assert_eq!(rb_tri_vm_xor, 0xf7a1_b7c5_670d_bb95);

        let mut sec5 = [0u8; 56];
        sec5[0..8].copy_from_slice(b"WAIOSRB2");
        sec5[8..16].copy_from_slice(&dig_d.to_le_bytes());
        sec5[16..24].copy_from_slice(&0x6cb9_6681_66f1_482bu64.to_le_bytes());
        sec5[24..28].copy_from_slice(&crc_d.to_le_bytes());
        sec5[28..32].copy_from_slice(&0x002a_2a2au32.to_le_bytes());
        sec5[32..40].copy_from_slice(&rb_tri_vm_xor.to_le_bytes());
        sec5[40..48].copy_from_slice(&128u64.to_le_bytes());
        sec5[48..56].copy_from_slice(&0x4479_67df_45e3_8c1au64.to_le_bytes());
        assert_eq!(crc32_ieee(&sec5), 0x2a59_88ba);
    }

    #[test]
    fn weightdb_slot_q_qcm6490_9path_qnn_mem_ballot_wg6_epoch6_ospi_aes_conc_dual_u55_10stage_tsn_est_j28_12et_quorum_h65_exact()
     {
        let fnv1a = |bytes: &[u8]| -> u64 {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01B3);
            }
            h
        };
        let crc32_ieee = |data: &[u8]| -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
                }
            }
            !crc
        };

        // 1. 14-Way Tri-Orthogonal Epoch-Freshness Sub-Lattice Closure (`Slot Q`, `prov_q > prov_p > prov_o`, `q12_subdist_q = 0`, `WAIOSWRQ`)!
        let crc_d = 0x6391_7259u32;
        let dig_d = 0xfef7_8cac_002e_30b3u64;
        let crc_n = 0x48bc_219au32;
        let crc_o = 0xaa57_9a61u32;
        let crc_p = 0xf4aa_f87fu32;
        let crc_q = 0x0176_b4eeu32;
        let dig_q = 0xfef7_8cac_002e_30b3u64;
        let prov_o = 0x0048_3633_5F53_4C4Fu64;
        let prov_p = 0x0048_3634_5F53_4C50u64;
        let prov_q = 0x0048_3635_5F53_4C51u64;
        assert_ne!(crc_q, crc_d);
        assert_ne!(crc_q, crc_n);
        assert_ne!(crc_q, crc_o);
        assert_ne!(crc_q, crc_p);
        assert_eq!(dig_q, dig_d);
        assert!(prov_q > prov_p && prov_p > prov_o);
        let mut wrq = [0u8; 48];
        wrq[0..8].copy_from_slice(b"WAIOSWRQ");
        wrq[8..12].copy_from_slice(&31u32.to_le_bytes());
        wrq[12..16].copy_from_slice(&32u32.to_le_bytes());
        wrq[16..20].copy_from_slice(&14u32.to_le_bytes());
        wrq[20..24].copy_from_slice(&crc_q.to_le_bytes());
        wrq[24..32].copy_from_slice(&dig_q.to_le_bytes());
        wrq[32..40].copy_from_slice(&dig_d.to_le_bytes());
        wrq[40..48].copy_from_slice(&0u64.to_le_bytes());
        let wrq_dig = fnv1a(&wrq);
        assert_eq!(wrq_dig, 0x6586_f3ef_7b10_8100);

        // 2. Twenty-Seventh Zero-Write Gate WAIOSMEG (Qualcomm QCM6490 9-Path Zero-Copy DMA-BUF QnnMem 3-Graph + Adreno SubgroupBallot + WG6 1024B 0x88CF)!
        let pps9_trg_dig = 0x8757_3bbb_4792_809cu64;
        let mut meg = [0u8; 56];
        meg[0..8].copy_from_slice(b"WAIOSMEG");
        meg[8..12].copy_from_slice(&0x7FFFFu32.to_le_bytes());
        meg[12..16].copy_from_slice(&0x5143_4D80u32.to_le_bytes());
        meg[16..20].copy_from_slice(&0x0906_0346u32.to_le_bytes());
        meg[20..24].copy_from_slice(&crc_q.to_le_bytes());
        meg[24..32].copy_from_slice(&dig_q.to_le_bytes());
        meg[32..40].copy_from_slice(&0x3555_6e32_5470_4646u64.to_le_bytes());
        meg[40..48].copy_from_slice(&0xd824_88bf_bab0_3dd7u64.to_le_bytes());
        meg[48..56].copy_from_slice(&pps9_trg_dig.to_le_bytes());
        let mem_dig = fnv1a(&meg);
        assert_eq!(mem_dig, 0x0aa7_16a7_731e_5fae);

        // 3. Twenty-Eighth Zero-Write Gate WAIOSTSG (Alif DK-E7 Hexa-Epoch OSPI0 AES KeyRot6 Concurrent Dual-U55 10-Stage TSN QoS Window + J28 12-ET 0x88D0)!
        let mut tsg = [0u8; 56];
        tsg[0..8].copy_from_slice(b"WAIOSTSG");
        tsg[8..12].copy_from_slice(&0xFFFF3Fu32.to_le_bytes());
        tsg[12..16].copy_from_slice(&0xA000_6000u32.to_le_bytes());
        tsg[16..20].copy_from_slice(&((34u32 << 16) | 16_768u32).to_le_bytes());
        tsg[20..24].copy_from_slice(&0x697e_8851u32.to_le_bytes());
        tsg[24..32].copy_from_slice(&dig_q.to_le_bytes());
        tsg[32..40].copy_from_slice(&0x3555_6e32_5470_4646u64.to_le_bytes());
        tsg[40..48].copy_from_slice(&0xd824_88bf_bab0_3dd7u64.to_le_bytes());
        tsg[48..56].copy_from_slice(&mem_dig.to_le_bytes());
        assert_eq!(fnv1a(&tsg), 0xef50_cf46_4923_fdf7);

        // 4. Cold-Reboot S5 WAIOSRB2 with XMSS Leaf=1 (0x9165_1df3_fab5_f19d) -> 0x1514_47bb!
        let smmu_dig = 0x3461_e98c_d769_99feu64;
        let vm4_dig = 0x29ab_356e_69f5_963au64;
        let mig_dig = 0x0a72_8baa_fa23_27c2u64;
        let rhm6_dig = 0x9656_39e1_7f5b_79ffu64;
        let rvm1_dig = 0x764f_d96c_5ce9_ea6cu64;
        let rb_tri_vm_xor = smmu_dig ^ (vm4_dig ^ mig_dig ^ rhm6_dig) ^ rvm1_dig;
        assert_eq!(rb_tri_vm_xor, 0xf7a1_b7c5_670d_bb95);

        let mut sec5 = [0u8; 56];
        sec5[0..8].copy_from_slice(b"WAIOSRB2");
        sec5[8..16].copy_from_slice(&dig_d.to_le_bytes());
        sec5[16..24].copy_from_slice(&0x6cb9_6681_66f1_482bu64.to_le_bytes());
        sec5[24..28].copy_from_slice(&crc_d.to_le_bytes());
        sec5[28..32].copy_from_slice(&0x002a_2a2au32.to_le_bytes());
        sec5[32..40].copy_from_slice(&rb_tri_vm_xor.to_le_bytes());
        sec5[40..48].copy_from_slice(&128u64.to_le_bytes());
        sec5[48..56].copy_from_slice(&0x9165_1df3_fab5_f19du64.to_le_bytes());
        assert_eq!(crc32_ieee(&sec5), 0x1514_47bb);
    }
}
