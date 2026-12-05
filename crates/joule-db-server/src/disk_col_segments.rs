//! Out-of-core disk-backed columnar segment storage (`.jcol`).
//!
//! Persists large analytical tables (`> JOULEDB_COL_SPILL_ROWS`, default `262,144`
//! rows) as immutable self-describing segment files (`<= 262,144` rows per segment)
//! under `<db_path>/col_segments/<table_hex>/seg_<seq:06>.jcol`.
//!
//! Only lightweight per-segment ZoneMap + byte-offset headers (`~1.6 MB` total for
//! `100,000,000` rows × `105` columns) stay resident in RAM. Analytical queries
//! prune whole segments via ZoneMaps and `pread` (`read_exact_at`) **only** the
//! `1–8` referenced columns per surviving segment, keeping process RSS bounded
//! (`< 4 GB`) even on full `100M`-row wide Parquet datasets.

#![deny(clippy::unwrap_used)]

use crate::columnar_exec::{Col, Ints, TableColumns};
use joule_db_amorphic::column_batch::{ColData, ColumnBatch};
use joule_db_amorphic::{AmorphicRecord, Value as AmorphicValue};
use joule_db_core::storage::alp_fsst::AlpCodec;
use joule_db_query::ast::Value as AstValue;
use joule_db_query::executor::RowData;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Maximum rows stored in a single `.jcol` segment file (`256 Ki` rows).
pub const MAX_SEGMENT_ROWS: usize = 262_144;

const SEG_MAGIC_HEAD: &[u8; 8] = b"JCOL\x01\x00\x00\x00";
const SEG_MAGIC_FOOT: &[u8; 4] = b"JCL1";
const NULL_CODE_U32: u32 = u32::MAX;
const TEXT_FLAG_FSST: u8 = 0x80;
const FSST_ESCAPE: u8 = 0xFF;

const JCOL_FD_STRIPES: usize = 64;

#[cfg(unix)]
fn effective_jcol_fd_per_stripe() -> usize {
    static PER_STRIPE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PER_STRIPE.get_or_init(|| {
        // macOS non-interactive shells default `RLIMIT_NOFILE` soft limit to `256` (`OPEN_MAX = 10240`),
        // which exhausts FDs on `>= 256`-segment (`60M+` row) `.jcol` tables unless promoted.
        let mut rl = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `rl` is a valid stack `libc::rlimit` struct for `getrlimit`/`setrlimit`.
        let cur = unsafe {
            if libc::getrlimit(libc::RLIMIT_NOFILE, &mut rl) == 0 {
                #[cfg(target_os = "macos")]
                let cap: libc::rlim_t = 10_240;
                #[cfg(not(target_os = "macos"))]
                let cap: libc::rlim_t = 65_536;
                let target = if rl.rlim_max == libc::RLIM_INFINITY || rl.rlim_max > cap {
                    cap
                } else {
                    rl.rlim_max
                };
                if rl.rlim_cur < target {
                    let raised = libc::rlimit {
                        rlim_cur: target,
                        rlim_max: rl.rlim_max,
                    };
                    if libc::setrlimit(libc::RLIMIT_NOFILE, &raised) == 0 {
                        rl.rlim_cur = target;
                    }
                }
                rl.rlim_cur as usize
            } else {
                256
            }
        };
        if cur >= 8_192 {
            32
        } else if cur >= 2_048 {
            8
        } else {
            1
        }
    })
}

#[cfg(not(unix))]
fn effective_jcol_fd_per_stripe() -> usize {
    4
}

fn jcol_fd_cache() -> &'static [std::sync::RwLock<Vec<(PathBuf, Arc<File>)>>; JCOL_FD_STRIPES] {
    static CACHE: std::sync::OnceLock<
        [std::sync::RwLock<Vec<(PathBuf, Arc<File>)>>; JCOL_FD_STRIPES],
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::array::from_fn(|_| std::sync::RwLock::new(Vec::new())))
}

#[inline]
fn jcol_path_stripe(path: &Path) -> usize {
    use std::hash::{Hash, Hasher};
    let mut h = rustc_hash::FxHasher::default();
    path.hash(&mut h);
    (h.finish() as usize) & (JCOL_FD_STRIPES - 1)
}

fn clear_all_jcol_fd_stripes() {
    for st in jcol_fd_cache() {
        if let Ok(mut g) = st.write() {
            g.clear();
        }
    }
}

fn open_jcol_cached(path: &Path) -> io::Result<Arc<File>> {
    let per_stripe = effective_jcol_fd_per_stripe();
    let stripe = &jcol_fd_cache()[jcol_path_stripe(path)];
    if let Ok(guard) = stripe.read() {
        for (p, f) in guard.iter() {
            if p.as_path() == path {
                return Ok(Arc::clone(f));
            }
        }
    }
    let opened = match File::open(path) {
        Ok(f) => Arc::new(f),
        Err(e) => {
            #[cfg(unix)]
            let is_fd_exhausted = matches!(
                e.raw_os_error(),
                Some(libc::EMFILE) | Some(libc::ENFILE)
            );
            #[cfg(not(unix))]
            let is_fd_exhausted = false;
            if is_fd_exhausted {
                clear_all_jcol_fd_stripes();
                Arc::new(File::open(path)?)
            } else {
                return Err(e);
            }
        }
    };
    if let Ok(mut guard) = stripe.write() {
        for (p, f) in guard.iter() {
            if p.as_path() == path {
                return Ok(Arc::clone(f));
            }
        }
        if guard.len() >= per_stripe {
            guard.remove(0);
        }
        guard.push((path.to_path_buf(), Arc::clone(&opened)));
    }
    Ok(opened)
}

fn evict_jcol_dir_cache(dir: &Path) {
    for stripe in jcol_fd_cache() {
        if let Ok(mut guard) = stripe.write() {
            guard.retain(|(p, _)| !p.starts_with(dir));
        }
    }
}

struct FsstTable {
    syms: [[u8; 8]; 255],
    lens: [u8; 255],
    count: usize,
}

impl FsstTable {
    fn from_slice(raw: &[u8], start: usize) -> io::Result<(Self, usize)> {
        if start >= raw.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated FSST symbol count",
            ));
        }
        let count = raw[start] as usize;
        if count > 254 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid FSST symbol count (>254)",
            ));
        }
        let lens_start = start + 1;
        let lens_end = lens_start + count;
        if lens_end > raw.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated FSST symbol lengths",
            ));
        }
        let mut syms = [[0u8; 8]; 255];
        let mut lens = [0u8; 255];
        let mut pos = lens_end;
        for i in 0..count {
            let l = raw[lens_start + i] as usize;
            if !(1..=8).contains(&l) || pos + l > raw.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid FSST symbol length",
                ));
            }
            syms[i][..l].copy_from_slice(&raw[pos..pos + l]);
            lens[i] = l as u8;
            pos += l;
        }
        Ok((Self { syms, lens, count }, pos))
    }

    #[inline]
    fn decode_into(&self, src: &[u8], out: &mut Vec<u8>) -> io::Result<()> {
        let max_need = src.len().saturating_mul(8).saturating_add(8);
        out.resize(max_need, 0);
        let dst = out.as_mut_slice();
        let mut pos = 0usize;
        let mut i = 0usize;
        while i < src.len() {
            let code = src[i];
            i += 1;
            if code == FSST_ESCAPE {
                if i >= src.len() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "truncated FSST literal escape",
                    ));
                }
                dst[pos] = src[i];
                pos += 1;
                i += 1;
            } else {
                let ci = code as usize;
                if ci >= self.count {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "FSST symbol code out of bounds",
                    ));
                }
                dst[pos..pos + 8].copy_from_slice(&self.syms[ci]);
                pos += self.lens[ci] as usize;
            }
        }
        out.truncate(pos);
        Ok(())
    }

    #[inline]
    fn decode_to_slice<'b>(&self, src: &[u8], buf: &'b mut Vec<u8>) -> io::Result<&'b [u8]> {
        let max_need = src.len().saturating_mul(8).saturating_add(8);
        if buf.len() < max_need {
            buf.resize(max_need.max(1024), 0);
        }
        let dst = buf.as_mut_slice();
        let mut pos = 0usize;
        let mut i = 0usize;
        while i < src.len() {
            let code = src[i];
            i += 1;
            if code == FSST_ESCAPE {
                if i >= src.len() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "truncated FSST literal escape",
                    ));
                }
                dst[pos] = src[i];
                pos += 1;
                i += 1;
            } else {
                let ci = code as usize;
                if ci >= self.count {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "FSST symbol code out of bounds",
                    ));
                }
                dst[pos..pos + 8].copy_from_slice(&self.syms[ci]);
                pos += self.lens[ci] as usize;
            }
        }
        Ok(&buf[..pos])
    }
}

/// Train a compact 2..8-byte `FSST` symbol table (`<= 254` symbols, `0xFF` escape) over `dict`
/// and compress the dictionary arena when structured/repetitive strings yield `>= 28%` byte savings
/// (skipping high-entropy natural-language prose in `< 50 µs` via a pilot sample check so `LIKE` scans stay zero-copy).
fn try_fsst_compress_dict(
    dict: &[&str],
    raw_arena_bytes: usize,
) -> Option<(Vec<u8>, Vec<u32>, Vec<u8>)> {
    if raw_arena_bytes < 4_096 || dict.is_empty() {
        return None;
    }
    // Sample up to 256 dictionary strings to discover high-gain 2..8-byte symbols with zero Vec allocs
    let step = (dict.len() / 256).max(1);
    let mut freq: rustc_hash::FxHashMap<(u8, [u8; 8]), u32> = rustc_hash::FxHashMap::default();
    let mut sample_raw_bytes = 0usize;
    for idx in (0..dict.len()).step_by(step) {
        let b = dict[idx].as_bytes();
        sample_raw_bytes += b.len();
        for &slen in &[8usize, 6, 4, 3, 2] {
            if b.len() < slen {
                continue;
            }
            let stride = if slen >= 6 { 2 } else { 1 };
            let mut p = 0usize;
            while p + slen <= b.len() {
                let mut buf = [0u8; 8];
                buf[..slen].copy_from_slice(&b[p..p + slen]);
                *freq.entry((slen as u8, buf)).or_insert(0) += 1;
                p += stride;
            }
        }
    }
    let mut cands: Vec<(u64, u8, [u8; 8])> = freq
        .into_iter()
        .filter_map(|((slen, buf), cnt)| {
            if cnt < 3 {
                return None;
            }
            let gain = (cnt as u64) * ((slen as u64) - 1);
            (gain >= 8).then_some((gain, slen, buf))
        })
        .collect();
    if cands.is_empty() {
        return None;
    }
    cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    cands.truncate(254);
    // Sort chosen symbols longest-first (`8` down to `2`) so greedy matching always prefers longer matches!
    cands.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));

    let sym_count = cands.len();
    let mut syms = [[0u8; 8]; 254];
    let mut lens = [0u8; 254];
    let mut by_first: [Vec<u8>; 256] = std::array::from_fn(|_| Vec::new());
    let mut sym_hdr = Vec::with_capacity(1 + sym_count * 6);
    sym_hdr.push(sym_count as u8);
    for (ci, &(_, slen, buf)) in cands.iter().enumerate() {
        syms[ci] = buf;
        lens[ci] = slen;
        sym_hdr.push(slen);
        by_first[buf[0] as usize].push(ci as u8);
    }
    for ci in 0..sym_count {
        sym_hdr.extend_from_slice(&syms[ci][..lens[ci] as usize]);
    }

    // Pilot-encode the sampled subset first: abort in `< 50 µs` on random prose (`< 28%` savings)
    // before touching multi-megabyte full dictionaries (e.g. TPC-H `l_comment` / `o_comment`)!
    if dict.len() > 512 && sample_raw_bytes >= 1_024 {
        let mut sample_comp_bytes = 0usize;
        for idx in (0..dict.len()).step_by(step) {
            let b = dict[idx].as_bytes();
            let mut pos = 0usize;
            'pilot_byte: while pos < b.len() {
                let b0 = b[pos];
                let rem = b.len() - pos;
                for &ci_u8 in &by_first[b0 as usize] {
                    let ci = ci_u8 as usize;
                    let sl = lens[ci] as usize;
                    if sl <= rem && b[pos..pos + sl] == syms[ci][..sl] {
                        sample_comp_bytes += 1;
                        pos += sl;
                        continue 'pilot_byte;
                    }
                }
                sample_comp_bytes += 2;
                pos += 1;
            }
        }
        if sample_comp_bytes * 100 > sample_raw_bytes * 72 {
            return None;
        }
    }

    let mut comp_offs = Vec::with_capacity(dict.len() + 1);
    let mut comp_arena = Vec::with_capacity(raw_arena_bytes);
    comp_offs.push(0u32);

    for s in dict {
        let b = s.as_bytes();
        let mut pos = 0usize;
        'byte_loop: while pos < b.len() {
            let b0 = b[pos];
            let rem = b.len() - pos;
            for &ci_u8 in &by_first[b0 as usize] {
                let ci = ci_u8 as usize;
                let sl = lens[ci] as usize;
                if sl <= rem && b[pos..pos + sl] == syms[ci][..sl] {
                    comp_arena.push(ci_u8);
                    pos += sl;
                    continue 'byte_loop;
                }
            }
            if b0 == FSST_ESCAPE {
                comp_arena.push(FSST_ESCAPE);
                comp_arena.push(FSST_ESCAPE);
            } else {
                comp_arena.push(FSST_ESCAPE);
                comp_arena.push(b0);
            }
            pos += 1;
        }
        if comp_arena.len() > u32::MAX as usize {
            return None;
        }
        comp_offs.push(comp_arena.len() as u32);
    }

    if sym_hdr
        .len()
        .saturating_add(comp_arena.len())
        .saturating_mul(100)
        <= raw_arena_bytes.saturating_mul(72)
    {
        Some((sym_hdr, comp_offs, comp_arena))
    } else {
        None
    }
}

/// Ensure GNU `ptmalloc2` uses `mmap`/`munmap` for `>= 1 MiB` bulk Parquet/Arrow buffers
/// without starving 32-thread Rayon query workers on arena locks or 32 KiB TLB shootdowns.
#[inline]
pub fn ensure_linux_mmap_allocator() {
    let _ = effective_jcol_fd_per_stripe();
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        static INIT: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        INIT.get_or_init(|| {
            const M_MMAP_THRESHOLD: i32 = -3;
            const M_MMAP_MAX: i32 = -4;
            unsafe extern "C" {
                fn mallopt(param: i32, value: i32) -> i32;
            }
            // SAFETY: Called at startup before worker threads allocate; keeps per-thread arenas
            // lock-free for `<= 1 MiB` segment scans while `munmap`ping multi-MB ingest buffers.
            unsafe {
                let _ = mallopt(M_MMAP_MAX, 1_048_576);
                let _ = mallopt(M_MMAP_THRESHOLD, 1_048_576);
            }
        });
    }
}

/// Return unused multi-MB Rayon thread-arena pages to the OS on GNU/Linux so
/// multi-million-row streaming `COPY` and out-of-core scans keep `VmRSS` bounded.
#[inline]
pub fn trim_unused_heap() {
    ensure_linux_mmap_allocator();
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: `malloc_trim(0)` is thread-safe in glibc and releases unused top-of-heap/arena pages.
        unsafe {
            let _ = malloc_trim(0);
        }
    }
}

/// Fast ~1µs Linux `/proc/self/statm` RSS check so analytical `SELECT` queries only invoke
/// `malloc_trim(0)` when RSS actually exceeds `limit_mb`, avoiding 32-thread `MADV_DONTNEED`
/// minor page-fault storms between back-to-back `TPC-H` queries!
#[inline]
pub fn trim_unused_heap_if_rss_exceeds_mb(limit_mb: usize) {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        if let Ok(statm) = std::fs::read_to_string("/proc/self/statm")
            && let Some(res_pages_str) = statm.split_whitespace().nth(1)
            && let Ok(res_pages) = res_pages_str.parse::<usize>()
        {
            let rss_mb = (res_pages.saturating_mul(4096)) >> 20;
            if rss_mb > limit_mb {
                trim_unused_heap();
            }
        }
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    {
        let _ = limit_mb;
    }
}

/// Default row threshold (`128 Ki` rows) above which bulk loads spill directly
/// into durable `.jcol` disk segments instead of materializing in-memory `AmorphicRecord`s.
pub const DEFAULT_COL_SPILL_ROWS: usize = 131_072;

/// Row threshold above which streaming `COPY` / `insert_column_batch` spills
/// a table into durable `.jcol` disk segments instead of holding all rows in RAM.
pub fn disk_segment_spill_rows() -> usize {
    ensure_linux_mmap_allocator();
    static THRESH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THRESH.get_or_init(|| {
        std::env::var("JOULEDB_COL_SPILL_ROWS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_COL_SPILL_ROWS)
    })
}

/// Physical storage encoding of a column slice inside a `.jcol` segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum DiskColKind {
    AllNull = 0,
    I8 = 1,
    I16 = 2,
    I32 = 3,
    I64 = 4,
    F64 = 5,
    Text = 6,
    Other = 7,
}

/// Per-column metadata kept in RAM for a single `.jcol` segment.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ColSliceMeta {
    pub kind: DiskColKind,
    pub has_nulls: bool,
    pub null_count: u32,
    /// `i64 as u64` for integer columns, `f64::to_bits()` for float columns.
    pub min_bits: u64,
    pub max_bits: u64,
    pub offset: u64,
    pub byte_len: u32,
    pub crc32: u32,
    /// Exact sum of non-null integer values in this segment (`None` for legacy `.jcol` or non-int columns).
    #[serde(default)]
    pub sum_i128: Option<i128>,
}

impl ColSliceMeta {
    #[inline]
    pub fn min_int(&self, seg_len: u32) -> Option<i64> {
        if self.null_count >= seg_len {
            return None;
        }
        match self.kind {
            DiskColKind::I8 | DiskColKind::I16 | DiskColKind::I32 | DiskColKind::I64 => {
                Some(self.min_bits as i64)
            }
            _ => None,
        }
    }

    #[inline]
    pub fn max_int(&self, seg_len: u32) -> Option<i64> {
        if self.null_count >= seg_len {
            return None;
        }
        match self.kind {
            DiskColKind::I8 | DiskColKind::I16 | DiskColKind::I32 | DiskColKind::I64 => {
                Some(self.max_bits as i64)
            }
            _ => None,
        }
    }

    #[inline]
    pub fn min_float(&self, seg_len: u32) -> Option<f64> {
        if self.null_count >= seg_len {
            return None;
        }
        match self.kind {
            DiskColKind::F64 => {
                let f = f64::from_bits(self.min_bits);
                (!f.is_nan()).then_some(f)
            }
            _ => None,
        }
    }

    #[inline]
    pub fn max_float(&self, seg_len: u32) -> Option<f64> {
        if self.null_count >= seg_len {
            return None;
        }
        match self.kind {
            DiskColKind::F64 => {
                let f = f64::from_bits(self.max_bits);
                (!f.is_nan()).then_some(f)
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SegmentFooter {
    seq: u64,
    first_id: u64,
    len: u32,
    col_names: Vec<String>,
    cols: Vec<ColSliceMeta>,
}

/// In-memory handle + ZoneMap header for one immutable `.jcol` segment file.
#[derive(Debug, Clone)]
pub struct SegmentMeta {
    pub seq: u64,
    pub first_id: u64,
    pub len: u32,
    pub path: PathBuf,
    /// Aligned 1:1 with `DiskColumnTable::col_order`.
    pub cols: Vec<ColSliceMeta>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TableManifest {
    table: String,
    col_order: Vec<String>,
    next_seq: u64,
    max_record_id: u64,
    segment_files: Vec<String>,
}

/// Out-of-core segmented columnar table handle.
#[derive(Debug, Clone)]
pub struct DiskColumnTable {
    pub table: String,
    pub dir: PathBuf,
    pub col_order: Vec<String>,
    pub col_index: HashMap<String, usize>,
    pub segments: Vec<SegmentMeta>,
    pub total_rows: usize,
    pub next_seq: u64,
    pub max_record_id: u64,
    pub unique_int_cache: Arc<std::sync::Mutex<HashMap<usize, (usize, bool)>>>,
}

fn table_dir_path(db_path: &Path, table: &str) -> PathBuf {
    let mut hex = String::with_capacity(table.len() * 2);
    for &b in table.as_bytes() {
        if b.is_ascii_alphanumeric() || b == b'_' {
            hex.push(b as char);
        } else {
            hex.push_str(&format!("_{b:02x}"));
        }
    }
    if hex.is_empty() {
        hex.push_str("_empty");
    }
    db_path.join("col_segments").join(hex)
}

#[inline]
fn crc32_bytes(data: &[u8]) -> u32 {
    crc32fast::hash(data)
}

fn read_slice_at(file: &File, offset: u64, len: usize) -> io::Result<Vec<u8>> {
    let mut buf = vec![0u8; len];
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(&mut buf, offset)?;
    }
    #[cfg(not(unix))]
    {
        let mut clone = file.try_clone()?;
        clone.seek(SeekFrom::Start(offset))?;
        clone.read_exact(&mut buf)?;
    }
    Ok(buf)
}

fn pack_nulls(nulls: &[bool]) -> Vec<u8> {
    let mut out = vec![0u8; nulls.len().div_ceil(8)];
    for (i, &is_n) in nulls.iter().enumerate() {
        if is_n {
            out[i >> 3] |= 1u8 << (i & 7);
        }
    }
    out
}

fn unpack_nulls(bytes: &[u8], len: usize) -> Vec<bool> {
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let is_n = (bytes[i >> 3] >> (i & 7)) & 1 != 0;
        out.push(is_n);
    }
    out
}

struct EncodedCol {
    meta: ColSliceMeta,
    payload: Vec<u8>,
}

#[inline]
fn read_u64_le_at(bs: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bs[off],
        bs[off + 1],
        bs[off + 2],
        bs[off + 3],
        bs[off + 4],
        bs[off + 5],
        bs[off + 6],
        bs[off + 7],
    ])
}

#[inline]
fn write_or_u64_le_at(bs: &mut [u8], off: usize, val: u64) {
    let cur = read_u64_le_at(bs, off);
    let next = cur | val;
    bs[off..off + 8].copy_from_slice(&next.to_le_bytes());
}

fn encode_int_values(vals: &[i64], nulls: &[bool]) -> EncodedCol {
    let len = vals.len();
    let has_nulls = !nulls.is_empty();
    let mut null_count = 0u32;
    let mut lo = i64::MAX;
    let mut hi = i64::MIN;
    let mut isum: i128 = 0;
    let mut any = false;
    for (i, &x) in vals.iter().enumerate() {
        if has_nulls && nulls[i] {
            null_count += 1;
        } else {
            lo = lo.min(x);
            hi = hi.max(x);
            isum += x as i128;
            any = true;
        }
    }
    if !any {
        return EncodedCol {
            meta: ColSliceMeta {
                kind: DiskColKind::AllNull,
                has_nulls: false,
                null_count: len as u32,
                min_bits: 0,
                max_bits: 0,
                offset: 0,
                byte_len: 0,
                crc32: 0,
                sum_i128: Some(0),
            },
            payload: Vec::new(),
        };
    }

    let kind = if lo >= i8::MIN as i64 && hi <= i8::MAX as i64 {
        DiskColKind::I8
    } else if lo >= i16::MIN as i64 && hi <= i16::MAX as i64 {
        DiskColKind::I16
    } else if lo >= i32::MIN as i64 && hi <= i32::MAX as i64 {
        DiskColKind::I32
    } else {
        DiskColKind::I64
    };

    let width = match kind {
        DiskColKind::I8 => 1,
        DiskColKind::I16 => 2,
        DiskColKind::I32 => 4,
        _ => 8,
    };
    let null_bytes = if has_nulls && null_count > 0 {
        pack_nulls(nulls)
    } else {
        Vec::new()
    };
    let actual_has_nulls = !null_bytes.is_empty();
    let raw_int_bytes = len * width;

    // `FastLanes` (`JFL2`) 8-Lane SIMD-Interleaved `1,024`-Value Frame-of-Reference (`0..=56`-bit) Packing:
    // Each `1,024`-value block (`128` steps x `8` lanes) stores 8 lane streams of `16 * bw` exact bytes
    // (`0` padding bits!), so all 8 lanes share identical bit-offset `b = (s * bw) >> 3` and shift
    // `sh = (s * bw) & 7` at step `s`, eliminating cross-lane shift data dependencies for LLVM SIMD!
    let span_u128 = (hi as i128 - lo as i128) as u128;
    let jfl_payload = if len >= 32 && span_u128 <= ((1u128 << 56) - 1) {
        let span = span_u128 as u64;
        let bit_width = (64 - span.leading_zeros()) as u8;
        let bw = bit_width as usize;
        let n_blocks = len >> 10; // len / 1024
        let tail_len = len & 1023;
        let blocks_bytes = n_blocks * 128 * bw; // 8 lanes * 16 * bw bytes
        let tail_bytes = (tail_len * bw).div_ceil(8);
        let jfl_body_bytes = if bw == 0 {
            13usize
        } else {
            13 + blocks_bytes + tail_bytes + 8
        };
        // Engage `JFL2` bitpacking when it yields `>= 2.0x` (`>= 50%`) byte savings
        // so wide `17..26`-bit foreign keys stay zero-copy `I32`!
        if jfl_body_bytes.saturating_add(64).saturating_mul(2) <= raw_int_bytes {
            let mut p = Vec::with_capacity(null_bytes.len() + jfl_body_bytes);
            p.extend_from_slice(&null_bytes);
            p.extend_from_slice(b"JFL2");
            p.push(bit_width);
            p.extend_from_slice(&lo.to_le_bytes());
            if bw > 0 {
                let start_bs = p.len();
                let bs_len = blocks_bytes + tail_bytes + 8;
                p.resize(start_bs + bs_len, 0u8);
                let bs = &mut p[start_bs..];
                let lane_stride = 16 * bw;
                for blk in 0..n_blocks {
                    let v_base = blk << 10;
                    let b_base = blk * (128 * bw);
                    for s in 0..128 {
                        let bit_pos = s * bw;
                        let byte_off = bit_pos >> 3;
                        let sh = (bit_pos & 7) as u32;
                        let row_off = v_base + (s << 3);
                        for lane in 0..8 {
                            let idx = row_off + lane;
                            let delta = if actual_has_nulls && nulls[idx] {
                                0u64
                            } else {
                                (vals[idx] as i128 - lo as i128) as u64
                            };
                            write_or_u64_le_at(
                                bs,
                                b_base + lane * lane_stride + byte_off,
                                delta << sh,
                            );
                        }
                    }
                }
                let mut bit_pos = 0usize;
                let tail_v_base = n_blocks << 10;
                for t in 0..tail_len {
                    let idx = tail_v_base + t;
                    let delta = if actual_has_nulls && nulls[idx] {
                        0u64
                    } else {
                        (vals[idx] as i128 - lo as i128) as u64
                    };
                    let b = blocks_bytes + (bit_pos >> 3);
                    let sh = (bit_pos & 7) as u32;
                    write_or_u64_le_at(bs, b, delta << sh);
                    bit_pos += bw;
                }
            }
            Some(p)
        } else {
            None
        }
    } else {
        None
    };

    // Out-of-core `.jcol` v3 `JFL3\x01` cascaded blocks for `I64` columns when >= 2.0x smaller
    let jfl3_payload = if jfl_payload.is_none() && kind == DiskColKind::I64 && len >= 1024 {
        let pn = len.min(1024);
        let pilot = &vals[..pn];
        let mut p_min = pilot[0];
        let mut p_max = pilot[0];
        let mut runs = 1usize;
        let mut max_adj_delta = 0u64;
        for w in pilot.windows(2) {
            p_min = p_min.min(w[1]);
            p_max = p_max.max(w[1]);
            if w[1] != w[0] {
                runs += 1;
            }
            max_adj_delta = max_adj_delta.max(w[1].abs_diff(w[0]));
        }
        let mut p_uniq: [i64; 65] = [0; 65];
        let mut p_uniq_len = 0usize;
        for &pv in pilot {
            if !p_uniq[..p_uniq_len].contains(&pv) {
                p_uniq[p_uniq_len] = pv;
                p_uniq_len += 1;
                if p_uniq_len > 64 {
                    break;
                }
            }
        }
        let likely_compressible =
            p_min == p_max || runs <= 128 || p_uniq_len <= 64 || max_adj_delta <= (1u64 << 20);
        if likely_compressible {
            let wire =
                joule_db_query::fastlanes_bitpack::FastLanesCascadeColumn::encode_fast("jcol", vals)
                    .to_jfl3_bytes();
            if null_bytes.len().saturating_add(wire.len()).saturating_mul(2) <= raw_int_bytes {
                let mut p = Vec::with_capacity(null_bytes.len() + wire.len());
                p.extend_from_slice(&null_bytes);
                p.extend_from_slice(&wire);
                Some(p)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let payload = if let Some(p) = jfl_payload.or(jfl3_payload) {
        p
    } else {
        let mut payload = Vec::with_capacity(null_bytes.len() + raw_int_bytes);
        payload.extend_from_slice(&null_bytes);
        match kind {
            DiskColKind::I8 => {
                for &x in vals {
                    payload.push(x as i8 as u8);
                }
            }
            DiskColKind::I16 => {
                for &x in vals {
                    payload.extend_from_slice(&(x as i16).to_le_bytes());
                }
            }
            DiskColKind::I32 => {
                for &x in vals {
                    payload.extend_from_slice(&(x as i32).to_le_bytes());
                }
            }
            _ => {
                for &x in vals {
                    payload.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
        payload
    };
    let crc32 = crc32_bytes(&payload);
    EncodedCol {
        meta: ColSliceMeta {
            kind,
            has_nulls: actual_has_nulls,
            null_count,
            min_bits: lo as u64,
            max_bits: hi as u64,
            offset: 0,
            byte_len: payload.len() as u32,
            crc32,
            sum_i128: Some(isum),
        },
        payload,
    }
}

fn encode_float_values(vals: &[f64], nulls: &[bool]) -> EncodedCol {
    let len = vals.len();
    let has_nulls = !nulls.is_empty();
    let mut null_count = 0u32;
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut any = false;
    let mut saw_nan = false;
    for (i, &x) in vals.iter().enumerate() {
        if has_nulls && nulls[i] {
            null_count += 1;
        } else {
            if x.is_nan() {
                saw_nan = true;
            } else {
                lo = lo.min(x);
                hi = hi.max(x);
            }
            any = true;
        }
    }
    if !any {
        return EncodedCol {
            meta: ColSliceMeta {
                kind: DiskColKind::AllNull,
                has_nulls: false,
                null_count: len as u32,
                min_bits: 0,
                max_bits: 0,
                offset: 0,
                byte_len: 0,
                crc32: 0,
                sum_i128: None,
            },
            payload: Vec::new(),
        };
    }
    let null_bytes = if has_nulls && null_count > 0 {
        pack_nulls(nulls)
    } else {
        Vec::new()
    };
    let actual_has_nulls = !null_bytes.is_empty();
    let raw_f64_bytes = len * 8;
    let alp_bytes = if len >= 32 {
        Some(AlpCodec::encode(vals))
    } else {
        None
    };
    let mut payload =
        if let Some(alp) = alp_bytes.filter(|a| a.len().saturating_add(64) <= raw_f64_bytes) {
            let mut p = Vec::with_capacity(null_bytes.len() + alp.len());
            p.extend_from_slice(&null_bytes);
            p.extend_from_slice(&alp);
            p
        } else {
            let mut p = Vec::with_capacity(null_bytes.len() + raw_f64_bytes);
            p.extend_from_slice(&null_bytes);
            for &x in vals {
                p.extend_from_slice(&x.to_le_bytes());
            }
            p
        };
    payload.shrink_to_fit();
    let crc32 = crc32_bytes(&payload);
    let (min_bits, max_bits) = if saw_nan {
        (f64::NAN.to_bits(), f64::NAN.to_bits())
    } else {
        (lo.to_bits(), hi.to_bits())
    };
    EncodedCol {
        meta: ColSliceMeta {
            kind: DiskColKind::F64,
            has_nulls: actual_has_nulls,
            null_count,
            min_bits,
            max_bits,
            offset: 0,
            byte_len: payload.len() as u32,
            crc32,
            sum_i128: None,
        },
        payload,
    }
}

fn encode_text_iter<'a>(len: usize, mut get: impl FnMut(usize) -> Option<&'a str>) -> EncodedCol {
    let mut idx: rustc_hash::FxHashMap<&'a str, u32> = rustc_hash::FxHashMap::default();
    let mut dict: Vec<&'a str> = Vec::new();
    let mut codes: Vec<u32> = Vec::with_capacity(len);
    let mut null_count = 0u32;
    let mut arena_bytes = 0usize;

    for i in 0..len {
        match get(i) {
            None => {
                null_count += 1;
                codes.push(NULL_CODE_U32);
            }
            Some(s) => {
                if let Some(&c) = idx.get(s) {
                    codes.push(c);
                } else {
                    let c = dict.len() as u32;
                    dict.push(s);
                    idx.insert(s, c);
                    arena_bytes += s.len();
                    codes.push(c);
                }
            }
        }
    }

    if null_count as usize == len {
        return EncodedCol {
            meta: ColSliceMeta {
                kind: DiskColKind::AllNull,
                has_nulls: false,
                null_count,
                min_bits: 0,
                max_bits: 0,
                offset: 0,
                byte_len: 0,
                crc32: 0,
                sum_i128: None,
            },
            payload: Vec::new(),
        };
    }

    let dict_len = dict.len();
    let code_width: u8 = if dict_len <= 254 {
        1
    } else if dict_len <= 65_534 {
        2
    } else {
        4
    };
    let mut payload = if let Some((sym_hdr, comp_offs, comp_arena)) =
        try_fsst_compress_dict(&dict, arena_bytes)
    {
        let cap = 5
            + sym_hdr.len()
            + comp_offs.len() * 4
            + comp_arena.len()
            + len * (code_width as usize);
        let mut p = Vec::with_capacity(cap);
        p.extend_from_slice(&(dict_len as u32).to_le_bytes());
        p.push(code_width | TEXT_FLAG_FSST);
        p.extend_from_slice(&sym_hdr);
        for &co in &comp_offs {
            p.extend_from_slice(&co.to_le_bytes());
        }
        p.extend_from_slice(&comp_arena);
        p
    } else {
        let cap = 5 + (dict_len + 1) * 4 + arena_bytes + len * (code_width as usize);
        let mut p = Vec::with_capacity(cap);
        p.extend_from_slice(&(dict_len as u32).to_le_bytes());
        p.push(code_width);
        let mut cur_off = 0u32;
        p.extend_from_slice(&0u32.to_le_bytes());
        for s in &dict {
            cur_off = cur_off.saturating_add(s.len() as u32);
            p.extend_from_slice(&cur_off.to_le_bytes());
        }
        for s in &dict {
            p.extend_from_slice(s.as_bytes());
        }
        p
    };
    match code_width {
        1 => {
            for &c in &codes {
                payload.push(if c == NULL_CODE_U32 { 0xFF } else { c as u8 });
            }
        }
        2 => {
            for &c in &codes {
                let u = if c == NULL_CODE_U32 {
                    0xFFFFu16
                } else {
                    c as u16
                };
                payload.extend_from_slice(&u.to_le_bytes());
            }
        }
        _ => {
            for &c in &codes {
                payload.extend_from_slice(&c.to_le_bytes());
            }
        }
    }
    let crc32 = crc32_bytes(&payload);
    EncodedCol {
        meta: ColSliceMeta {
            kind: DiskColKind::Text,
            has_nulls: null_count > 0,
            null_count,
            min_bits: 0,
            max_bits: 0,
            offset: 0,
            byte_len: payload.len() as u32,
            crc32,
            sum_i128: None,
        },
        payload,
    }
}

fn encode_batch_col(batch: &ColumnBatch, col_name: &str, s: usize, e: usize) -> EncodedCol {
    let len = e - s;
    let Some(bc) = batch.cols.iter().find(|c| c.name == col_name) else {
        return EncodedCol {
            meta: ColSliceMeta {
                kind: DiskColKind::AllNull,
                has_nulls: false,
                null_count: len as u32,
                min_bits: 0,
                max_bits: 0,
                offset: 0,
                byte_len: 0,
                crc32: 0,
                sum_i128: None,
            },
            payload: Vec::new(),
        };
    };

    let nulls: Vec<bool> = match &bc.valid {
        Some(v) if v[s..e].iter().any(|&ok| !ok) => v[s..e].iter().map(|&ok| !ok).collect(),
        _ => Vec::new(),
    };

    match &bc.data {
        ColData::Int8(v) => {
            let vals: Vec<i64> = (s..e)
                .map(|i| if bc.is_null(i) { 0 } else { v[i] as i64 })
                .collect();
            encode_int_values(&vals, &nulls)
        }
        ColData::Int16(v) => {
            let vals: Vec<i64> = (s..e)
                .map(|i| if bc.is_null(i) { 0 } else { v[i] as i64 })
                .collect();
            encode_int_values(&vals, &nulls)
        }
        ColData::Int32(v) => {
            let vals: Vec<i64> = (s..e)
                .map(|i| if bc.is_null(i) { 0 } else { v[i] as i64 })
                .collect();
            encode_int_values(&vals, &nulls)
        }
        ColData::Int(v) => {
            let vals: Vec<i64> = (s..e)
                .map(|i| if bc.is_null(i) { 0 } else { v[i] })
                .collect();
            encode_int_values(&vals, &nulls)
        }
        ColData::Float(v) => {
            let vals: Vec<f64> = (s..e)
                .map(|i| if bc.is_null(i) { 0.0 } else { v[i] })
                .collect();
            encode_float_values(&vals, &nulls)
        }
        ColData::Str { .. } => {
            encode_text_iter(len, |k| (!bc.is_null(s + k)).then(|| bc.str_at(s + k)))
        }
        ColData::Bool(_) => EncodedCol {
            meta: ColSliceMeta {
                kind: DiskColKind::Other,
                has_nulls: false,
                null_count: 0,
                min_bits: 0,
                max_bits: 0,
                offset: 0,
                byte_len: 0,
                crc32: 0,
                sum_i128: None,
            },
            payload: Vec::new(),
        },
    }
}

fn encode_records_col(records: &[&AmorphicRecord], col_name: &str) -> EncodedCol {
    let n = records.len();
    let (mut ints, mut floats, mut texts, mut other) = (0usize, 0usize, 0usize, false);
    for r in records {
        match r.get(col_name) {
            None | Some(AmorphicValue::Null) => {}
            Some(AmorphicValue::Int(_)) => ints += 1,
            Some(AmorphicValue::Float(_)) => floats += 1,
            Some(AmorphicValue::String(_)) => texts += 1,
            Some(_) => other = true,
        }
    }
    if other || (texts > 0 && ints + floats > 0) {
        return EncodedCol {
            meta: ColSliceMeta {
                kind: DiskColKind::Other,
                has_nulls: false,
                null_count: 0,
                min_bits: 0,
                max_bits: 0,
                offset: 0,
                byte_len: 0,
                crc32: 0,
                sum_i128: None,
            },
            payload: Vec::new(),
        };
    }
    if texts > 0 {
        return encode_text_iter(n, |i| match records[i].get(col_name) {
            Some(AmorphicValue::String(s)) => Some(s.as_str()),
            _ => None,
        });
    }
    if floats > 0 {
        let mut vals = Vec::with_capacity(n);
        let mut nulls = Vec::with_capacity(n);
        for r in records {
            match r.get(col_name) {
                Some(AmorphicValue::Float(f)) => {
                    vals.push(*f);
                    nulls.push(false);
                }
                Some(AmorphicValue::Int(i)) => {
                    vals.push(*i as f64);
                    nulls.push(false);
                }
                _ => {
                    vals.push(0.0);
                    nulls.push(true);
                }
            }
        }
        if !nulls.iter().any(|&b| b) {
            nulls.clear();
        }
        return encode_float_values(&vals, &nulls);
    }
    let mut vals = Vec::with_capacity(n);
    let mut nulls = Vec::with_capacity(n);
    for r in records {
        match r.get(col_name) {
            Some(AmorphicValue::Int(i)) => {
                vals.push(*i);
                nulls.push(false);
            }
            _ => {
                vals.push(0);
                nulls.push(true);
            }
        }
    }
    if !nulls.iter().any(|&b| b) {
        nulls.clear();
    }
    encode_int_values(&vals, &nulls)
}

fn decode_col_payload(
    meta: &ColSliceMeta,
    seg_len: usize,
    raw: &[u8],
    inferred_kind: DiskColKind,
) -> io::Result<Col> {
    if meta.byte_len > 0 && crc32_bytes(raw) != meta.crc32 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "corrupt .jcol column slice (CRC32 mismatch)",
        ));
    }
    match meta.kind {
        DiskColKind::AllNull => match inferred_kind {
            DiskColKind::Text => Ok(Col::Text(vec![NULL_CODE_U32; seg_len], Vec::new())),
            DiskColKind::F64 => Ok(Col::Float(vec![0.0; seg_len], vec![true; seg_len])),
            DiskColKind::Other => Ok(Col::Other),
            _ => Ok(Col::Int(Ints::I8(vec![0; seg_len]), vec![true; seg_len])),
        },
        DiskColKind::Other => Ok(Col::Other),
        DiskColKind::I8 | DiskColKind::I16 | DiskColKind::I32 | DiskColKind::I64 => {
            let null_bytes = if meta.has_nulls {
                seg_len.div_ceil(8)
            } else {
                0
            };
            if raw.len() < null_bytes {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated .jcol null bitmap",
                ));
            }
            let nulls = if meta.has_nulls {
                unpack_nulls(&raw[..null_bytes], seg_len)
            } else {
                Vec::new()
            };
            let body = &raw[null_bytes..];
            let fixed_w = match meta.kind {
                DiskColKind::I8 => 1usize,
                DiskColKind::I16 => 2usize,
                DiskColKind::I32 => 4usize,
                _ => 8usize,
            };
            let ints = if body.len() < seg_len * fixed_w && body.starts_with(b"JFL3\x01") {
                let col = joule_db_query::fastlanes_bitpack::FastLanesCascadeColumn::from_jfl3_bytes(body)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                if col.total_rows != seg_len {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "JFL3 segment row count mismatch",
                    ));
                }
                let decoded = col.decode_all();
                match meta.kind {
                    DiskColKind::I8 => Ints::I8(decoded.into_iter().map(|x| x as i8).collect()),
                    DiskColKind::I16 => Ints::I16(decoded.into_iter().map(|x| x as i16).collect()),
                    DiskColKind::I32 => Ints::I32(decoded.into_iter().map(|x| x as i32).collect()),
                    _ => Ints::I64(decoded),
                }
            } else if body.len() < seg_len * fixed_w && body.starts_with(b"JFL2") {
                if body.len() < 13 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated JFL2 integer header",
                    ));
                }
                let bw = body[4] as usize;
                if bw > 56 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid JFL2 bit_width (>56)",
                    ));
                }
                let lo = i64::from_le_bytes([
                    body[5], body[6], body[7], body[8], body[9], body[10], body[11], body[12],
                ]);
                if bw == 0 {
                    match meta.kind {
                        DiskColKind::I8 => Ints::I8(vec![lo as i8; seg_len]),
                        DiskColKind::I16 => Ints::I16(vec![lo as i16; seg_len]),
                        DiskColKind::I32 => Ints::I32(vec![lo as i32; seg_len]),
                        _ => Ints::I64(vec![lo; seg_len]),
                    }
                } else {
                    let bs = &body[13..];
                    let n_blocks = seg_len >> 10;
                    let tail_len = seg_len & 1023;
                    let blocks_bytes = n_blocks * 128 * bw;
                    let need = blocks_bytes + (tail_len * bw).div_ceil(8) + 8;
                    if bs.len() < need {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "short JFL2 bitstream",
                        ));
                    }
                    let mask: u64 = (1u64 << bw) - 1;
                    let lane_stride = 16 * bw;
                    macro_rules! unpack_jfl2 {
                        ($ty:ty) => {{
                            let mut v = vec![0 as $ty; seg_len];
                            for blk in 0..n_blocks {
                                let b_base = blk * (128 * bw);
                                let l0 = b_base;
                                let l1 = l0 + lane_stride;
                                let l2 = l1 + lane_stride;
                                let l3 = l2 + lane_stride;
                                let l4 = l3 + lane_stride;
                                let l5 = l4 + lane_stride;
                                let l6 = l5 + lane_stride;
                                let l7 = l6 + lane_stride;
                                let out_blk = &mut v[(blk << 10)..((blk + 1) << 10)];
                                if bw == 8 {
                                    let s0 = &bs[l0..l0 + 128];
                                    let s1 = &bs[l1..l1 + 128];
                                    let s2 = &bs[l2..l2 + 128];
                                    let s3 = &bs[l3..l3 + 128];
                                    let s4 = &bs[l4..l4 + 128];
                                    let s5 = &bs[l5..l5 + 128];
                                    let s6 = &bs[l6..l6 + 128];
                                    let s7 = &bs[l7..l7 + 128];
                                    for (s, dst8) in out_blk.chunks_exact_mut(8).enumerate() {
                                        dst8[0] = lo.wrapping_add(s0[s] as i64) as $ty;
                                        dst8[1] = lo.wrapping_add(s1[s] as i64) as $ty;
                                        dst8[2] = lo.wrapping_add(s2[s] as i64) as $ty;
                                        dst8[3] = lo.wrapping_add(s3[s] as i64) as $ty;
                                        dst8[4] = lo.wrapping_add(s4[s] as i64) as $ty;
                                        dst8[5] = lo.wrapping_add(s5[s] as i64) as $ty;
                                        dst8[6] = lo.wrapping_add(s6[s] as i64) as $ty;
                                        dst8[7] = lo.wrapping_add(s7[s] as i64) as $ty;
                                    }
                                } else if bw == 16 {
                                    let s0 = &bs[l0..l0 + 256];
                                    let s1 = &bs[l1..l1 + 256];
                                    let s2 = &bs[l2..l2 + 256];
                                    let s3 = &bs[l3..l3 + 256];
                                    let s4 = &bs[l4..l4 + 256];
                                    let s5 = &bs[l5..l5 + 256];
                                    let s6 = &bs[l6..l6 + 256];
                                    let s7 = &bs[l7..l7 + 256];
                                    for (s, dst8) in out_blk.chunks_exact_mut(8).enumerate() {
                                        let bo = s << 1;
                                        dst8[0] = lo
                                            .wrapping_add(
                                                u16::from_le_bytes([s0[bo], s0[bo + 1]]) as i64
                                            ) as $ty;
                                        dst8[1] = lo
                                            .wrapping_add(
                                                u16::from_le_bytes([s1[bo], s1[bo + 1]]) as i64
                                            ) as $ty;
                                        dst8[2] = lo
                                            .wrapping_add(
                                                u16::from_le_bytes([s2[bo], s2[bo + 1]]) as i64
                                            ) as $ty;
                                        dst8[3] = lo
                                            .wrapping_add(
                                                u16::from_le_bytes([s3[bo], s3[bo + 1]]) as i64
                                            ) as $ty;
                                        dst8[4] = lo
                                            .wrapping_add(
                                                u16::from_le_bytes([s4[bo], s4[bo + 1]]) as i64
                                            ) as $ty;
                                        dst8[5] = lo
                                            .wrapping_add(
                                                u16::from_le_bytes([s5[bo], s5[bo + 1]]) as i64
                                            ) as $ty;
                                        dst8[6] = lo
                                            .wrapping_add(
                                                u16::from_le_bytes([s6[bo], s6[bo + 1]]) as i64
                                            ) as $ty;
                                        dst8[7] = lo
                                            .wrapping_add(
                                                u16::from_le_bytes([s7[bo], s7[bo + 1]]) as i64
                                            ) as $ty;
                                    }
                                } else {
                                    let win = lane_stride + 8;
                                    let s0 = &bs[l0..l0 + win];
                                    let s1 = &bs[l1..l1 + win];
                                    let s2 = &bs[l2..l2 + win];
                                    let s3 = &bs[l3..l3 + win];
                                    let s4 = &bs[l4..l4 + win];
                                    let s5 = &bs[l5..l5 + win];
                                    let s6 = &bs[l6..l6 + win];
                                    let s7 = &bs[l7..l7 + win];
                                    let mut bit_pos = 0usize;
                                    for dst8 in out_blk.chunks_exact_mut(8) {
                                        let bo = (bit_pos >> 3).min(lane_stride);
                                        let sh = (bit_pos & 7) as u32;
                                        let w0 = (read_u64_le_at(s0, bo) >> sh) & mask;
                                        let w1 = (read_u64_le_at(s1, bo) >> sh) & mask;
                                        let w2 = (read_u64_le_at(s2, bo) >> sh) & mask;
                                        let w3 = (read_u64_le_at(s3, bo) >> sh) & mask;
                                        let w4 = (read_u64_le_at(s4, bo) >> sh) & mask;
                                        let w5 = (read_u64_le_at(s5, bo) >> sh) & mask;
                                        let w6 = (read_u64_le_at(s6, bo) >> sh) & mask;
                                        let w7 = (read_u64_le_at(s7, bo) >> sh) & mask;
                                        dst8[0] = lo.wrapping_add(w0 as i64) as $ty;
                                        dst8[1] = lo.wrapping_add(w1 as i64) as $ty;
                                        dst8[2] = lo.wrapping_add(w2 as i64) as $ty;
                                        dst8[3] = lo.wrapping_add(w3 as i64) as $ty;
                                        dst8[4] = lo.wrapping_add(w4 as i64) as $ty;
                                        dst8[5] = lo.wrapping_add(w5 as i64) as $ty;
                                        dst8[6] = lo.wrapping_add(w6 as i64) as $ty;
                                        dst8[7] = lo.wrapping_add(w7 as i64) as $ty;
                                        bit_pos += bw;
                                    }
                                }
                            }
                            let mut bit_pos = 0usize;
                            let tail_v_base = n_blocks << 10;
                            for t in 0..tail_len {
                                let b = blocks_bytes + (bit_pos >> 3);
                                let sh = (bit_pos & 7) as u32;
                                let w = (read_u64_le_at(bs, b) >> sh) & mask;
                                v[tail_v_base + t] = lo.wrapping_add(w as i64) as $ty;
                                bit_pos += bw;
                            }
                            v
                        }};
                    }
                    match meta.kind {
                        DiskColKind::I8 => Ints::I8(unpack_jfl2!(i8)),
                        DiskColKind::I16 => Ints::I16(unpack_jfl2!(i16)),
                        DiskColKind::I32 => Ints::I32(unpack_jfl2!(i32)),
                        _ => Ints::I64(unpack_jfl2!(i64)),
                    }
                }
            } else if body.len() < seg_len * fixed_w && body.starts_with(b"JFL1") {
                if body.len() < 13 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated JFL1 integer header",
                    ));
                }
                let bw = body[4] as usize;
                if bw > 56 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid JFL1 bit_width (>56)",
                    ));
                }
                let lo = i64::from_le_bytes([
                    body[5], body[6], body[7], body[8], body[9], body[10], body[11], body[12],
                ]);
                if bw == 0 {
                    match meta.kind {
                        DiskColKind::I8 => Ints::I8(vec![lo as i8; seg_len]),
                        DiskColKind::I16 => Ints::I16(vec![lo as i16; seg_len]),
                        DiskColKind::I32 => Ints::I32(vec![lo as i32; seg_len]),
                        _ => Ints::I64(vec![lo; seg_len]),
                    }
                } else {
                    let bs = &body[13..];
                    let need = (seg_len * bw).div_ceil(8) + 8;
                    if bs.len() < need {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "short JFL1 bitstream",
                        ));
                    }
                    let mask: u64 = (1u64 << bw) - 1;
                    let mut bit_pos = 0usize;
                    match meta.kind {
                        DiskColKind::I8 => {
                            let mut v = Vec::with_capacity(seg_len);
                            for _ in 0..seg_len {
                                let b = bit_pos >> 3;
                                let s = (bit_pos & 7) as u32;
                                let w = u64::from_le_bytes([
                                    bs[b],
                                    bs[b + 1],
                                    bs[b + 2],
                                    bs[b + 3],
                                    bs[b + 4],
                                    bs[b + 5],
                                    bs[b + 6],
                                    bs[b + 7],
                                ]);
                                v.push(lo.wrapping_add(((w >> s) & mask) as i64) as i8);
                                bit_pos += bw;
                            }
                            Ints::I8(v)
                        }
                        DiskColKind::I16 => {
                            let mut v = Vec::with_capacity(seg_len);
                            for _ in 0..seg_len {
                                let b = bit_pos >> 3;
                                let s = (bit_pos & 7) as u32;
                                let w = u64::from_le_bytes([
                                    bs[b],
                                    bs[b + 1],
                                    bs[b + 2],
                                    bs[b + 3],
                                    bs[b + 4],
                                    bs[b + 5],
                                    bs[b + 6],
                                    bs[b + 7],
                                ]);
                                v.push(lo.wrapping_add(((w >> s) & mask) as i64) as i16);
                                bit_pos += bw;
                            }
                            Ints::I16(v)
                        }
                        DiskColKind::I32 => {
                            let mut v = Vec::with_capacity(seg_len);
                            for _ in 0..seg_len {
                                let b = bit_pos >> 3;
                                let s = (bit_pos & 7) as u32;
                                let w = u64::from_le_bytes([
                                    bs[b],
                                    bs[b + 1],
                                    bs[b + 2],
                                    bs[b + 3],
                                    bs[b + 4],
                                    bs[b + 5],
                                    bs[b + 6],
                                    bs[b + 7],
                                ]);
                                v.push(lo.wrapping_add(((w >> s) & mask) as i64) as i32);
                                bit_pos += bw;
                            }
                            Ints::I32(v)
                        }
                        _ => {
                            let mut v = Vec::with_capacity(seg_len);
                            for _ in 0..seg_len {
                                let b = bit_pos >> 3;
                                let s = (bit_pos & 7) as u32;
                                let w = u64::from_le_bytes([
                                    bs[b],
                                    bs[b + 1],
                                    bs[b + 2],
                                    bs[b + 3],
                                    bs[b + 4],
                                    bs[b + 5],
                                    bs[b + 6],
                                    bs[b + 7],
                                ]);
                                v.push(lo.wrapping_add(((w >> s) & mask) as i64));
                                bit_pos += bw;
                            }
                            Ints::I64(v)
                        }
                    }
                }
            } else {
                match meta.kind {
                    DiskColKind::I8 => {
                        if body.len() < seg_len {
                            return Err(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "short i8 slice",
                            ));
                        }
                        Ints::I8(body[..seg_len].iter().map(|&b| b as i8).collect())
                    }
                    DiskColKind::I16 => {
                        if body.len() < seg_len * 2 {
                            return Err(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "short i16 slice",
                            ));
                        }
                        let mut v = Vec::with_capacity(seg_len);
                        for ch in body[..seg_len * 2].chunks_exact(2) {
                            v.push(i16::from_le_bytes([ch[0], ch[1]]));
                        }
                        Ints::I16(v)
                    }
                    DiskColKind::I32 => {
                        if body.len() < seg_len * 4 {
                            return Err(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "short i32 slice",
                            ));
                        }
                        let mut v = Vec::with_capacity(seg_len);
                        for ch in body[..seg_len * 4].chunks_exact(4) {
                            v.push(i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                        }
                        Ints::I32(v)
                    }
                    _ => {
                        if body.len() < seg_len * 8 {
                            return Err(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "short i64 slice",
                            ));
                        }
                        let mut v = Vec::with_capacity(seg_len);
                        for ch in body[..seg_len * 8].chunks_exact(8) {
                            v.push(i64::from_le_bytes([
                                ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                            ]));
                        }
                        Ints::I64(v)
                    }
                }
            };
            Ok(Col::Int(ints, nulls))
        }
        DiskColKind::F64 => {
            let null_bytes = if meta.has_nulls {
                seg_len.div_ceil(8)
            } else {
                0
            };
            if raw.len() < null_bytes {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short f64 null bitmap",
                ));
            }
            let nulls = if meta.has_nulls {
                unpack_nulls(&raw[..null_bytes], seg_len)
            } else {
                Vec::new()
            };
            let body = &raw[null_bytes..];
            let v = if body.len() < seg_len * 8 && body.starts_with(b"ALP1") {
                let dec = AlpCodec::decode(body)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
                if dec.len() != seg_len {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "ALP decoded length mismatch",
                    ));
                }
                dec
            } else {
                if body.len() < seg_len * 8 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "short f64 slice",
                    ));
                }
                let mut v = Vec::with_capacity(seg_len);
                for ch in body[..seg_len * 8].chunks_exact(8) {
                    v.push(f64::from_le_bytes([
                        ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                    ]));
                }
                v
            };
            Ok(Col::Float(v, nulls))
        }
        DiskColKind::Text => {
            if raw.len() < 9 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short text header",
                ));
            }
            let dict_len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
            let raw_cw = raw[4];
            let is_fsst = (raw_cw & TEXT_FLAG_FSST) != 0;
            let code_width = raw_cw & 0x7F;
            let (fsst_opt, offs_start) = if is_fsst {
                let (ft, next_pos) = FsstTable::from_slice(raw, 5)?;
                (Some(ft), next_pos)
            } else {
                (None, 5usize)
            };
            let offs_end = offs_start + (dict_len + 1) * 4;
            if raw.len() < offs_end {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short text offsets",
                ));
            }
            let mut offs = Vec::with_capacity(dict_len + 1);
            for ch in raw[offs_start..offs_end].chunks_exact(4) {
                offs.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as usize);
            }
            let arena_len = *offs.last().unwrap_or(&0);
            let arena_end = offs_end + arena_len;
            if raw.len() < arena_end {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short text arena",
                ));
            }
            let arena = &raw[offs_end..arena_end];
            let mut dict = Vec::with_capacity(dict_len);
            if let Some(ref ft) = fsst_opt {
                let mut scratch = Vec::with_capacity(64);
                for i in 0..dict_len {
                    let (a, b) = (offs[i], offs[i + 1]);
                    if b < a || b > arena.len() {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "invalid FSST text dictionary offset",
                        ));
                    }
                    ft.decode_into(&arena[a..b], &mut scratch)?;
                    let s = std::str::from_utf8(&scratch)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    dict.push(Arc::from(s));
                }
            } else {
                for i in 0..dict_len {
                    let (a, b) = (offs[i], offs[i + 1]);
                    if b < a || b > arena.len() {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "invalid text dictionary offset",
                        ));
                    }
                    let s = std::str::from_utf8(&arena[a..b])
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    dict.push(Arc::from(s));
                }
            }
            let codes_raw = &raw[arena_end..];
            let mut codes = Vec::with_capacity(seg_len);
            match code_width {
                1 => {
                    if codes_raw.len() < seg_len {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "short u8 text codes",
                        ));
                    }
                    for &b in &codes_raw[..seg_len] {
                        codes.push(if b == 0xFF { NULL_CODE_U32 } else { b as u32 });
                    }
                }
                2 => {
                    if codes_raw.len() < seg_len * 2 {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "short u16 text codes",
                        ));
                    }
                    for ch in codes_raw[..seg_len * 2].chunks_exact(2) {
                        let u = u16::from_le_bytes([ch[0], ch[1]]);
                        codes.push(if u == 0xFFFF { NULL_CODE_U32 } else { u as u32 });
                    }
                }
                _ => {
                    if codes_raw.len() < seg_len * 4 {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "short u32 text codes",
                        ));
                    }
                    for ch in codes_raw[..seg_len * 4].chunks_exact(4) {
                        codes.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                    }
                }
            }
            Ok(Col::Text(codes, dict))
        }
    }
}

/// Sparse row-selected decoder for `.jcol` `F64` (`ALP1`), `Int` (`JFL1` / fixed-width),
/// and `Text` (dictionary + `FSST`) slices when `sel.len() * 4 <= seg_len` (`<= 25%` selectivity)!
/// Avoids decoding `262,144` `ALP1` floats, `JFL1` integers, or `100,000+` `Arc<str>` strings
/// when only `100..65,536` rows survived `WHERE` or `KeyIn` semi-join filters.
fn decode_col_payload_selected(
    meta: &ColSliceMeta,
    seg_len: usize,
    raw: &[u8],
    inferred_kind: DiskColKind,
    sel: Option<&[u32]>,
) -> io::Result<Col> {
    let Some(rows) = sel.filter(|s| s.len().saturating_mul(4) <= seg_len) else {
        return decode_col_payload(meta, seg_len, raw, inferred_kind);
    };
    if meta.kind == DiskColKind::Other {
        return Ok(Col::Other);
    }
    if meta.byte_len == 0 || meta.kind == DiskColKind::AllNull {
        return decode_col_payload(meta, seg_len, raw, inferred_kind);
    }
    // Check fallback conditions BEFORE running `crc32_bytes(raw)` so `decode_col_payload` never hashes `raw` twice!
    if meta.kind == DiskColKind::Text && (rows.len() > 32_768 || rows.len().saturating_mul(4) > seg_len)
    {
        return decode_col_payload(meta, seg_len, raw, inferred_kind);
    }
    if meta.byte_len > 0 && crc32_bytes(raw) != meta.crc32 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "corrupt .jcol slice (CRC32 mismatch)",
        ));
    }

    match meta.kind {
        DiskColKind::F64 => {
            let null_bytes = if meta.has_nulls {
                seg_len.div_ceil(8)
            } else {
                0
            };
            if raw.len() < null_bytes {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short f64 null bitmap",
                ));
            }
            let nulls = if meta.has_nulls {
                unpack_nulls(&raw[..null_bytes], seg_len)
            } else {
                Vec::new()
            };
            let body = &raw[null_bytes..];
            let v = if body.len() < seg_len * 8 && body.starts_with(b"ALP1") {
                let dec = AlpCodec::decode_selected(body, rows)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
                if dec.len() != seg_len {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "ALP selected decoded length mismatch",
                    ));
                }
                dec
            } else {
                if body.len() < seg_len * 8 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "short f64 slice",
                    ));
                }
                let mut v = vec![0.0f64; seg_len];
                for &ri_u32 in rows {
                    let ri = ri_u32 as usize;
                    if ri < seg_len {
                        let o = ri * 8;
                        v[ri] = f64::from_le_bytes([
                            body[o],
                            body[o + 1],
                            body[o + 2],
                            body[o + 3],
                            body[o + 4],
                            body[o + 5],
                            body[o + 6],
                            body[o + 7],
                        ]);
                    }
                }
                v
            };
            return Ok(Col::Float(v, nulls));
        }
        DiskColKind::I8 | DiskColKind::I16 | DiskColKind::I32 | DiskColKind::I64 => {
            let null_bytes = if meta.has_nulls {
                seg_len.div_ceil(8)
            } else {
                0
            };
            if raw.len() < null_bytes {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short int null bitmap",
                ));
            }
            let body = &raw[null_bytes..];
            let fixed_w: usize = match meta.kind {
                DiskColKind::I8 => 1,
                DiskColKind::I16 => 2,
                DiskColKind::I32 => 4,
                _ => 8,
            };
            let nulls = if meta.has_nulls {
                unpack_nulls(&raw[..null_bytes], seg_len)
            } else {
                Vec::new()
            };
            let ints = if body.len() < seg_len * fixed_w && body.starts_with(b"JFL3\x01") {
                let col = joule_db_query::fastlanes_bitpack::FastLanesCascadeColumn::from_jfl3_bytes(body)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                if col.total_rows != seg_len {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "JFL3 segment row count mismatch",
                    ));
                }
                let decoded = col.decode_selected(rows);
                match meta.kind {
                    DiskColKind::I8 => Ints::I8(decoded.into_iter().map(|x| x as i8).collect()),
                    DiskColKind::I16 => Ints::I16(decoded.into_iter().map(|x| x as i16).collect()),
                    DiskColKind::I32 => Ints::I32(decoded.into_iter().map(|x| x as i32).collect()),
                    _ => Ints::I64(decoded),
                }
            } else if body.len() < seg_len * fixed_w && body.starts_with(b"JFL2") {
                // O(|rows|) direct 8-lane FOR random-access decode for `JFL2` (`<= 25%` selectivity)!
                if body.len() < 13 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated JFL2 integer header",
                    ));
                }
                let bw = body[4] as usize;
                if bw > 56 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid JFL2 bit_width (>56)",
                    ));
                }
                let lo = i64::from_le_bytes([
                    body[5], body[6], body[7], body[8], body[9], body[10], body[11], body[12],
                ]);
                if bw == 0 {
                    match meta.kind {
                        DiskColKind::I8 => Ints::I8(vec![lo as i8; seg_len]),
                        DiskColKind::I16 => Ints::I16(vec![lo as i16; seg_len]),
                        DiskColKind::I32 => Ints::I32(vec![lo as i32; seg_len]),
                        _ => Ints::I64(vec![lo; seg_len]),
                    }
                } else {
                    let bs = &body[13..];
                    let n_blocks = seg_len >> 10;
                    let tail_len = seg_len & 1023;
                    let blocks_rows = n_blocks << 10;
                    let blocks_bytes = n_blocks * 128 * bw;
                    let need = blocks_bytes + (tail_len * bw).div_ceil(8) + 8;
                    if bs.len() < need {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "short JFL2 bitstream",
                        ));
                    }
                    let mask: u64 = (1u64 << bw) - 1;
                    let lane_stride = 16 * bw;
                    macro_rules! unpack_jfl2_sel {
                        ($ty:ty) => {{
                            let mut v = vec![0 as $ty; seg_len];
                            if bw == 8 {
                                for &ri_u32 in rows {
                                    let ri = ri_u32 as usize;
                                    if ri < blocks_rows {
                                        let blk = ri >> 10;
                                        let in_blk = ri & 1023;
                                        let lane = in_blk & 7;
                                        let step = in_blk >> 3;
                                        let off = blk * 1024 + lane * 128 + step;
                                        v[ri] = lo.wrapping_add(bs[off] as i64) as $ty;
                                    } else if ri < seg_len {
                                        let t = ri - blocks_rows;
                                        v[ri] =
                                            lo.wrapping_add(bs[blocks_bytes + t] as i64) as $ty;
                                    }
                                }
                            } else if bw == 16 {
                                for &ri_u32 in rows {
                                    let ri = ri_u32 as usize;
                                    if ri < blocks_rows {
                                        let blk = ri >> 10;
                                        let in_blk = ri & 1023;
                                        let lane = in_blk & 7;
                                        let step = in_blk >> 3;
                                        let off = blk * 2048 + lane * 256 + (step << 1);
                                        let u = u16::from_le_bytes([bs[off], bs[off + 1]]);
                                        v[ri] = lo.wrapping_add(u as i64) as $ty;
                                    } else if ri < seg_len {
                                        let off = blocks_bytes + ((ri - blocks_rows) << 1);
                                        let u = u16::from_le_bytes([bs[off], bs[off + 1]]);
                                        v[ri] = lo.wrapping_add(u as i64) as $ty;
                                    }
                                }
                            } else {
                                let blk_stride = 128 * bw;
                                for &ri_u32 in rows {
                                    let ri = ri_u32 as usize;
                                    if ri < blocks_rows {
                                        let blk = ri >> 10;
                                        let in_blk = ri & 1023;
                                        let lane = in_blk & 7;
                                        let step = in_blk >> 3;
                                        let bit_pos = step * bw;
                                        let b =
                                            blk * blk_stride + lane * lane_stride + (bit_pos >> 3);
                                        let sh = (bit_pos & 7) as u32;
                                        let w = (read_u64_le_at(bs, b) >> sh) & mask;
                                        v[ri] = lo.wrapping_add(w as i64) as $ty;
                                    } else if ri < seg_len {
                                        let bit_pos = (ri - blocks_rows) * bw;
                                        let b = blocks_bytes + (bit_pos >> 3);
                                        let sh = (bit_pos & 7) as u32;
                                        let w = (read_u64_le_at(bs, b) >> sh) & mask;
                                        v[ri] = lo.wrapping_add(w as i64) as $ty;
                                    }
                                }
                            }
                            v
                        }};
                    }
                    match meta.kind {
                        DiskColKind::I8 => Ints::I8(unpack_jfl2_sel!(i8)),
                        DiskColKind::I16 => Ints::I16(unpack_jfl2_sel!(i16)),
                        DiskColKind::I32 => Ints::I32(unpack_jfl2_sel!(i32)),
                        _ => Ints::I64(unpack_jfl2_sel!(i64)),
                    }
                }
            } else if body.len() < seg_len * fixed_w && body.starts_with(b"JFL1") {
                if body.len() < 13 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated JFL1 integer header",
                    ));
                }
                let bw = body[4] as usize;
                if bw > 56 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid JFL1 bit_width (>56)",
                    ));
                }
                let lo = i64::from_le_bytes([
                    body[5], body[6], body[7], body[8], body[9], body[10], body[11], body[12],
                ]);
                if bw == 0 {
                    match meta.kind {
                        DiskColKind::I8 => Ints::I8(vec![lo as i8; seg_len]),
                        DiskColKind::I16 => Ints::I16(vec![lo as i16; seg_len]),
                        DiskColKind::I32 => Ints::I32(vec![lo as i32; seg_len]),
                        _ => Ints::I64(vec![lo; seg_len]),
                    }
                } else {
                    let bs = &body[13..];
                    let need = (seg_len * bw).div_ceil(8) + 8;
                    if bs.len() < need {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "short JFL1 bitstream",
                        ));
                    }
                    let mask: u64 = (1u64 << bw) - 1;
                    match meta.kind {
                        DiskColKind::I8 => {
                            let mut v = vec![0i8; seg_len];
                            for &ri_u32 in rows {
                                let ri = ri_u32 as usize;
                                if ri < seg_len {
                                    let bit_pos = ri * bw;
                                    let b = bit_pos >> 3;
                                    let s = (bit_pos & 7) as u32;
                                    let w = u64::from_le_bytes([
                                        bs[b],
                                        bs[b + 1],
                                        bs[b + 2],
                                        bs[b + 3],
                                        bs[b + 4],
                                        bs[b + 5],
                                        bs[b + 6],
                                        bs[b + 7],
                                    ]);
                                    v[ri] = lo.wrapping_add(((w >> s) & mask) as i64) as i8;
                                }
                            }
                            Ints::I8(v)
                        }
                        DiskColKind::I16 => {
                            let mut v = vec![0i16; seg_len];
                            for &ri_u32 in rows {
                                let ri = ri_u32 as usize;
                                if ri < seg_len {
                                    let bit_pos = ri * bw;
                                    let b = bit_pos >> 3;
                                    let s = (bit_pos & 7) as u32;
                                    let w = u64::from_le_bytes([
                                        bs[b],
                                        bs[b + 1],
                                        bs[b + 2],
                                        bs[b + 3],
                                        bs[b + 4],
                                        bs[b + 5],
                                        bs[b + 6],
                                        bs[b + 7],
                                    ]);
                                    v[ri] = lo.wrapping_add(((w >> s) & mask) as i64) as i16;
                                }
                            }
                            Ints::I16(v)
                        }
                        DiskColKind::I32 => {
                            let mut v = vec![0i32; seg_len];
                            for &ri_u32 in rows {
                                let ri = ri_u32 as usize;
                                if ri < seg_len {
                                    let bit_pos = ri * bw;
                                    let b = bit_pos >> 3;
                                    let s = (bit_pos & 7) as u32;
                                    let w = u64::from_le_bytes([
                                        bs[b],
                                        bs[b + 1],
                                        bs[b + 2],
                                        bs[b + 3],
                                        bs[b + 4],
                                        bs[b + 5],
                                        bs[b + 6],
                                        bs[b + 7],
                                    ]);
                                    v[ri] = lo.wrapping_add(((w >> s) & mask) as i64) as i32;
                                }
                            }
                            Ints::I32(v)
                        }
                        _ => {
                            let mut v = vec![0i64; seg_len];
                            for &ri_u32 in rows {
                                let ri = ri_u32 as usize;
                                if ri < seg_len {
                                    let bit_pos = ri * bw;
                                    let b = bit_pos >> 3;
                                    let s = (bit_pos & 7) as u32;
                                    let w = u64::from_le_bytes([
                                        bs[b],
                                        bs[b + 1],
                                        bs[b + 2],
                                        bs[b + 3],
                                        bs[b + 4],
                                        bs[b + 5],
                                        bs[b + 6],
                                        bs[b + 7],
                                    ]);
                                    v[ri] = lo.wrapping_add(((w >> s) & mask) as i64);
                                }
                            }
                            Ints::I64(v)
                        }
                    }
                }
            } else {
                if body.len() < seg_len * fixed_w {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "short fixed int slice",
                    ));
                }
                match meta.kind {
                    DiskColKind::I8 => {
                        let mut v = vec![0i8; seg_len];
                        for &ri_u32 in rows {
                            let ri = ri_u32 as usize;
                            if ri < seg_len {
                                v[ri] = body[ri] as i8;
                            }
                        }
                        Ints::I8(v)
                    }
                    DiskColKind::I16 => {
                        let mut v = vec![0i16; seg_len];
                        for &ri_u32 in rows {
                            let ri = ri_u32 as usize;
                            if ri < seg_len {
                                let o = ri * 2;
                                v[ri] = i16::from_le_bytes([body[o], body[o + 1]]);
                            }
                        }
                        Ints::I16(v)
                    }
                    DiskColKind::I32 => {
                        let mut v = vec![0i32; seg_len];
                        for &ri_u32 in rows {
                            let ri = ri_u32 as usize;
                            if ri < seg_len {
                                let o = ri * 4;
                                v[ri] = i32::from_le_bytes([
                                    body[o],
                                    body[o + 1],
                                    body[o + 2],
                                    body[o + 3],
                                ]);
                            }
                        }
                        Ints::I32(v)
                    }
                    _ => {
                        let mut v = vec![0i64; seg_len];
                        for &ri_u32 in rows {
                            let ri = ri_u32 as usize;
                            if ri < seg_len {
                                let o = ri * 8;
                                v[ri] = i64::from_le_bytes([
                                    body[o],
                                    body[o + 1],
                                    body[o + 2],
                                    body[o + 3],
                                    body[o + 4],
                                    body[o + 5],
                                    body[o + 6],
                                    body[o + 7],
                                ]);
                            }
                        }
                        Ints::I64(v)
                    }
                }
            };
            return Ok(Col::Int(ints, nulls));
        }
        DiskColKind::AllNull => {
            return decode_col_payload(meta, seg_len, raw, inferred_kind);
        }
        DiskColKind::Text | DiskColKind::Other => {}
    }

    if rows.len() > 32_768 || rows.len().saturating_mul(4) > seg_len {
        return decode_col_payload(meta, seg_len, raw, inferred_kind);
    }
    if raw.len() < 9 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "short text header",
        ));
    }
    let dict_len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
    let raw_cw = raw[4];
    let is_fsst = (raw_cw & TEXT_FLAG_FSST) != 0;
    let code_width = raw_cw & 0x7F;
    let (fsst_opt, offs_start) = if is_fsst {
        let (ft, next_pos) = FsstTable::from_slice(raw, 5)?;
        (Some(ft), next_pos)
    } else {
        (None, 5usize)
    };
    let offs_end = offs_start + (dict_len + 1) * 4;
    if raw.len() < offs_end {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "short text offsets",
        ));
    }
    let arena_len = u32::from_le_bytes([
        raw[offs_end - 4],
        raw[offs_end - 3],
        raw[offs_end - 2],
        raw[offs_end - 1],
    ]) as usize;
    let arena_end = offs_end + arena_len;
    if raw.len() < arena_end {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "short text arena",
        ));
    }
    let arena = &raw[offs_end..arena_end];
    let codes_raw = &raw[arena_end..];
    let need_code_bytes = match code_width {
        1 => seg_len,
        2 => seg_len * 2,
        _ => seg_len * 4,
    };
    if codes_raw.len() < need_code_bytes {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "short selected text codes",
        ));
    }

    let mut codes = vec![NULL_CODE_U32; seg_len];
    let mut compact_dict: Vec<Arc<str>> = Vec::with_capacity(rows.len().min(dict_len));
    let mut fsst_scratch = Vec::new();
    let use_flat_remap = dict_len <= 65_536;
    let mut flat_remap: Vec<u32> = if use_flat_remap {
        vec![u32::MAX; dict_len]
    } else {
        Vec::new()
    };
    let mut remap: rustc_hash::FxHashMap<u32, u32> = if use_flat_remap {
        rustc_hash::FxHashMap::default()
    } else {
        rustc_hash::FxHashMap::with_capacity_and_hasher(
            rows.len().min(dict_len),
            Default::default(),
        )
    };

    for &ri_u32 in rows {
        let ri = ri_u32 as usize;
        if ri >= seg_len {
            continue;
        }
        let orig_c = match code_width {
            1 => {
                let b = codes_raw[ri];
                if b == 0xFF { NULL_CODE_U32 } else { b as u32 }
            }
            2 => {
                let o = ri * 2;
                let u = u16::from_le_bytes([codes_raw[o], codes_raw[o + 1]]);
                if u == 0xFFFF { NULL_CODE_U32 } else { u as u32 }
            }
            _ => {
                let o = ri * 4;
                u32::from_le_bytes([
                    codes_raw[o],
                    codes_raw[o + 1],
                    codes_raw[o + 2],
                    codes_raw[o + 3],
                ])
            }
        };
        if orig_c == NULL_CODE_U32 {
            codes[ri] = NULL_CODE_U32;
            continue;
        }
        let ci = orig_c as usize;
        if use_flat_remap && ci < flat_remap.len() {
            let cached = flat_remap[ci];
            if cached != u32::MAX {
                codes[ri] = cached;
                continue;
            }
        } else if let Some(&nc) = remap.get(&orig_c) {
            codes[ri] = nc;
            continue;
        }
        let di = orig_c as usize;
        if di >= dict_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "text dictionary code out of bounds",
            ));
        }
        let oa = offs_start + di * 4;
        let a = u32::from_le_bytes([raw[oa], raw[oa + 1], raw[oa + 2], raw[oa + 3]]) as usize;
        let b = u32::from_le_bytes([raw[oa + 4], raw[oa + 5], raw[oa + 6], raw[oa + 7]]) as usize;
        if b < a || b > arena.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid text dictionary offset",
            ));
        }
        let arc_s: Arc<str> = if let Some(ref ft) = fsst_opt {
            ft.decode_into(&arena[a..b], &mut fsst_scratch)?;
            let s = std::str::from_utf8(&fsst_scratch)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            Arc::from(s)
        } else {
            let s = std::str::from_utf8(&arena[a..b])
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            Arc::from(s)
        };
        let nc = compact_dict.len() as u32;
        compact_dict.push(arc_s);
        if use_flat_remap && di < flat_remap.len() {
            flat_remap[di] = nc;
        } else {
            remap.insert(orig_c, nc);
        }
        codes[ri] = nc;
    }
    Ok(Col::Text(codes, compact_dict))
}

fn write_segment_file_raw(
    dir: &Path,
    seq: u64,
    first_id: u64,
    len: u32,
    col_order: &[String],
    mut encoded: Vec<EncodedCol>,
    sync_data: bool,
) -> io::Result<()> {
    let fname = format!("seg_{seq:06}.jcol");
    let tmp_path = dir.join(format!("seg_{seq:06}.jcol.tmp"));
    let final_path = dir.join(&fname);

    {
        let f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp_path)?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);
        w.write_all(SEG_MAGIC_HEAD)?;
        let mut cursor = SEG_MAGIC_HEAD.len() as u64;
        for ec in &mut encoded {
            ec.meta.offset = cursor;
            ec.meta.byte_len = ec.payload.len() as u32;
            if !ec.payload.is_empty() {
                w.write_all(&ec.payload)?;
                cursor += ec.payload.len() as u32 as u64;
            }
            ec.payload = Vec::new();
        }
        let cols: Vec<ColSliceMeta> = encoded.into_iter().map(|e| e.meta).collect();
        let footer = SegmentFooter {
            seq,
            first_id,
            len,
            col_names: col_order.to_vec(),
            cols,
        };
        let footer_bytes = serde_json::to_vec(&footer)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let footer_crc = crc32_bytes(&footer_bytes);
        w.write_all(&footer_bytes)?;
        w.write_all(&(footer_bytes.len() as u32).to_le_bytes())?;
        w.write_all(&footer_crc.to_le_bytes())?;
        w.write_all(SEG_MAGIC_FOOT)?;
        w.flush()?;
        let inner = w.into_inner().map_err(|e| e.into_error())?;
        if sync_data {
            inner.sync_data()?;
        }
    }
    fs::rename(&tmp_path, &final_path)?;
    Ok(())
}

fn write_segment_file(
    dir: &Path,
    seq: u64,
    first_id: u64,
    len: u32,
    col_order: &[String],
    encoded: Vec<EncodedCol>,
    sync_data: bool,
) -> io::Result<(String, SegmentMeta)> {
    write_segment_file_raw(dir, seq, first_id, len, col_order, encoded, sync_data)?;
    let fname = format!("seg_{seq:06}.jcol");
    let final_path = dir.join(&fname);
    let footer = read_segment_footer(&final_path)?;
    Ok((
        fname,
        SegmentMeta {
            seq: footer.seq,
            first_id: footer.first_id,
            len: footer.len,
            path: final_path,
            cols: footer.cols,
        },
    ))
}

fn read_segment_footer(path: &Path) -> io::Result<SegmentFooter> {
    let mut f = File::open(path)?;
    let file_len = f.metadata()?.len();
    if file_len < 20 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "file too small for .jcol",
        ));
    }
    let mut tail = [0u8; 12];
    f.seek(SeekFrom::End(-12))?;
    f.read_exact(&mut tail)?;
    if &tail[8..12] != SEG_MAGIC_FOOT {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "missing JCL1 footer magic",
        ));
    }
    let footer_len = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]) as u64;
    let footer_crc = u32::from_le_bytes([tail[4], tail[5], tail[6], tail[7]]);
    if footer_len + 20 > file_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid .jcol footer length",
        ));
    }
    f.seek(SeekFrom::End(-(12 + footer_len as i64)))?;
    let mut buf = vec![0u8; footer_len as usize];
    f.read_exact(&mut buf)?;
    if crc32_bytes(&buf) != footer_crc {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "corrupt .jcol footer CRC32",
        ));
    }
    serde_json::from_slice(&buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

impl DiskColumnTable {
    pub fn create_new(db_path: &Path, table: &str, col_order: &[String]) -> io::Result<Self> {
        let dir = table_dir_path(db_path, table);
        fs::create_dir_all(&dir)?;
        let col_index = col_order
            .iter()
            .enumerate()
            .map(|(i, c)| (c.clone(), i))
            .collect();
        let dt = Self {
            table: table.to_string(),
            dir,
            col_order: col_order.to_vec(),
            col_index,
            segments: Vec::new(),
            total_rows: 0,
            next_seq: 0,
            max_record_id: 0,
            unique_int_cache: Arc::new(std::sync::Mutex::new(HashMap::new())),
        };
        dt.save_manifest(false)?;
        Ok(dt)
    }

    pub fn open_all(db_path: &Path) -> HashMap<String, Arc<Self>> {
        let mut out = HashMap::new();
        let root = db_path.join("col_segments");
        let Ok(entries) = fs::read_dir(&root) else {
            return out;
        };
        for entry in entries.flatten() {
            let dir = entry.path();
            if !dir.is_dir() {
                continue;
            }
            if let Ok(dt) = Self::open_table_dir(&dir)
                && dt.total_rows > 0
            {
                out.insert(dt.table.clone(), Arc::new(dt));
            }
        }
        out
    }

    fn open_table_dir(dir: &Path) -> io::Result<Self> {
        let manifest_path = dir.join("meta.json");
        let raw = fs::read(&manifest_path)?;
        let manifest: TableManifest = serde_json::from_slice(&raw)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let col_index: HashMap<String, usize> = manifest
            .col_order
            .iter()
            .enumerate()
            .map(|(i, c)| (c.clone(), i))
            .collect();
        let mut segments = Vec::with_capacity(manifest.segment_files.len());
        let mut total_rows = 0usize;
        for sf in &manifest.segment_files {
            let p = dir.join(sf);
            let footer = read_segment_footer(&p)?;
            // Realign columns if schema order changed
            let cols = if footer.col_names == manifest.col_order {
                footer.cols
            } else {
                let mut aligned = Vec::with_capacity(manifest.col_order.len());
                for cn in &manifest.col_order {
                    if let Some(pos) = footer.col_names.iter().position(|x| x == cn) {
                        aligned.push(footer.cols[pos]);
                    } else {
                        aligned.push(ColSliceMeta {
                            kind: DiskColKind::AllNull,
                            has_nulls: false,
                            null_count: footer.len,
                            min_bits: 0,
                            max_bits: 0,
                            offset: 0,
                            byte_len: 0,
                            crc32: 0,
                            sum_i128: Some(0),
                        });
                    }
                }
                aligned
            };
            total_rows += footer.len as usize;
            segments.push(SegmentMeta {
                seq: footer.seq,
                first_id: footer.first_id,
                len: footer.len,
                path: p,
                cols,
            });
        }
        Ok(Self {
            table: manifest.table,
            dir: dir.to_path_buf(),
            col_order: manifest.col_order,
            col_index,
            segments,
            total_rows,
            next_seq: manifest.next_seq,
            max_record_id: manifest.max_record_id,
            unique_int_cache: Arc::new(std::sync::Mutex::new(HashMap::new())),
        })
    }

    pub fn remove_table_files(db_path: &Path, table: &str) -> io::Result<()> {
        let dir = table_dir_path(db_path, table);
        evict_jcol_dir_cache(&dir);
        if dir.exists() {
            fs::remove_dir_all(&dir)?;
        }
        Ok(())
    }

    fn save_manifest(&self, sync_data: bool) -> io::Result<()> {
        let manifest = TableManifest {
            table: self.table.clone(),
            col_order: self.col_order.clone(),
            next_seq: self.next_seq,
            max_record_id: self.max_record_id,
            segment_files: self
                .segments
                .iter()
                .filter_map(|s| {
                    s.path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .map(String::from)
                })
                .collect(),
        };
        let bytes = serde_json::to_vec(&manifest)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let tmp = self.dir.join("meta.json.tmp");
        let dst = self.dir.join("meta.json");
        {
            let mut f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&tmp)?;
            f.write_all(&bytes)?;
            if sync_data {
                f.sync_data()?;
            }
        }
        fs::rename(&tmp, &dst)?;
        Ok(())
    }

    /// Like [`Self::append_column_batch_from`], taking ownership of `batch` so all Rayon worker
    /// buffers and `ColumnBatch` vectors are dropped and `malloc_trim(0)` runs **before**
    /// long-lived `SegmentMeta` headers are allocated on the caller thread.
    pub fn append_column_batch_owned(
        &mut self,
        batch: ColumnBatch,
        row_offset: usize,
        first_id_base: u64,
        sync_data: bool,
    ) -> io::Result<usize> {
        use rayon::prelude::*;
        if row_offset >= batch.len {
            drop(batch);
            trim_unused_heap();
            return Ok(0);
        }
        let mut ranges: Vec<(u64, usize, usize)> = Vec::new();
        let mut cur = row_offset;
        let mut seq = self.next_seq;
        while cur < batch.len {
            let end = (cur + MAX_SEGMENT_ROWS).min(batch.len);
            ranges.push((seq, cur, end));
            seq += 1;
            cur = end;
        }
        let dir = &self.dir;
        let col_order = &self.col_order;
        // Return ONLY `u64` segment sequence numbers from Rayon workers so ZERO long-lived heap
        // allocations (`PathBuf` / `Vec<ColSliceMeta>`) pin Rayon thread `sub_heap` arenas!
        let built_seqs: Vec<io::Result<u64>> = ranges
            .par_iter()
            .map(|&(seg_seq, s, e)| {
                let seg_len = (e - s) as u32;
                let seg_first_id = first_id_base + (s - row_offset) as u64;
                let encoded: Vec<EncodedCol> = col_order
                    .par_iter()
                    .map(|cn| encode_batch_col(&batch, cn, s, e))
                    .collect();
                let _ = write_segment_file_raw(
                    dir,
                    seg_seq,
                    seg_first_id,
                    seg_len,
                    col_order,
                    encoded,
                    sync_data,
                )?;
                Ok(seg_seq)
            })
            .collect();

        // Drop `batch` and release all temporary Rayon/main-arena pages BEFORE allocating `SegmentMeta`!
        drop(batch);
        drop(ranges);
        trim_unused_heap();

        let mut written = 0usize;
        for res in built_seqs {
            let seg_seq = res?;
            let final_path = self.dir.join(format!("seg_{seg_seq:06}.jcol"));
            let footer = read_segment_footer(&final_path)?;
            let meta = SegmentMeta {
                seq: footer.seq,
                first_id: footer.first_id,
                len: footer.len,
                path: final_path,
                cols: footer.cols,
            };
            written += meta.len as usize;
            self.total_rows += meta.len as usize;
            self.max_record_id = self
                .max_record_id
                .max(meta.first_id.saturating_add(meta.len as u64));
            self.segments.push(meta);
        }
        self.next_seq = seq;
        self.save_manifest(sync_data)?;
        Ok(written)
    }

    /// Append rows `[row_offset .. batch.len]` of `batch` as one or more
    /// `<= MAX_SEGMENT_ROWS` `.jcol` segments (encoding & writing multiple
    /// segments in parallel when a multi-row-group Parquet chunk arrives).
    pub fn append_column_batch_from(
        &mut self,
        batch: &ColumnBatch,
        row_offset: usize,
        first_id_base: u64,
        sync_data: bool,
    ) -> io::Result<usize> {
        use rayon::prelude::*;
        if row_offset >= batch.len {
            return Ok(0);
        }
        let mut ranges: Vec<(u64, usize, usize)> = Vec::new();
        let mut cur = row_offset;
        let mut seq = self.next_seq;
        while cur < batch.len {
            let end = (cur + MAX_SEGMENT_ROWS).min(batch.len);
            ranges.push((seq, cur, end));
            seq += 1;
            cur = end;
        }
        let dir = &self.dir;
        let col_order = &self.col_order;
        let built: Vec<io::Result<SegmentMeta>> = ranges
            .par_iter()
            .map(|&(seg_seq, s, e)| {
                let seg_len = (e - s) as u32;
                let seg_first_id = first_id_base + (s - row_offset) as u64;
                let encoded: Vec<EncodedCol> = col_order
                    .par_iter()
                    .map(|cn| encode_batch_col(batch, cn, s, e))
                    .collect();
                let (_fname, meta) = write_segment_file(
                    dir,
                    seg_seq,
                    seg_first_id,
                    seg_len,
                    col_order,
                    encoded,
                    sync_data,
                )?;
                Ok(meta)
            })
            .collect();

        let mut written = 0usize;
        for res in built {
            let meta = res?;
            written += meta.len as usize;
            self.total_rows += meta.len as usize;
            self.max_record_id = self
                .max_record_id
                .max(meta.first_id.saturating_add(meta.len as u64));
            self.segments.push(meta);
        }
        self.next_seq = seq;
        self.save_manifest(sync_data)?;
        trim_unused_heap();
        Ok(written)
    }

    /// Exact global integer sum if every non-empty segment carries `sum_i128`.
    pub fn global_int_sum(&self, col_name: &str) -> Option<(u64, i128)> {
        let &ci = self.col_index.get(col_name)?;
        let kind = self.inferred_col_kind(ci);
        if !matches!(
            kind,
            DiskColKind::I8 | DiskColKind::I16 | DiskColKind::I32 | DiskColKind::I64
        ) {
            return None;
        }
        let mut non_null = 0u64;
        let mut total_sum: i128 = 0;
        for seg in &self.segments {
            let m = &seg.cols[ci];
            let seg_non_null = (seg.len as u64).saturating_sub(m.null_count as u64);
            non_null += seg_non_null;
            if seg_non_null > 0 {
                total_sum = total_sum.checked_add(m.sum_i128?)?;
            }
        }
        Some((non_null, total_sum))
    }

    /// Returns `true` if `col_name` exists and has `null_count == 0` in every segment.
    pub fn col_has_no_nulls(&self, col_name: &str) -> bool {
        let ci_opt = self.col_index.get(col_name).copied().or_else(|| {
            self.col_order
                .iter()
                .position(|c| c.eq_ignore_ascii_case(col_name))
        });
        let Some(ci) = ci_opt else {
            return false;
        };
        self.segments
            .iter()
            .all(|seg| seg.len == 0 || seg.cols.get(ci).is_some_and(|m| m.null_count == 0))
    }

    /// Returns global `(min_i64, max_i64)` across all non-empty segments if `col_name` is non-null integer.
    pub fn global_nonnull_int_bounds(&self, col_name: &str) -> Option<(i64, i64)> {
        let ci = self.col_index.get(col_name).copied().or_else(|| {
            self.col_order
                .iter()
                .position(|c| c.eq_ignore_ascii_case(col_name))
        })?;
        let mut lo = i64::MAX;
        let mut hi = i64::MIN;
        let mut any = false;
        for seg in &self.segments {
            if seg.len == 0 {
                continue;
            }
            let cm = seg.cols.get(ci)?;
            if cm.null_count != 0 {
                return None;
            }
            let slo = cm.min_int(seg.len)?;
            let shi = cm.max_int(seg.len)?;
            lo = lo.min(slo);
            hi = hi.max(shi);
            any = true;
        }
        any.then_some((lo, hi))
    }

    pub fn global_int_bounds_any(&self, col_name: &str) -> Option<(i64, i64)> {
        let ci = self.col_index.get(col_name).copied().or_else(|| {
            self.col_order
                .iter()
                .position(|c| c.eq_ignore_ascii_case(col_name))
        })?;
        let mut lo = i64::MAX;
        let mut hi = i64::MIN;
        let mut any = false;
        for seg in &self.segments {
            if seg.len == 0 {
                continue;
            }
            let cm = seg.cols.get(ci)?;
            if cm.null_count >= seg.len {
                continue;
            }
            let slo = cm.min_int(seg.len)?;
            let shi = cm.max_int(seg.len)?;
            lo = lo.min(slo);
            hi = hi.max(shi);
            any = true;
        }
        any.then_some((lo, hi))
    }

    pub fn cached_col_unique_int(&self, ci: usize) -> Option<bool> {
        let g = self.unique_int_cache.lock().ok()?;
        let &(n_segs, is_uniq) = g.get(&ci)?;
        (n_segs == self.segments.len()).then_some(is_uniq)
    }

    pub fn set_cached_col_unique_int(&self, ci: usize, is_uniq: bool) {
        if let Ok(mut g) = self.unique_int_cache.lock() {
            g.insert(ci, (self.segments.len(), is_uniq));
        }
    }

    /// Zero-arena-expansion streaming `.jcol` `Text` / `FSST` predicate evaluator.
    ///
    /// Decodes each `FSST` dictionary entry into a single reusable `128`-byte L1 scratch buffer
    /// (eliminating `> 1 GB` of `expanded: Vec<u8>` + `offs` + `comp_offs` heap allocations on
    /// high-cardinality text columns like `orders.o_comment` in `TPC-H Q13` and `part.p_name` in `Q09`)!
    ///
    /// Returns:
    /// - `Ok(None)` if `col_name` is not a `Text`/`AllNull` column (caller should fall back).
    /// - `Ok(Some(None))` if zero rows in `seg_idx` match `pred`.
    /// - `Ok(Some(Some(sel)))` with the matching non-empty `u32` row indices.
    pub fn filter_raw_text_codes<F>(
        &self,
        seg_idx: usize,
        col_name: &str,
        prev_sel: Option<Vec<u32>>,
        pred: F,
    ) -> io::Result<Option<Option<Vec<u32>>>>
    where
        F: Fn(&[u8]) -> bool,
    {
        self.filter_raw_text_codes_with_fsst_hint(seg_idx, col_name, prev_sel, None, pred)
    }

    fn eval_raw_text_dict_bitmap<F>(
        raw: &[u8],
        seg_len: usize,
        fsst_hint: Option<(&[u8], bool)>,
        pred: &F,
    ) -> io::Result<(usize, u8, Vec<u64>, bool, bool, usize, usize)>
    where
        F: Fn(&[u8]) -> bool,
    {
        if raw.len() < 9 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short text header",
            ));
        }
        let dict_len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        let raw_cw = raw[4];
        let is_fsst = (raw_cw & TEXT_FLAG_FSST) != 0;
        let code_width = raw_cw & 0x7F;
        let need_codes = seg_len * (code_width as usize);
        if dict_len == 0 {
            return Ok((0, code_width, Vec::new(), false, false, raw.len(), 0));
        }

        let mut ok_bits = vec![0u64; dict_len.div_ceil(64)];
        let mut any_match = false;
        let mut all_match = true;

        let codes_off = if !is_fsst {
            let offs_start = 5usize;
            let offs_end = offs_start + (dict_len + 1) * 4;
            if raw.len() < offs_end {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short text offsets",
                ));
            }
            let last_o = offs_start + dict_len * 4;
            let arena_len =
                u32::from_le_bytes([raw[last_o], raw[last_o + 1], raw[last_o + 2], raw[last_o + 3]])
                    as usize;
            let arena_end = offs_end + arena_len;
            if raw.len() < arena_end + need_codes {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short text arena or codes",
                ));
            }
            let mut a =
                u32::from_le_bytes([raw[offs_start], raw[offs_start + 1], raw[offs_start + 2], raw[offs_start + 3]])
                    as usize;
            for i in 0..dict_len {
                let bo = offs_start + (i + 1) * 4;
                let b = u32::from_le_bytes([raw[bo], raw[bo + 1], raw[bo + 2], raw[bo + 3]]) as usize;
                if b < a || b > arena_len {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid text dictionary offset",
                    ));
                }
                let m = pred(&raw[offs_end + a..offs_end + b]);
                if m {
                    ok_bits[i >> 6] |= 1u64 << (i & 63);
                    any_match = true;
                } else {
                    all_match = false;
                }
                a = b;
            }
            arena_end
        } else {
            let (ft, offs_start) = FsstTable::from_slice(raw, 5)?;
            let offs_end = offs_start + (dict_len + 1) * 4;
            if raw.len() < offs_end {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short FSST text offsets",
                ));
            }
            let last_o = offs_start + dict_len * 4;
            let comp_arena_len =
                u32::from_le_bytes([raw[last_o], raw[last_o + 1], raw[last_o + 2], raw[last_o + 3]])
                    as usize;
            let comp_arena_end = offs_end + comp_arena_len;
            if raw.len() < comp_arena_end + need_codes {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short FSST text arena or codes",
                ));
            }
            // Precompute exact 2-bit FSST symbol trigger mask (`bit 0 = can_start`, `bit 1 = can_end`)
            // so negative dictionary entries lacking any start/end symbol of `needle` skip decoding!
            let hint_flags: Option<([u8; 256], bool)> =
                fsst_hint.filter(|(ndl, _)| ndl.len() >= 2).map(|(needle, when_absent)| {
                    let mut flags = [0u8; 256];
                    flags[FSST_ESCAPE as usize] = 0b11;
                    let nlen = needle.len();
                    for si in 0..ft.count {
                        let slen = ft.lens[si] as usize;
                        let sb = &ft.syms[si][..slen];
                        if slen >= nlen && sb.windows(nlen).any(|w| w == needle) {
                            flags[si] = 0b11;
                            continue;
                        }
                        let mut f = 0u8;
                        let max_r = slen.min(nlen - 1);
                        for r in 1..=max_r {
                            if &sb[slen - r..] == &needle[..r] {
                                f |= 0b01;
                            }
                            if &sb[..r] == &needle[nlen - r..] {
                                f |= 0b10;
                            }
                        }
                        flags[si] = f;
                    }
                    (flags, when_absent)
                });

            let comp_arena = &raw[offs_end..comp_arena_end];
            let mut scratch = vec![0u8; 1024];
            let mut a =
                u32::from_le_bytes([raw[offs_start], raw[offs_start + 1], raw[offs_start + 2], raw[offs_start + 3]])
                    as usize;
            for i in 0..dict_len {
                let bo = offs_start + (i + 1) * 4;
                let b = u32::from_le_bytes([raw[bo], raw[bo + 1], raw[bo + 2], raw[bo + 3]]) as usize;
                if b < a || b > comp_arena_len {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid FSST dictionary offset",
                    ));
                }
                let comp = &comp_arena[a..b];
                let m = if let Some((ref sym_flags, when_absent)) = hint_flags {
                    let mut seen = 0u8;
                    for &c in comp {
                        seen |= sym_flags[c as usize];
                    }
                    if seen != 0b11 {
                        when_absent
                    } else {
                        let decoded = ft.decode_to_slice(comp, &mut scratch)?;
                        pred(decoded)
                    }
                } else {
                    let decoded = ft.decode_to_slice(comp, &mut scratch)?;
                    pred(decoded)
                };
                if m {
                    ok_bits[i >> 6] |= 1u64 << (i & 63);
                    any_match = true;
                } else {
                    all_match = false;
                }
                a = b;
            }
            comp_arena_end
        };
        Ok((dict_len, code_width, ok_bits, any_match, all_match, codes_off, need_codes))
    }

    /// FSST symbol-trigger accelerated variant of [`Self::filter_raw_text_codes`].
    pub fn filter_raw_text_codes_with_fsst_hint<F>(
        &self,
        seg_idx: usize,
        col_name: &str,
        prev_sel: Option<Vec<u32>>,
        fsst_hint: Option<(&[u8], bool)>,
        pred: F,
    ) -> io::Result<Option<Option<Vec<u32>>>>
    where
        F: Fn(&[u8]) -> bool,
    {
        let seg = self
            .segments
            .get(seg_idx)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "segment index OOB"))?;
        let seg_len = seg.len as usize;
        if seg_len == 0 {
            return Ok(Some(None));
        }
        let Some(&ci) = self.col_index.get(col_name) else {
            return Ok(None);
        };
        let meta = &seg.cols[ci];
        match meta.kind {
            DiskColKind::AllNull => return Ok(Some(None)),
            DiskColKind::Text => {}
            _ => return Ok(None),
        }
        let file = open_jcol_cached(&seg.path)?;
        let raw = read_slice_at(&file, meta.offset, meta.byte_len as usize)?;
        if crc32_bytes(&raw) != meta.crc32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupt .jcol text slice (CRC32 mismatch)",
            ));
        }
        let (dict_len, code_width, ok_bits, any_match, all_match, codes_off, need_codes) =
            Self::eval_raw_text_dict_bitmap(&raw, seg_len, fsst_hint, &pred)?;
        if dict_len == 0 || !any_match {
            return Ok(Some(None));
        }
        if all_match && meta.null_count == 0 {
            let out = prev_sel.unwrap_or_else(|| (0..seg_len as u32).collect());
            return Ok(Some(Some(out)));
        }

        let codes_raw = &raw[codes_off..codes_off + need_codes];
        let next = match prev_sel {
            Some(prev) => {
                let mut v = Vec::with_capacity(prev.len());
                match code_width {
                    1 => {
                        for r in prev {
                            let c = codes_raw[r as usize] as usize;
                            if c != 0xFF && c < dict_len && ((ok_bits[c >> 6] >> (c & 63)) & 1) != 0
                            {
                                v.push(r);
                            }
                        }
                    }
                    2 => {
                        for r in prev {
                            let base = (r as usize) << 1;
                            let c =
                                u16::from_le_bytes([codes_raw[base], codes_raw[base + 1]]) as usize;
                            if c != 0xFFFF
                                && c < dict_len
                                && ((ok_bits[c >> 6] >> (c & 63)) & 1) != 0
                            {
                                v.push(r);
                            }
                        }
                    }
                    4 => {
                        for r in prev {
                            let base = (r as usize) << 2;
                            let u = u32::from_le_bytes([
                                codes_raw[base],
                                codes_raw[base + 1],
                                codes_raw[base + 2],
                                codes_raw[base + 3],
                            ]);
                            let c = u as usize;
                            if u != NULL_CODE_U32
                                && c < dict_len
                                && ((ok_bits[c >> 6] >> (c & 63)) & 1) != 0
                            {
                                v.push(r);
                            }
                        }
                    }
                    _ => {}
                }
                v
            }
            None => {
                let mut v = Vec::with_capacity(seg_len);
                match code_width {
                    1 => {
                        for (ri, &b) in codes_raw[..seg_len].iter().enumerate() {
                            let c = b as usize;
                            if c != 0xFF && c < dict_len && ((ok_bits[c >> 6] >> (c & 63)) & 1) != 0
                            {
                                v.push(ri as u32);
                            }
                        }
                    }
                    2 => {
                        for (ri, ch) in codes_raw[..seg_len * 2].chunks_exact(2).enumerate() {
                            let c = u16::from_le_bytes([ch[0], ch[1]]) as usize;
                            if c != 0xFFFF
                                && c < dict_len
                                && ((ok_bits[c >> 6] >> (c & 63)) & 1) != 0
                            {
                                v.push(ri as u32);
                            }
                        }
                    }
                    4 => {
                        for (ri, ch) in codes_raw[..seg_len * 4].chunks_exact(4).enumerate() {
                            let u = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                            let c = u as usize;
                            if u != NULL_CODE_U32
                                && c < dict_len
                                && ((ok_bits[c >> 6] >> (c & 63)) & 1) != 0
                            {
                                v.push(ri as u32);
                            }
                        }
                    }
                    _ => {}
                }
                v
            }
        };
        if next.is_empty() {
            Ok(Some(None))
        } else {
            Ok(Some(Some(next)))
        }
    }

    /// Fused zero-allocation key-histogram accumulator (`TPC-H Q13` `orders.o_custkey` + `o_comment`):
    /// evaluates `ok_bits` over `text_col` and directly increments worker-local `counts[k - min_k]`
    /// without allocating `Vec<u32>` selection vectors, `TableColumns`, or atomic contention!
    #[allow(clippy::too_many_arguments)]
    pub fn accumulate_nonnull_int_counts_where_raw_text<F>(
        &self,
        seg_idx: usize,
        int_col: &str,
        text_col: &str,
        fsst_hint: Option<(&[u8], bool)>,
        min_k: i64,
        max_k: i64,
        counts: &mut [u32],
        pred: F,
    ) -> io::Result<bool>
    where
        F: Fn(&[u8]) -> bool,
    {
        let Some(seg) = self.segments.get(seg_idx) else {
            return Ok(false);
        };
        let seg_len = seg.len as usize;
        if seg_len == 0 {
            return Ok(true);
        }
        let Some(&tci) = self.col_index.get(text_col) else {
            return Ok(false);
        };
        let Some(&ici) = self.col_index.get(int_col) else {
            return Ok(false);
        };
        let tmeta = &seg.cols[tci];
        let imeta = &seg.cols[ici];
        if tmeta.kind == DiskColKind::AllNull {
            return Ok(true);
        }
        if tmeta.kind != DiskColKind::Text
            || imeta.has_nulls
            || !matches!(imeta.kind, DiskColKind::I32 | DiskColKind::I64)
        {
            return Ok(false);
        }
        let fixed_w = if imeta.kind == DiskColKind::I32 { 4usize } else { 8usize };
        if (imeta.byte_len as usize) < seg_len * fixed_w {
            return Ok(false);
        }

        let file = open_jcol_cached(&seg.path)?;
        let raw_t = read_slice_at(&file, tmeta.offset, tmeta.byte_len as usize)?;
        if crc32_bytes(&raw_t) != tmeta.crc32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupt .jcol text slice (CRC32 mismatch)",
            ));
        }
        let (dict_len, code_width, ok_bits, any_match, all_match, codes_off, need_codes) =
            Self::eval_raw_text_dict_bitmap(&raw_t, seg_len, fsst_hint, &pred)?;
        if dict_len == 0 || !any_match {
            return Ok(true);
        }

        let raw_i = read_slice_at(&file, imeta.offset, imeta.byte_len as usize)?;
        if crc32_bytes(&raw_i) != imeta.crc32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupt .jcol int slice (CRC32 mismatch)",
            ));
        }
        if raw_i.len() < seg_len * fixed_w {
            return Ok(false);
        }

        let inc_k = |k: i64, cnts: &mut [u32]| {
            if k >= min_k && k <= max_k {
                let idx = (k - min_k) as usize;
                if let Some(slot) = cnts.get_mut(idx) {
                    *slot += 1;
                }
            }
        };

        if all_match && tmeta.null_count == 0 {
            if imeta.kind == DiskColKind::I32 {
                for ch in raw_i[..seg_len * 4].chunks_exact(4) {
                    let k = i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as i64;
                    inc_k(k, counts);
                }
            } else {
                for ch in raw_i[..seg_len * 8].chunks_exact(8) {
                    let k = i64::from_le_bytes([
                        ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                    ]);
                    inc_k(k, counts);
                }
            }
            return Ok(true);
        }

        let codes_raw = &raw_t[codes_off..codes_off + need_codes];
        match (code_width, imeta.kind) {
            (1, DiskColKind::I32) => {
                for (ri, &b) in codes_raw[..seg_len].iter().enumerate() {
                    let c = b as usize;
                    if c != 0xFF && c < dict_len && ((ok_bits[c >> 6] >> (c & 63)) & 1) != 0 {
                        let o = ri * 4;
                        let k = i32::from_le_bytes([
                            raw_i[o],
                            raw_i[o + 1],
                            raw_i[o + 2],
                            raw_i[o + 3],
                        ]) as i64;
                        inc_k(k, counts);
                    }
                }
            }
            (2, DiskColKind::I32) => {
                for (ri, ch) in codes_raw[..seg_len * 2].chunks_exact(2).enumerate() {
                    let c = u16::from_le_bytes([ch[0], ch[1]]) as usize;
                    if c != 0xFFFF && c < dict_len && ((ok_bits[c >> 6] >> (c & 63)) & 1) != 0 {
                        let o = ri * 4;
                        let k = i32::from_le_bytes([
                            raw_i[o],
                            raw_i[o + 1],
                            raw_i[o + 2],
                            raw_i[o + 3],
                        ]) as i64;
                        inc_k(k, counts);
                    }
                }
            }
            (4, DiskColKind::I32) => {
                for (ri, ch) in codes_raw[..seg_len * 4].chunks_exact(4).enumerate() {
                    let u = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    let c = u as usize;
                    if u != NULL_CODE_U32
                        && c < dict_len
                        && ((ok_bits[c >> 6] >> (c & 63)) & 1) != 0
                    {
                        let o = ri * 4;
                        let k = i32::from_le_bytes([
                            raw_i[o],
                            raw_i[o + 1],
                            raw_i[o + 2],
                            raw_i[o + 3],
                        ]) as i64;
                        inc_k(k, counts);
                    }
                }
            }
            (1, DiskColKind::I64) => {
                for (ri, &b) in codes_raw[..seg_len].iter().enumerate() {
                    let c = b as usize;
                    if c != 0xFF && c < dict_len && ((ok_bits[c >> 6] >> (c & 63)) & 1) != 0 {
                        let o = ri * 8;
                        let k = i64::from_le_bytes([
                            raw_i[o],
                            raw_i[o + 1],
                            raw_i[o + 2],
                            raw_i[o + 3],
                            raw_i[o + 4],
                            raw_i[o + 5],
                            raw_i[o + 6],
                            raw_i[o + 7],
                        ]);
                        inc_k(k, counts);
                    }
                }
            }
            (2, DiskColKind::I64) => {
                for (ri, ch) in codes_raw[..seg_len * 2].chunks_exact(2).enumerate() {
                    let c = u16::from_le_bytes([ch[0], ch[1]]) as usize;
                    if c != 0xFFFF && c < dict_len && ((ok_bits[c >> 6] >> (c & 63)) & 1) != 0 {
                        let o = ri * 8;
                        let k = i64::from_le_bytes([
                            raw_i[o],
                            raw_i[o + 1],
                            raw_i[o + 2],
                            raw_i[o + 3],
                            raw_i[o + 4],
                            raw_i[o + 5],
                            raw_i[o + 6],
                            raw_i[o + 7],
                        ]);
                        inc_k(k, counts);
                    }
                }
            }
            (4, DiskColKind::I64) => {
                for (ri, ch) in codes_raw[..seg_len * 4].chunks_exact(4).enumerate() {
                    let u = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    let c = u as usize;
                    if u != NULL_CODE_U32
                        && c < dict_len
                        && ((ok_bits[c >> 6] >> (c & 63)) & 1) != 0
                    {
                        let o = ri * 8;
                        let k = i64::from_le_bytes([
                            raw_i[o],
                            raw_i[o + 1],
                            raw_i[o + 2],
                            raw_i[o + 3],
                            raw_i[o + 4],
                            raw_i[o + 5],
                            raw_i[o + 6],
                            raw_i[o + 7],
                        ]);
                        inc_k(k, counts);
                    }
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Read a `.jcol` `Text` column slice in zero-`Arc<str>` raw byte-arena form
    /// so `COUNT(DISTINCT text)` and `GROUP BY text` never heap-allocate `dict_len` `Arc<str>`s.
    pub fn read_raw_text_slice(
        &self,
        seg_idx: usize,
        col_name: &str,
    ) -> io::Result<Option<RawTextSlice>> {
        let seg = self
            .segments
            .get(seg_idx)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "segment index OOB"))?;
        let seg_len = seg.len as usize;
        let Some(&ci) = self.col_index.get(col_name) else {
            return Ok(None);
        };
        let meta = &seg.cols[ci];
        match meta.kind {
            DiskColKind::AllNull => return Ok(Some(RawTextSlice::all_null(seg_len))),
            DiskColKind::Text => {}
            _ => return Ok(None),
        }
        let file = open_jcol_cached(&seg.path)?;
        let raw = read_slice_at(&file, meta.offset, meta.byte_len as usize)?;
        if crc32_bytes(&raw) != meta.crc32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupt .jcol text slice (CRC32 mismatch)",
            ));
        }
        RawTextSlice::from_raw(raw, seg_len).map(Some)
    }

    /// Spill already-materialized `AmorphicRecord`s into `.jcol` segments.
    pub fn append_amorphic_records(
        &mut self,
        records: &[&AmorphicRecord],
        sync_data: bool,
    ) -> io::Result<usize> {
        use rayon::prelude::*;
        if records.is_empty() {
            return Ok(0);
        }
        let mut cur = 0usize;
        let mut written = 0usize;
        while cur < records.len() {
            let end = (cur + MAX_SEGMENT_ROWS).min(records.len());
            let slice = &records[cur..end];
            let seg_len = slice.len() as u32;
            let seg_first_id = slice.first().map_or(1, |r| r.id);
            let seg_max_id = slice.iter().map(|r| r.id).max().unwrap_or(seg_first_id) + 1;
            let col_order = &self.col_order;
            let encoded: Vec<EncodedCol> = col_order
                .par_iter()
                .map(|cn| encode_records_col(slice, cn))
                .collect();
            let seq = self.next_seq;
            self.next_seq += 1;
            let (_fname, meta) = write_segment_file(
                &self.dir,
                seq,
                seg_first_id,
                seg_len,
                col_order,
                encoded,
                sync_data,
            )?;
            self.total_rows += seg_len as usize;
            self.max_record_id = self.max_record_id.max(seg_max_id);
            self.segments.push(meta);
            written += seg_len as usize;
            cur = end;
        }
        self.save_manifest(sync_data)?;
        Ok(written)
    }

    /// Infer global non-null column kind across all segments (defaults to `I8` if all segments are null).
    pub fn inferred_col_kind(&self, col_idx: usize) -> DiskColKind {
        let mut saw_int = false;
        let mut saw_float = false;
        let mut saw_text = false;
        for seg in &self.segments {
            if let Some(m) = seg.cols.get(col_idx) {
                match m.kind {
                    DiskColKind::AllNull => {}
                    DiskColKind::I8 | DiskColKind::I16 | DiskColKind::I32 | DiskColKind::I64 => {
                        saw_int = true;
                    }
                    DiskColKind::F64 => saw_float = true,
                    DiskColKind::Text => saw_text = true,
                    DiskColKind::Other => return DiskColKind::Other,
                }
            }
        }
        if saw_text && (saw_int || saw_float) {
            DiskColKind::Other
        } else if saw_text {
            DiskColKind::Text
        } else if saw_float {
            DiskColKind::F64
        } else {
            DiskColKind::I64
        }
    }

    /// Global `(kind, total_nulls, min_i64, max_i64, min_f64, max_f64)` across all segments.
    pub fn global_col_summary(
        &self,
        col_name: &str,
    ) -> Option<(
        DiskColKind,
        u64,
        Option<i64>,
        Option<i64>,
        Option<f64>,
        Option<f64>,
    )> {
        let &ci = self.col_index.get(col_name)?;
        let kind = self.inferred_col_kind(ci);
        let mut total_nulls = 0u64;
        let (mut min_i, mut max_i): (Option<i64>, Option<i64>) = (None, None);
        let (mut min_f, mut max_f): (Option<f64>, Option<f64>) = (None, None);
        let mut saw_nan = false;

        for seg in &self.segments {
            let m = &seg.cols[ci];
            total_nulls += m.null_count as u64;
            if let (Some(lo), Some(hi)) = (m.min_int(seg.len), m.max_int(seg.len)) {
                min_i = Some(min_i.map_or(lo, |x| x.min(lo)));
                max_i = Some(max_i.map_or(hi, |x| x.max(hi)));
            } else if m.kind == DiskColKind::F64 && m.null_count < seg.len {
                match (m.min_float(seg.len), m.max_float(seg.len)) {
                    (Some(lo), Some(hi)) => {
                        min_f = Some(min_f.map_or(lo, |x| x.min(lo)));
                        max_f = Some(max_f.map_or(hi, |x| x.max(hi)));
                    }
                    _ => saw_nan = true,
                }
            }
        }
        if saw_nan {
            min_f = None;
            max_f = None;
        }
        Some((kind, total_nulls, min_i, max_i, min_f, max_f))
    }

    /// Build a zero-row schema prototype `TableColumns` carrying global column types
    /// and global min/max ZoneMaps so `columnar_exec` can validate expressions and
    /// coerce ISO date literals before reading any segment bytes from disk.
    pub fn proto_table_columns(&self) -> TableColumns {
        let mut cols = HashMap::with_capacity(self.col_order.len());
        let mut int_mm = HashMap::new();
        let mut float_mm = HashMap::new();

        for (ci, name) in self.col_order.iter().enumerate() {
            let kind = self.inferred_col_kind(ci);
            match kind {
                DiskColKind::Text => {
                    cols.insert(name.clone(), Col::Text(Vec::new(), Vec::new()));
                }
                DiskColKind::F64 => {
                    cols.insert(name.clone(), Col::Float(Vec::new(), Vec::new()));
                    if let Some((_, _, _, _, Some(lo), Some(hi))) = self.global_col_summary(name) {
                        float_mm.insert(name.clone(), (lo, hi));
                    }
                }
                DiskColKind::Other => {
                    cols.insert(name.clone(), Col::Other);
                }
                _ => {
                    cols.insert(name.clone(), Col::Int(Ints::I8(Vec::new()), Vec::new()));
                    if let Some((_, _, Some(lo), Some(hi), _, _)) = self.global_col_summary(name) {
                        int_mm.insert(name.clone(), (lo, hi));
                    }
                }
            }
        }
        TableColumns::from_proto_cols(self.col_order.clone(), cols, int_mm, float_mm)
    }

    /// Read and decode **only** `cols_needed` from segment `seg_idx` into `target`
    /// (allowing Two-Phase `WHERE`-first loading to add remaining columns into the
    /// same `TableColumns` only if `>= 1` rows matched!).
    pub fn load_columns_into(
        &self,
        seg_idx: usize,
        cols_needed: &[&str],
        target: &mut TableColumns,
    ) -> io::Result<()> {
        self.load_columns_into_impl(seg_idx, cols_needed, None, true, target)
    }

    /// Read and decode `cols_needed` densely from segment `seg_idx` into `target` **without**
    /// computing `TableColumns::zones` (for post-`WHERE` payload columns & `columnar_join` scans
    /// where `tc.zones` is never queried — avoiding `65,536`-row `zone_of` re-scans per column!).
    pub fn load_columns_into_no_zones(
        &self,
        seg_idx: usize,
        cols_needed: &[&str],
        target: &mut TableColumns,
    ) -> io::Result<()> {
        self.load_columns_into_impl(seg_idx, cols_needed, None, false, target)
    }

    /// Read and decode `cols_needed` from segment `seg_idx` into `target`, sparsely
    /// decoding only the dictionary entries referenced by `sel` when `sel` is small!
    pub fn load_columns_into_selected(
        &self,
        seg_idx: usize,
        cols_needed: &[&str],
        sel: Option<&[u32]>,
        target: &mut TableColumns,
    ) -> io::Result<()> {
        self.load_columns_into_impl(seg_idx, cols_needed, sel, sel.is_none(), target)
    }

    /// Same as [`Self::load_columns_into_selected`], but never computes `TableColumns::zones`
    /// even when `sel.is_none()`.
    pub fn load_columns_into_selected_no_zones(
        &self,
        seg_idx: usize,
        cols_needed: &[&str],
        sel: Option<&[u32]>,
        target: &mut TableColumns,
    ) -> io::Result<()> {
        self.load_columns_into_impl(seg_idx, cols_needed, sel, false, target)
    }

    fn load_columns_into_impl(
        &self,
        seg_idx: usize,
        cols_needed: &[&str],
        sel: Option<&[u32]>,
        build_zones: bool,
        target: &mut TableColumns,
    ) -> io::Result<()> {
        let seg = self
            .segments
            .get(seg_idx)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "segment index OOB"))?;
        let seg_len = seg.len as usize;
        if cols_needed.is_empty() {
            return Ok(());
        }
        let file = open_jcol_cached(&seg.path)?;
        let mut decoded = Vec::with_capacity(cols_needed.len());
        for &cn in cols_needed {
            if target.cols.contains_key(cn) {
                continue;
            }
            let Some(&ci) = self.col_index.get(cn) else {
                continue;
            };
            let meta = &seg.cols[ci];
            let inferred = self.inferred_col_kind(ci);
            let raw = if meta.byte_len > 0 {
                read_slice_at(&file, meta.offset, meta.byte_len as usize)?
            } else {
                Vec::new()
            };
            let mut col = decode_col_payload_selected(meta, seg_len, &raw, inferred, sel)?;
            // Widen segment int to f64 if a later segment widened the column globally to F64
            if inferred == DiskColKind::F64
                && let Col::Int(ints, nulls) = col
            {
                let fvals: Vec<f64> =
                    if let Some(rows) = sel.filter(|s| s.len().saturating_mul(4) <= seg_len) {
                        let mut fv = vec![0.0f64; seg_len];
                        for &ri_u32 in rows {
                            let ri = ri_u32 as usize;
                            if ri < seg_len {
                                fv[ri] = ints.at(ri) as f64;
                            }
                        }
                        fv
                    } else {
                        (0..seg_len).map(|i| ints.at(i) as f64).collect()
                    };
                col = Col::Float(fvals, nulls);
            }
            decoded.push((cn.to_string(), col));
        }
        if !build_zones || sel.is_some() {
            target.insert_decoded_columns_no_zones(seg_len, decoded);
        } else {
            target.insert_decoded_columns(seg_len, decoded);
        }
        Ok(())
    }

    pub fn load_segment_columns(
        &self,
        seg_idx: usize,
        cols_needed: &[&str],
    ) -> io::Result<TableColumns> {
        self.load_segment_columns_selected(seg_idx, cols_needed, None)
    }

    /// Load `cols_needed` from segment `seg_idx` without running `zone_of` min/max scans.
    pub fn load_segment_columns_no_zones(
        &self,
        seg_idx: usize,
        cols_needed: &[&str],
    ) -> io::Result<TableColumns> {
        let seg = self
            .segments
            .get(seg_idx)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "segment index OOB"))?;
        let mut tc = TableColumns::empty_with_len(seg.len as usize, self.col_order.clone());
        self.load_columns_into_impl(seg_idx, cols_needed, None, false, &mut tc)?;
        Ok(tc)
    }

    /// Zero-`512 KB`-page-fault compact gather for non-null `.jcol` `F64` (`ALP1` or raw IEEE-754)
    /// columns at sorted ascending row indices `rows`, writing `rows.len()` floats into `out`!
    pub fn gather_nonnull_f64_selected(
        &self,
        seg_idx: usize,
        col_name: &str,
        rows: &[u32],
        out: &mut Vec<f64>,
    ) -> io::Result<Option<()>> {
        out.clear();
        if rows.is_empty() {
            return Ok(Some(()));
        }
        let seg = self
            .segments
            .get(seg_idx)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "segment index OOB"))?;
        let seg_len = seg.len as usize;
        let Some(&ci) = self.col_index.get(col_name) else {
            return Ok(None);
        };
        let meta = &seg.cols[ci];
        if meta.kind != DiskColKind::F64 || meta.has_nulls || meta.null_count > 0 || meta.byte_len == 0
        {
            return Ok(None);
        }
        let file = open_jcol_cached(&seg.path)?;
        let raw = read_slice_at(&file, meta.offset, meta.byte_len as usize)?;
        if crc32_bytes(&raw) != meta.crc32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupt .jcol slice (CRC32 mismatch)",
            ));
        }
        if raw.len() < seg_len * 8 && raw.starts_with(b"ALP1") {
            AlpCodec::gather_selected(&raw, rows, out)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
            Ok(Some(()))
        } else if raw.len() >= seg_len * 8 {
            out.reserve(rows.len());
            for &ri_u32 in rows {
                let ri = ri_u32 as usize;
                if ri >= seg_len {
                    return Ok(None);
                }
                let o = ri * 8;
                out.push(f64::from_le_bytes([
                    raw[o],
                    raw[o + 1],
                    raw[o + 2],
                    raw[o + 3],
                    raw[o + 4],
                    raw[o + 5],
                    raw[o + 6],
                    raw[o + 7],
                ]));
            }
            Ok(Some(()))
        } else {
            Ok(None)
        }
    }

    pub fn load_segment_columns_selected(
        &self,
        seg_idx: usize,
        cols_needed: &[&str],
        sel: Option<&[u32]>,
    ) -> io::Result<TableColumns> {
        let seg = self
            .segments
            .get(seg_idx)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "segment index OOB"))?;
        let mut tc = TableColumns::empty_with_len(seg.len as usize, self.col_order.clone());
        self.load_columns_into_selected(seg_idx, cols_needed, sel, &mut tc)?;
        Ok(tc)
    }

    /// Total compressed payload bytes across all segments for `col_name` (`None` if column absent).
    pub fn col_disk_bytes(&self, col_name: &str) -> Option<u64> {
        let &ci = self.col_index.get(col_name).or_else(|| {
            self.col_index
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(col_name))
                .map(|(_, v)| v)
        })?;
        Some(
            self.segments
                .iter()
                .map(|s| s.cols[ci].byte_len as u64)
                .sum(),
        )
    }

    /// Total `.jcol` file bytes on disk across all segments of this table.
    pub fn total_disk_bytes(&self) -> u64 {
        self.segments
            .iter()
            .filter_map(|s| fs::metadata(&s.path).ok().map(|m| m.len()))
            .sum()
    }

    /// Fallback row scan for non-vectorized queries on segmented tables.
    pub fn scan_rows(&self, columns: &[String]) -> io::Result<Vec<RowData>> {
        let col_refs: Vec<&str> = columns.iter().map(String::as_str).collect();
        let mut rows = Vec::with_capacity(self.total_rows.min(131_072));
        for si in 0..self.segments.len() {
            let tc = self.load_segment_columns(si, &col_refs)?;
            for ri in 0..tc.len {
                let mut vals = Vec::with_capacity(columns.len());
                for cn in columns {
                    let v = match tc.cols.get(cn) {
                        None | Some(Col::Other) => AstValue::Null,
                        Some(Col::Int(ints, nulls)) => {
                            if !nulls.is_empty() && nulls[ri] {
                                AstValue::Null
                            } else {
                                AstValue::Int(ints.at(ri))
                            }
                        }
                        Some(Col::Float(vs, nulls)) => {
                            if !nulls.is_empty() && nulls[ri] {
                                AstValue::Null
                            } else {
                                AstValue::Float(vs[ri])
                            }
                        }
                        Some(Col::Text(codes, dict)) => {
                            let c = codes[ri];
                            if c == NULL_CODE_U32 {
                                AstValue::Null
                            } else {
                                AstValue::String(dict[c as usize].to_string())
                            }
                        }
                    };
                    vals.push(v);
                }
                rows.push(RowData::new(columns.to_vec(), vals));
            }
        }
        Ok(rows)
    }
}

/// Zero-`Arc<str>` view over a single `.jcol` `Text` column slice (`dict` offsets + UTF-8 arena + packed codes).
pub struct RawTextSlice {
    pub seg_len: usize,
    pub dict_len: usize,
    pub code_width: u8,
    pub offs: Vec<u32>,
    pub raw: Vec<u8>,
    pub arena_off: usize,
    pub codes_off: usize,
}

impl RawTextSlice {
    pub fn all_null(seg_len: usize) -> Self {
        Self {
            seg_len,
            dict_len: 0,
            code_width: 0,
            offs: vec![0],
            raw: Vec::new(),
            arena_off: 0,
            codes_off: 0,
        }
    }

    pub fn from_raw(raw: Vec<u8>, seg_len: usize) -> io::Result<Self> {
        if raw.len() < 9 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short text header",
            ));
        }
        let dict_len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        let raw_cw = raw[4];
        let is_fsst = (raw_cw & TEXT_FLAG_FSST) != 0;
        let code_width = raw_cw & 0x7F;
        if !is_fsst {
            let offs_start = 5usize;
            let offs_end = offs_start + (dict_len + 1) * 4;
            if raw.len() < offs_end {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short text offsets",
                ));
            }
            let mut offs = Vec::with_capacity(dict_len + 1);
            for ch in raw[offs_start..offs_end].chunks_exact(4) {
                offs.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
            let arena_len = *offs.last().unwrap_or(&0) as usize;
            let arena_end = offs_end + arena_len;
            let need_codes = seg_len * (code_width as usize);
            if raw.len() < arena_end + need_codes {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short text arena or codes",
                ));
            }
            return Ok(Self {
                seg_len,
                dict_len,
                code_width,
                offs,
                raw,
                arena_off: offs_end,
                codes_off: arena_end,
            });
        }

        // FSST-compressed dictionary arena: expand once into canonical UTF-8 byte arena
        // so cross-segment byte-equality in `COUNT(DISTINCT text)` / `GROUP BY` is invariant!
        let (ft, offs_start) = FsstTable::from_slice(&raw, 5)?;
        let offs_end = offs_start + (dict_len + 1) * 4;
        if raw.len() < offs_end {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short FSST text offsets",
            ));
        }
        let mut comp_offs = Vec::with_capacity(dict_len + 1);
        for ch in raw[offs_start..offs_end].chunks_exact(4) {
            comp_offs.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as usize);
        }
        let comp_arena_len = *comp_offs.last().unwrap_or(&0);
        let comp_arena_end = offs_end + comp_arena_len;
        let need_codes = seg_len * (code_width as usize);
        if raw.len() < comp_arena_end + need_codes {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short FSST text arena or codes",
            ));
        }
        let comp_arena = &raw[offs_end..comp_arena_end];
        let codes_slice = &raw[comp_arena_end..comp_arena_end + need_codes];

        let mut offs = Vec::with_capacity(dict_len + 1);
        offs.push(0u32);
        let mut expanded = Vec::with_capacity(comp_arena_len * 2 + need_codes);
        let mut scratch = Vec::with_capacity(64);
        for i in 0..dict_len {
            let (a, b) = (comp_offs[i], comp_offs[i + 1]);
            if b < a || b > comp_arena.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid FSST dictionary offset",
                ));
            }
            ft.decode_into(&comp_arena[a..b], &mut scratch)?;
            expanded.extend_from_slice(&scratch);
            offs.push(expanded.len() as u32);
        }
        let codes_off = expanded.len();
        expanded.extend_from_slice(codes_slice);
        Ok(Self {
            seg_len,
            dict_len,
            code_width,
            offs,
            raw: expanded,
            arena_off: 0,
            codes_off,
        })
    }

    #[inline]
    pub fn dict_bytes(&self, ci: usize) -> &[u8] {
        let a = self.arena_off + self.offs[ci] as usize;
        let b = self.arena_off + self.offs[ci + 1] as usize;
        &self.raw[a..b]
    }

    #[inline]
    pub fn code_at(&self, ri: usize) -> Option<u32> {
        match self.code_width {
            0 => None,
            1 => {
                let b = self.raw[self.codes_off + ri];
                (b != 0xFF).then_some(b as u32)
            }
            2 => {
                let o = self.codes_off + ri * 2;
                let u = u16::from_le_bytes([self.raw[o], self.raw[o + 1]]);
                (u != 0xFFFF).then_some(u as u32)
            }
            _ => {
                let o = self.codes_off + ri * 4;
                let u = u32::from_le_bytes([
                    self.raw[o],
                    self.raw[o + 1],
                    self.raw[o + 2],
                    self.raw[o + 3],
                ]);
                (u != NULL_CODE_U32).then_some(u)
            }
        }
    }
}
