//! Three-Container Hybrid Compressed Bitmap Index (`RoaringBitmap32`: `Array` $\perp$ `Bitmap` $\perp$ `Runs`).
//!
//! Literature foundation:
//! - Lemire, Ssi-Yan-Kai, & Kaser (*Software: Practice and Experience* 2016, **Consistently faster
//!   and smaller compressed bitmaps with Roaring**)
//! - Lemire, Kaser, Kurz, Deri, O'Hara, Saint-Jacques, & Ssi-Yan-Kai (*SPE* 2018, **Roaring Bitmaps:
//!   Implementation of an Optimized Software Library**):
//!   Partitions $[0, 2^{32})$ into $2^{16}$-element chunks keyed by `hi = (x >> 16) as u16` and
//!   dynamically chooses the physical representation minimizing byte footprint & maximizing CPU throughput:
//!   1. `Array(Vec<u16>)` when cardinality $\le 4,096$ (`2 B/int`, sorted binary/galloping merge),
//!   2. `Bitmap(Box<[u64; 1024]>)` when cardinality $> 4,096$ (`8,192 B` fixed, 64-way bitwise `&`/`|` + `POPCNT`),
//!   3. `Runs(Vec<(u16, u16)>)` (`(start, len_minus_1)` RLE intervals) whenever `4 * n_runs + 2` beats
//!      both `Array` and `Bitmap` storage!

#![cfg_attr(not(test), deny(clippy::unwrap_used))]

use serde::{Deserialize, Serialize};

const ARRAY_MAX_CARD: usize = 4_096;
const BITMAP_BYTES: usize = 8_192;

#[derive(Debug, Clone)]
enum Container {
    Array(Vec<u16>),
    Bitmap { card: usize, words: Box<[u64; 1024]> },
    Runs(Vec<(u16, u16)>),
}

impl Container {
    fn cardinality(&self) -> u64 {
        match self {
            Self::Array(v) => v.len() as u64,
            Self::Bitmap { card, .. } => *card as u64,
            Self::Runs(runs) => runs
                .iter()
                .map(|&(_, len_m1)| u64::from(len_m1) + 1)
                .sum(),
        }
    }

    fn encoded_bytes(&self) -> usize {
        match self {
            Self::Array(v) => v.len() * 2,
            Self::Bitmap { .. } => BITMAP_BYTES,
            Self::Runs(r) => 2 + r.len() * 4,
        }
    }

    fn contains(&self, lo: u16) -> bool {
        match self {
            Self::Array(v) => v.binary_search(&lo).is_ok(),
            Self::Bitmap { words, .. } => {
                let idx = (lo as usize) >> 6;
                let bit = (lo as usize) & 63;
                (words[idx] >> bit) & 1 != 0
            }
            Self::Runs(runs) => {
                let pos = runs.partition_point(|&(st, _)| st <= lo);
                if pos == 0 {
                    return false;
                }
                let (st, lm1) = runs[pos - 1];
                lo <= st.saturating_add(lm1)
            }
        }
    }

    fn to_bitmap_words(&self) -> (usize, Box<[u64; 1024]>) {
        match self {
            Self::Bitmap { card, words } => (*card, words.clone()),
            Self::Array(v) => {
                let mut words = Box::new([0u64; 1024]);
                for &x in v {
                    words[(x as usize) >> 6] |= 1u64 << ((x as usize) & 63);
                }
                (v.len(), words)
            }
            Self::Runs(runs) => {
                let mut words = Box::new([0u64; 1024]);
                let mut card = 0usize;
                for &(st, lm1) in runs {
                    let end = (st as usize) + (lm1 as usize);
                    card += (lm1 as usize) + 1;
                    let w0 = (st as usize) >> 6;
                    let w1 = end >> 6;
                    let m0 = !0u64 << ((st as usize) & 63);
                    let m1 = if (end & 63) == 63 {
                        !0u64
                    } else {
                        (1u64 << ((end & 63) + 1)) - 1
                    };
                    if w0 == w1 {
                        words[w0] |= m0 & m1;
                    } else {
                        words[w0] |= m0;
                        for slot in &mut words[(w0 + 1)..w1] {
                            *slot = !0u64;
                        }
                        words[w1] |= m1;
                    }
                }
                (card, words)
            }
        }
    }

    fn from_bitmap_words(words: Box<[u64; 1024]>) -> Option<Self> {
        let card: usize = words.iter().map(|w| w.count_ones() as usize).sum();
        if card == 0 {
            return None;
        }
        if card <= ARRAY_MAX_CARD {
            let mut arr = Vec::with_capacity(card);
            for (wi, &mut_w) in words.iter().enumerate() {
                let mut w = mut_w;
                let base = (wi << 6) as u16;
                while w != 0 {
                    let tz = w.trailing_zeros() as u16;
                    arr.push(base + tz);
                    w &= w - 1;
                }
            }
            Some(Self::Array(arr))
        } else {
            Some(Self::Bitmap { card, words })
        }
    }

    fn insert(&mut self, lo: u16) -> bool {
        match self {
            Self::Array(v) => match v.binary_search(&lo) {
                Ok(_) => false,
                Err(pos) => {
                    v.insert(pos, lo);
                    if v.len() > ARRAY_MAX_CARD {
                        let (card, words) = self.to_bitmap_words();
                        *self = Self::Bitmap { card, words };
                    }
                    true
                }
            },
            Self::Bitmap { card, words } => {
                let wi = (lo as usize) >> 6;
                let mask = 1u64 << ((lo as usize) & 63);
                if (words[wi] & mask) != 0 {
                    false
                } else {
                    words[wi] |= mask;
                    *card += 1;
                    true
                }
            }
            Self::Runs(_) => {
                if self.contains(lo) {
                    return false;
                }
                let (mut card, mut words) = self.to_bitmap_words();
                words[(lo as usize) >> 6] |= 1u64 << ((lo as usize) & 63);
                card += 1;
                *self = Self::Bitmap { card, words };
                self.optimize();
                true
            }
        }
    }

    fn count_runs_in_words(words: &[u64; 1024]) -> usize {
        let mut runs = 0usize;
        let mut prev_hi_bit = 0u64;
        for &w in words.iter() {
            runs += ((w << 1) & !w).count_ones() as usize;
            if (w & 1) != 0 && prev_hi_bit == 0 {
                // started a run at bit 0 unless `w << 1` already counted its end; wait:
                // count 0->1 transitions directly: `transitions = (w & !( (w << 1) | prev_hi_bit )).count_ones()`!
            }
            prev_hi_bit = w >> 63;
        }
        let _ = runs;
        let mut exact_runs = 0usize;
        let mut carry = 0u64;
        for &w in words.iter() {
            let shifted = (w << 1) | carry;
            let starts = w & !shifted;
            exact_runs += starts.count_ones() as usize;
            carry = w >> 63;
        }
        exact_runs
    }

    fn optimize(&mut self) {
        match self {
            Self::Array(v) => {
                if v.len() < 3 {
                    return;
                }
                let mut runs: Vec<(u16, u16)> = Vec::new();
                let mut st = v[0];
                let mut prev = v[0];
                for &x in &v[1..] {
                    if prev.checked_add(1) == Some(x) {
                        prev = x;
                    } else {
                        runs.push((st, prev - st));
                        st = x;
                        prev = x;
                    }
                }
                runs.push((st, prev - st));
                if 2 + runs.len() * 4 < v.len() * 2 {
                    *self = Self::Runs(runs);
                }
            }
            Self::Bitmap { card, words } => {
                if *card <= ARRAY_MAX_CARD {
                    if let Some(c) = Self::from_bitmap_words(words.clone()) {
                        *self = c;
                        self.optimize();
                    }
                    return;
                }
                let n_runs = Self::count_runs_in_words(words);
                if 2 + n_runs * 4 < BITMAP_BYTES {
                    let mut runs = Vec::with_capacity(n_runs);
                    let mut in_run = false;
                    let mut run_start = 0u16;
                    for (wi, &w) in words.iter().enumerate() {
                        if w == 0 {
                            if in_run {
                                let end = (wi * 64 - 1) as u16;
                                runs.push((run_start, end - run_start));
                                in_run = false;
                            }
                            continue;
                        }
                        if w == !0u64 {
                            if !in_run {
                                run_start = (wi * 64) as u16;
                                in_run = true;
                            }
                            continue;
                        }
                        for b in 0..64usize {
                            let set = ((w >> b) & 1) != 0;
                            let val = (wi * 64 + b) as u16;
                            if set && !in_run {
                                run_start = val;
                                in_run = true;
                            } else if !set && in_run {
                                let end = val - 1;
                                runs.push((run_start, end - run_start));
                                in_run = false;
                            }
                        }
                    }
                    if in_run {
                        runs.push((run_start, u16::MAX - run_start));
                    }
                    *self = Self::Runs(runs);
                }
            }
            Self::Runs(runs) => {
                let card: usize = runs.iter().map(|&(_, l)| (l as usize) + 1).sum();
                let run_bytes = 2 + runs.len() * 4;
                if card <= ARRAY_MAX_CARD && card * 2 < run_bytes {
                    let mut arr = Vec::with_capacity(card);
                    for &(st, lm1) in runs.iter() {
                        for x in st..=st.saturating_add(lm1) {
                            arr.push(x);
                        }
                    }
                    *self = Self::Array(arr);
                } else if BITMAP_BYTES < run_bytes {
                    let (c, w) = self.to_bitmap_words();
                    *self = Self::Bitmap { card: c, words: w };
                }
            }
        }
    }

    fn and(&self, other: &Self) -> Option<Self> {
        match (self, other) {
            (Self::Array(a), Self::Array(b)) => {
                let mut out = Vec::with_capacity(a.len().min(b.len()));
                let (mut ia, mut ib) = (0usize, 0usize);
                while ia < a.len() && ib < b.len() {
                    match a[ia].cmp(&b[ib]) {
                        std::cmp::Ordering::Less => ia += 1,
                        std::cmp::Ordering::Greater => ib += 1,
                        std::cmp::Ordering::Equal => {
                            out.push(a[ia]);
                            ia += 1;
                            ib += 1;
                        }
                    }
                }
                (!out.is_empty()).then_some(Self::Array(out))
            }
            (Self::Array(a), o) | (o, Self::Array(a)) => {
                let out: Vec<u16> = a.iter().copied().filter(|&x| o.contains(x)).collect();
                (!out.is_empty()).then_some(Self::Array(out))
            }
            (Self::Runs(ra), Self::Runs(rb)) => {
                let mut out = Vec::new();
                let (mut ia, mut ib) = (0usize, 0usize);
                while ia < ra.len() && ib < rb.len() {
                    let (sa, la) = ra[ia];
                    let ea = sa.saturating_add(la);
                    let (sb, lb) = rb[ib];
                    let eb = sb.saturating_add(lb);
                    let lo = sa.max(sb);
                    let hi = ea.min(eb);
                    if lo <= hi {
                        out.push((lo, hi - lo));
                    }
                    if ea < eb {
                        ia += 1;
                    } else {
                        ib += 1;
                    }
                }
                if out.is_empty() {
                    None
                } else {
                    let mut c = Self::Runs(out);
                    c.optimize();
                    Some(c)
                }
            }
            _ => {
                let (_, mut wa) = self.to_bitmap_words();
                let (_, wb) = other.to_bitmap_words();
                for (dst, &src) in wa.iter_mut().zip(wb.iter()) {
                    *dst &= src;
                }
                let mut c = Self::from_bitmap_words(wa)?;
                c.optimize();
                Some(c)
            }
        }
    }

    fn and_cardinality(&self, other: &Self) -> u64 {
        match (self, other) {
            (Self::Array(a), Self::Array(b)) => {
                let (mut ia, mut ib, mut cnt) = (0usize, 0usize, 0u64);
                while ia < a.len() && ib < b.len() {
                    match a[ia].cmp(&b[ib]) {
                        std::cmp::Ordering::Less => ia += 1,
                        std::cmp::Ordering::Greater => ib += 1,
                        std::cmp::Ordering::Equal => {
                            cnt += 1;
                            ia += 1;
                            ib += 1;
                        }
                    }
                }
                cnt
            }
            (Self::Array(a), o) | (o, Self::Array(a)) => {
                a.iter().filter(|&&x| o.contains(x)).count() as u64
            }
            (Self::Runs(ra), Self::Runs(rb)) => {
                let (mut ia, mut ib, mut cnt) = (0usize, 0usize, 0u64);
                while ia < ra.len() && ib < rb.len() {
                    let (sa, la) = ra[ia];
                    let ea = sa.saturating_add(la);
                    let (sb, lb) = rb[ib];
                    let eb = sb.saturating_add(lb);
                    let lo = sa.max(sb);
                    let hi = ea.min(eb);
                    if lo <= hi {
                        cnt += u64::from(hi - lo) + 1;
                    }
                    if ea < eb {
                        ia += 1;
                    } else {
                        ib += 1;
                    }
                }
                cnt
            }
            (Self::Bitmap { words: wa, .. }, Self::Bitmap { words: wb, .. }) => wa
                .iter()
                .zip(wb.iter())
                .map(|(&a, &b)| u64::from((a & b).count_ones()))
                .sum(),
            _ => {
                let (_, wa) = self.to_bitmap_words();
                let (_, wb) = other.to_bitmap_words();
                wa.iter()
                    .zip(wb.iter())
                    .map(|(&a, &b)| u64::from((a & b).count_ones()))
                    .sum()
            }
        }
    }

    fn or(&self, other: &Self) -> Self {
        let (_, mut wa) = self.to_bitmap_words();
        let (_, wb) = other.to_bitmap_words();
        for (dst, &src) in wa.iter_mut().zip(wb.iter()) {
            *dst |= src;
        }
        let mut c = Self::from_bitmap_words(wa).unwrap_or_else(|| Self::Array(Vec::new()));
        c.optimize();
        c
    }

    fn and_not(&self, other: &Self) -> Option<Self> {
        match (self, other) {
            (Self::Array(a), o) => {
                let out: Vec<u16> = a.iter().copied().filter(|&x| !o.contains(x)).collect();
                (!out.is_empty()).then_some(Self::Array(out))
            }
            _ => {
                let (_, mut wa) = self.to_bitmap_words();
                let (_, wb) = other.to_bitmap_words();
                for (dst, &src) in wa.iter_mut().zip(wb.iter()) {
                    *dst &= !src;
                }
                let mut c = Self::from_bitmap_words(wa)?;
                c.optimize();
                Some(c)
            }
        }
    }

    fn push_values(&self, hi: u16, limit: usize, out: &mut Vec<u32>) {
        let base = u32::from(hi) << 16;
        match self {
            Self::Array(v) => {
                for &lo in v {
                    if out.len() >= limit {
                        break;
                    }
                    out.push(base | u32::from(lo));
                }
            }
            Self::Bitmap { words, .. } => {
                for (wi, &mut_w) in words.iter().enumerate() {
                    let mut w = mut_w;
                    let wbase = base | ((wi as u32) << 6);
                    while w != 0 {
                        if out.len() >= limit {
                            return;
                        }
                        let tz = w.trailing_zeros();
                        out.push(wbase | tz);
                        w &= w - 1;
                    }
                }
            }
            Self::Runs(runs) => {
                for &(st, lm1) in runs {
                    for lo in st..=st.saturating_add(lm1) {
                        if out.len() >= limit {
                            return;
                        }
                        out.push(base | u32::from(lo));
                    }
                }
            }
        }
    }
}

/// Statistics & physical container breakdown for a `RoaringBitmap32`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RoaringBitmapStats {
    pub cardinality: u64,
    pub total_containers: usize,
    pub array_containers: usize,
    pub bitmap_containers: usize,
    pub run_containers: usize,
    pub encoded_bytes: usize,
    pub uncompressed_u32_bytes: u64,
    pub compression_ratio_vs_u32: f64,
}

/// Result receipt for multi-bitmap `AND` / `OR` / `AND NOT` operations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoaringSetOpReceipt {
    pub operation: String,
    pub result_cardinality: u64,
    pub pairwise_jaccard_01: Option<f64>,
    pub stats: RoaringBitmapStats,
    pub sample_ids: Vec<u32>,
}

/// Pure-Rust 3-Container Hybrid Compressed Bitmap (`RoaringBitmap32`).
#[derive(Debug, Clone, Default)]
pub struct RoaringBitmap32 {
    chunks: Vec<(u16, Container)>,
}

impl RoaringBitmap32 {
    pub fn new() -> Self {
        Self { chunks: Vec::new() }
    }

    /// Parse compact integer/range specification such as `"1..10000, 42000, 65536..70000"`.
    pub fn from_spec(spec: &str) -> Self {
        let mut bm = Self::new();
        bm.insert_spec(spec);
        bm.run_optimize();
        bm
    }

    pub fn insert_spec(&mut self, spec: &str) {
        for tok in spec.split([',', ' ']) {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            if let Some((a_s, b_s)) = t.split_once("..") {
                let b_clean = b_s.strip_prefix('=').unwrap_or(b_s);
                if let (Ok(lo), Ok(hi)) = (a_s.trim().parse::<u32>(), b_clean.trim().parse::<u32>())
                    && lo <= hi
                {
                    self.insert_range_inclusive(lo, hi);
                }
            } else if let Ok(v) = t.parse::<u32>() {
                self.insert(v);
            }
        }
    }

    pub fn insert(&mut self, val: u32) -> bool {
        let hi = (val >> 16) as u16;
        let lo = (val & 0xFFFF) as u16;
        match self.chunks.binary_search_by_key(&hi, |&(k, _)| k) {
            Ok(idx) => self.chunks[idx].1.insert(lo),
            Err(pos) => {
                self.chunks.insert(pos, (hi, Container::Array(vec![lo])));
                true
            }
        }
    }

    pub fn insert_slice(&mut self, vals: &[u32]) {
        for &v in vals {
            self.insert(v);
        }
    }

    /// Insert an inclusive range `[start..=end]` directly as `Runs` containers on full/large spans (`O(chunks)`!).
    pub fn insert_range_inclusive(&mut self, start: u32, end: u32) {
        if start > end {
            return;
        }
        let hi_start = (start >> 16) as u16;
        let hi_end = (end >> 16) as u16;
        for hi in hi_start..=hi_end {
            let c_lo = if hi == hi_start {
                (start & 0xFFFF) as u16
            } else {
                0u16
            };
            let c_hi = if hi == hi_end {
                (end & 0xFFFF) as u16
            } else {
                u16::MAX
            };
            let run_c = Container::Runs(vec![(c_lo, c_hi - c_lo)]);
            match self.chunks.binary_search_by_key(&hi, |&(k, _)| k) {
                Ok(idx) => {
                    let merged = self.chunks[idx].1.or(&run_c);
                    self.chunks[idx].1 = merged;
                }
                Err(pos) => {
                    let mut c = run_c;
                    c.optimize();
                    self.chunks.insert(pos, (hi, c));
                }
            }
        }
    }

    pub fn contains(&self, val: u32) -> bool {
        let hi = (val >> 16) as u16;
        let lo = (val & 0xFFFF) as u16;
        self.chunks
            .binary_search_by_key(&hi, |&(k, _)| k)
            .ok()
            .is_some_and(|idx| self.chunks[idx].1.contains(lo))
    }

    /// Optimize all 16-bit chunks into whichever of `{Array, Bitmap, Runs}` uses the fewest bytes.
    pub fn run_optimize(&mut self) {
        for (_, c) in &mut self.chunks {
            c.optimize();
        }
    }

    pub fn cardinality(&self) -> u64 {
        self.chunks.iter().map(|(_, c)| c.cardinality()).sum()
    }

    pub fn stats(&self) -> RoaringBitmapStats {
        let mut array_containers = 0usize;
        let mut bitmap_containers = 0usize;
        let mut run_containers = 0usize;
        let mut encoded_bytes = 4 + self.chunks.len() * 4;
        let mut cardinality = 0u64;
        for (_, c) in &self.chunks {
            cardinality += c.cardinality();
            encoded_bytes += c.encoded_bytes();
            match c {
                Container::Array(_) => array_containers += 1,
                Container::Bitmap { .. } => bitmap_containers += 1,
                Container::Runs(_) => run_containers += 1,
            }
        }
        let uncomp = cardinality.saturating_mul(4);
        let ratio = if encoded_bytes > 0 && uncomp > 0 {
            (uncomp as f64) / (encoded_bytes as f64)
        } else {
            1.0
        };
        RoaringBitmapStats {
            cardinality,
            total_containers: self.chunks.len(),
            array_containers,
            bitmap_containers,
            run_containers,
            encoded_bytes,
            uncompressed_u32_bytes: uncomp,
            compression_ratio_vs_u32: ratio,
        }
    }

    /// Zero-materialization `|self ∩ other|` via `POPCNT` / sorted run-array overlap!
    pub fn and_cardinality(&self, other: &Self) -> u64 {
        let (mut ia, mut ib, mut total) = (0usize, 0usize, 0u64);
        while ia < self.chunks.len() && ib < other.chunks.len() {
            match self.chunks[ia].0.cmp(&other.chunks[ib].0) {
                std::cmp::Ordering::Less => ia += 1,
                std::cmp::Ordering::Greater => ib += 1,
                std::cmp::Ordering::Equal => {
                    total += self.chunks[ia].1.and_cardinality(&other.chunks[ib].1);
                    ia += 1;
                    ib += 1;
                }
            }
        }
        total
    }

    /// Exact Jaccard similarity $\frac{|A \cap B|}{|A \cup B|} = \frac{|A \cap B|}{|A| + |B| - |A \cap B|}$.
    pub fn jaccard(&self, other: &Self) -> f64 {
        let inter = self.and_cardinality(other);
        let union = self
            .cardinality()
            .saturating_add(other.cardinality())
            .saturating_sub(inter);
        if union == 0 {
            1.0
        } else {
            (inter as f64) / (union as f64)
        }
    }

    pub fn bitand(&self, other: &Self) -> Self {
        let mut out = Vec::with_capacity(self.chunks.len().min(other.chunks.len()));
        let (mut ia, mut ib) = (0usize, 0usize);
        while ia < self.chunks.len() && ib < other.chunks.len() {
            match self.chunks[ia].0.cmp(&other.chunks[ib].0) {
                std::cmp::Ordering::Less => ia += 1,
                std::cmp::Ordering::Greater => ib += 1,
                std::cmp::Ordering::Equal => {
                    if let Some(c) = self.chunks[ia].1.and(&other.chunks[ib].1) {
                        out.push((self.chunks[ia].0, c));
                    }
                    ia += 1;
                    ib += 1;
                }
            }
        }
        Self { chunks: out }
    }

    pub fn bitor(&self, other: &Self) -> Self {
        let mut out = Vec::with_capacity(self.chunks.len() + other.chunks.len());
        let (mut ia, mut ib) = (0usize, 0usize);
        while ia < self.chunks.len() && ib < other.chunks.len() {
            match self.chunks[ia].0.cmp(&other.chunks[ib].0) {
                std::cmp::Ordering::Less => {
                    out.push(self.chunks[ia].clone());
                    ia += 1;
                }
                std::cmp::Ordering::Greater => {
                    out.push(other.chunks[ib].clone());
                    ib += 1;
                }
                std::cmp::Ordering::Equal => {
                    out.push((self.chunks[ia].0, self.chunks[ia].1.or(&other.chunks[ib].1)));
                    ia += 1;
                    ib += 1;
                }
            }
        }
        out.extend_from_slice(&self.chunks[ia..]);
        out.extend_from_slice(&other.chunks[ib..]);
        Self { chunks: out }
    }

    pub fn bitand_not(&self, other: &Self) -> Self {
        let mut out = Vec::with_capacity(self.chunks.len());
        let (mut ia, mut ib) = (0usize, 0usize);
        while ia < self.chunks.len() && ib < other.chunks.len() {
            match self.chunks[ia].0.cmp(&other.chunks[ib].0) {
                std::cmp::Ordering::Less => {
                    out.push(self.chunks[ia].clone());
                    ia += 1;
                }
                std::cmp::Ordering::Greater => {
                    ib += 1;
                }
                std::cmp::Ordering::Equal => {
                    if let Some(c) = self.chunks[ia].1.and_not(&other.chunks[ib].1) {
                        out.push((self.chunks[ia].0, c));
                    }
                    ia += 1;
                    ib += 1;
                }
            }
        }
        out.extend_from_slice(&self.chunks[ia..]);
        Self { chunks: out }
    }

    /// Intersect an ordered slice of bitmaps (sorting smallest-container-count first!).
    pub fn intersect_all(bitmaps: &[&Self]) -> Self {
        if bitmaps.is_empty() {
            return Self::new();
        }
        let mut refs: Vec<&Self> = bitmaps.to_vec();
        refs.sort_by_key(|b| b.chunks.len());
        let mut acc = refs[0].clone();
        for &b in &refs[1..] {
            if acc.chunks.is_empty() {
                break;
            }
            acc = acc.bitand(b);
        }
        acc
    }

    pub fn to_vec_limit(&self, limit: usize) -> Vec<u32> {
        let cap = (self.cardinality() as usize).min(limit);
        let mut out = Vec::with_capacity(cap);
        for (hi, c) in &self.chunks {
            if out.len() >= limit {
                break;
            }
            c.push_values(*hi, limit, &mut out);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_roaring_three_containers_and_set_algebra() {
        // 1. Contiguous range -> `Runs` container (`100,000` ints compressed > 500x!)
        let mut bm_runs = RoaringBitmap32::new();
        bm_runs.insert_range_inclusive(1_000, 100_999);
        bm_runs.run_optimize();
        let st_runs = bm_runs.stats();
        assert_eq!(st_runs.cardinality, 100_000);
        assert!(st_runs.run_containers >= 1);
        assert!(st_runs.compression_ratio_vs_u32 > 100.0);

        // 2. Even integers `0, 2, ..., 20_000` (`10,001` ints > 4096, non-contiguous -> `Bitmap` container!)
        let mut bm_bits = RoaringBitmap32::new();
        for x in (0..=20_000u32).step_by(2) {
            bm_bits.insert(x);
        }
        bm_bits.run_optimize();
        let st_bits = bm_bits.stats();
        assert_eq!(st_bits.cardinality, 10_001);
        assert_eq!(st_bits.bitmap_containers, 1);

        // 3. Sparse `Array` container (`10` elements)
        let bm_arr = RoaringBitmap32::from_spec("500, 1000, 1001, 1002, 19998, 25000, 99999");
        assert_eq!(bm_arr.stats().array_containers, 2);

        // Pairwise & 3-way intersections across `{Runs, Bitmap, Array}`
        let inter_rb = bm_runs.bitand(&bm_bits);
        // Evens in `[1000..=20000]` = `(20000 - 1000)/2 + 1 = 9501`
        assert_eq!(inter_rb.cardinality(), 9_501);
        assert_eq!(bm_runs.and_cardinality(&bm_bits), 9_501);

        let inter_all = RoaringBitmap32::intersect_all(&[&bm_runs, &bm_bits, &bm_arr]);
        assert_eq!(inter_all.to_vec_limit(16), vec![1000, 1002, 19998]);

        let diff = bm_arr.bitand_not(&bm_runs);
        assert_eq!(diff.to_vec_limit(16), vec![500]);
    }
}
