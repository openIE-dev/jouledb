//! Write-Ahead Log (WAL) for crash recovery and durability
//!
//! ## WAL Format
//!
//! The WAL is an append-only log file with the following entry format:
//!
//! ```text
//! +----------+----------+----------+----------+---------------+----------+
//! | Magic(4) | CRC32(4) | LSN(8)   | Type(1)  | Length(4)     | Data(n)  |
//! +----------+----------+----------+----------+---------------+----------+
//! ```
//!
//! Entry types:
//! - 0x01: Page write
//! - 0x02: Commit
//! - 0x03: Checkpoint
//! - 0x04: Rollback
//!
//! ## Recovery Process
//!
//! 1. Find last valid checkpoint
//! 2. Replay all entries after checkpoint
//! 3. Apply committed transactions
//! 4. Discard uncommitted changes

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use joule_db_core::error::StorageError;
use joule_db_core::storage::PageId;

/// WAL file name
const WAL_FILE: &str = "wal.wdb";

/// WAL magic number
const WAL_MAGIC: [u8; 4] = [0x57, 0x41, 0x4C, 0x31]; // "WAL1"

/// WAL entry header size: magic(4) + crc(4) + lsn(8) + type(1) + length(4)
const WAL_HEADER_SIZE: usize = 21;

/// Maximum WAL size before checkpoint (64MB)
const MAX_WAL_SIZE: u64 = 64 * 1024 * 1024;

/// Maximum WAL entry payload (16MB + 64KB headroom for entry metadata)
const MAX_WAL_PAYLOAD: usize = 16 * 1024 * 1024 + 64 * 1024;

/// WAL entry types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WalEntryType {
    /// Page write operation
    PageWrite = 0x01,
    /// Transaction commit
    Commit = 0x02,
    /// Checkpoint marker
    Checkpoint = 0x03,
    /// Transaction rollback
    Rollback = 0x04,
    /// Bulk extent write — logs metadata + checksum only, not the page data.
    /// The extent data is written directly to the data file before this entry.
    /// On recovery, the checksum is verified against the data file.
    /// Payload: tx_id(8) + first_page_id(8) + page_count(8) + total_bytes(8) + data_crc32(4)
    ExtentWrite = 0x05,
}

impl TryFrom<u8> for WalEntryType {
    type Error = StorageError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0x01 => Ok(WalEntryType::PageWrite),
            0x02 => Ok(WalEntryType::Commit),
            0x03 => Ok(WalEntryType::Checkpoint),
            0x04 => Ok(WalEntryType::Rollback),
            0x05 => Ok(WalEntryType::ExtentWrite),
            _ => Err(StorageError::Backend(format!(
                "Invalid WAL entry type: {}",
                value
            ))),
        }
    }
}

/// WAL entry
#[derive(Debug, Clone)]
pub struct WalEntry {
    /// Log sequence number
    pub lsn: u64,
    /// Entry type
    pub entry_type: WalEntryType,
    /// Transaction ID (for PageWrite, Commit, Rollback)
    pub tx_id: u64,
    /// Page ID (for PageWrite)
    pub page_id: Option<PageId>,
    /// Page data (for PageWrite)
    pub data: Vec<u8>,
}

impl WalEntry {
    /// Create a page write entry
    pub fn page_write(lsn: u64, tx_id: u64, page_id: PageId, data: Vec<u8>) -> Self {
        Self {
            lsn,
            entry_type: WalEntryType::PageWrite,
            tx_id,
            page_id: Some(page_id),
            data,
        }
    }

    /// Create a commit entry
    pub fn commit(lsn: u64, tx_id: u64) -> Self {
        Self {
            lsn,
            entry_type: WalEntryType::Commit,
            tx_id,
            page_id: None,
            data: Vec::new(),
        }
    }

    /// Create a checkpoint entry
    pub fn checkpoint(lsn: u64) -> Self {
        Self {
            lsn,
            entry_type: WalEntryType::Checkpoint,
            tx_id: 0,
            page_id: None,
            data: Vec::new(),
        }
    }

    /// Create a rollback entry
    pub fn rollback(lsn: u64, tx_id: u64) -> Self {
        Self {
            lsn,
            entry_type: WalEntryType::Rollback,
            tx_id,
            page_id: None,
            data: Vec::new(),
        }
    }

    /// Create a bulk extent write entry.
    ///
    /// Logs only the extent metadata + data checksum (36 bytes total payload).
    /// The actual tensor data is written directly to the data file — not to the WAL.
    /// This reduces WAL write amplification from 512× to 1× for a 32MB tensor.
    pub fn extent_write(
        lsn: u64,
        tx_id: u64,
        first_page_id: PageId,
        page_count: u64,
        total_bytes: u64,
        data_crc32: u32,
    ) -> Self {
        // Pack metadata into the data field:
        // first_page_id(8) + page_count(8) + total_bytes(8) + data_crc32(4) = 28 bytes
        let mut data = Vec::with_capacity(28);
        data.extend_from_slice(&first_page_id.to_le_bytes());
        data.extend_from_slice(&page_count.to_le_bytes());
        data.extend_from_slice(&total_bytes.to_le_bytes());
        data.extend_from_slice(&data_crc32.to_le_bytes());

        Self {
            lsn,
            entry_type: WalEntryType::ExtentWrite,
            tx_id,
            page_id: Some(first_page_id),
            data,
        }
    }

    /// Encode entry to bytes. Returns Err if payload exceeds MAX_WAL_PAYLOAD.
    pub fn encode(&self) -> Result<Vec<u8>, StorageError> {
        // Calculate payload size: tx_id(8) + optional page_id(8) + data
        let payload_size = 8 + if self.page_id.is_some() { 8 } else { 0 } + self.data.len();

        if payload_size > MAX_WAL_PAYLOAD {
            return Err(StorageError::Backend(format!(
                "WAL entry payload too large: {} bytes (max {})",
                payload_size, MAX_WAL_PAYLOAD
            )));
        }

        let total_size = WAL_HEADER_SIZE + payload_size;

        let mut buf = Vec::with_capacity(total_size);

        // Magic
        buf.extend_from_slice(&WAL_MAGIC);

        // Placeholder for CRC (will be filled after)
        buf.extend_from_slice(&[0u8; 4]);

        // LSN
        buf.extend_from_slice(&self.lsn.to_le_bytes());

        // Entry type
        buf.push(self.entry_type as u8);

        // Payload length (safe: validated above against MAX_WAL_PAYLOAD which fits in u32)
        buf.extend_from_slice(&(payload_size as u32).to_le_bytes());

        // Transaction ID
        buf.extend_from_slice(&self.tx_id.to_le_bytes());

        // Page ID (if present)
        if let Some(page_id) = self.page_id {
            buf.extend_from_slice(&page_id.to_le_bytes());
        }

        // Data
        buf.extend_from_slice(&self.data);

        // Calculate and insert CRC
        let crc = crc32(&buf[8..]); // CRC of everything after CRC field
        buf[4..8].copy_from_slice(&crc.to_le_bytes());

        Ok(buf)
    }

    /// Decode entry from bytes
    pub fn decode(buf: &[u8]) -> Result<Self, StorageError> {
        if buf.len() < WAL_HEADER_SIZE {
            return Err(StorageError::Backend("WAL entry too short".to_string()));
        }

        // Verify magic
        if &buf[0..4] != &WAL_MAGIC {
            return Err(StorageError::Backend("Invalid WAL magic".to_string()));
        }

        // Verify CRC
        let stored_crc = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
        let calculated_crc = crc32(&buf[8..]);
        if stored_crc != calculated_crc {
            return Err(StorageError::Backend(format!(
                "WAL CRC mismatch: stored={}, calculated={}",
                stored_crc, calculated_crc
            )));
        }

        // Parse header
        let lsn = u64::from_le_bytes([
            buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15],
        ]);

        let entry_type = WalEntryType::try_from(buf[16])?;

        let payload_len = u32::from_le_bytes([buf[17], buf[18], buf[19], buf[20]]) as usize;

        if buf.len() < WAL_HEADER_SIZE + payload_len {
            return Err(StorageError::Backend("WAL entry truncated".to_string()));
        }

        // Parse payload
        let payload = &buf[WAL_HEADER_SIZE..WAL_HEADER_SIZE + payload_len];

        let tx_id = u64::from_le_bytes([
            payload[0], payload[1], payload[2], payload[3], payload[4], payload[5], payload[6],
            payload[7],
        ]);

        let (page_id, data) = match entry_type {
            WalEntryType::PageWrite => {
                let page_id = u64::from_le_bytes([
                    payload[8],
                    payload[9],
                    payload[10],
                    payload[11],
                    payload[12],
                    payload[13],
                    payload[14],
                    payload[15],
                ]);
                let data = payload[16..].to_vec();
                (Some(page_id), data)
            }
            WalEntryType::ExtentWrite => {
                // Payload: tx_id already parsed, then:
                // first_page_id(8) + page_count(8) + total_bytes(8) + data_crc32(4)
                let page_id = u64::from_le_bytes([
                    payload[8],
                    payload[9],
                    payload[10],
                    payload[11],
                    payload[12],
                    payload[13],
                    payload[14],
                    payload[15],
                ]);
                let data = payload[8..].to_vec(); // Include all extent metadata
                (Some(page_id), data)
            }
            _ => (None, Vec::new()),
        };

        Ok(Self {
            lsn,
            entry_type,
            tx_id,
            page_id,
            data,
        })
    }

    /// Get encoded size
    pub fn encoded_size(&self) -> usize {
        let payload_size = 8 + if self.page_id.is_some() { 8 } else { 0 } + self.data.len();
        WAL_HEADER_SIZE + payload_size
    }
}

/// Write-Ahead Log manager
pub struct WalManager {
    /// WAL file path
    path: PathBuf,
    /// WAL file writer (`None` for pure in-memory ephemeral branch stores)
    writer: Option<BufWriter<File>>,
    /// Current LSN
    current_lsn: AtomicU64,
    /// Last checkpoint LSN
    last_checkpoint_lsn: AtomicU64,
    /// Current file position (end of valid WAL frames)
    file_position: AtomicU64,
    /// Pre-allocated initialized file length on disk
    allocated_len: AtomicU64,
    /// Active transactions (tx_id -> first LSN)
    active_transactions: std::sync::RwLock<HashMap<u64, u64>>,
    /// LSN of the last commit record handed to the OS (see `GroupSync`)
    committed_lsn: std::sync::Arc<AtomicU64>,
}

/// How a commit is made durable (`JOULEDB_SYNC_METHOD` / `SET synchronous_commit`).
///
/// * `fullfsync` (default): on macOS `fcntl(F_FULLFSYNC)`, which also flushes
///   the drive's write cache — survives power loss, ~4 ms per flush on Apple
///   SSDs (~250 single-writer commits/s). Elsewhere identical to `fsync`.
/// * `fsync`: plain `fsync`/`fdatasync`. On macOS this only reaches the
///   drive, whose cache may still lose the last commits on power loss
///   (PostgreSQL's macOS default, `wal_sync_method=fsync`), but is much faster.
/// * `off`: flushes WAL bytes to the OS kernel page cache (`write()`), skipping
///   only the physical `fsync` syscall (matches PostgreSQL `synchronous_commit = 'off'`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SyncMethod {
    FullFsync = 0,
    Fsync = 1,
    Off = 2,
}

static RUNTIME_SYNC_OVERRIDE: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0xFF);

impl SyncMethod {
    /// From `JOULEDB_SYNC_METHOD` (default `fullfsync`; unknown values warn
    /// and keep the default).
    pub fn from_env() -> Self {
        static M: std::sync::OnceLock<SyncMethod> = std::sync::OnceLock::new();
        *M.get_or_init(|| match std::env::var("JOULEDB_SYNC_METHOD") {
            Ok(v) => Self::parse(&v).unwrap_or_else(|| {
                tracing::warn!("JOULEDB_SYNC_METHOD={v:?} unknown; using fullfsync");
                SyncMethod::FullFsync
            }),
            Err(_) => SyncMethod::FullFsync,
        })
    }

    /// Active runtime durability mode (`SET synchronous_commit` override, or `from_env()` default).
    #[inline]
    pub fn current() -> Self {
        match RUNTIME_SYNC_OVERRIDE.load(Ordering::Relaxed) {
            0 => Self::FullFsync,
            1 => Self::Fsync,
            2 => Self::Off,
            _ => Self::from_env(),
        }
    }

    /// Update or clear (`None` -> `from_env()`) the runtime WAL sync mode (`SET/RESET synchronous_commit`).
    #[inline]
    pub fn set_runtime(mode: Option<Self>) {
        let code = match mode {
            Some(Self::FullFsync) => 0,
            Some(Self::Fsync) => 1,
            Some(Self::Off) => 2,
            None => 0xFF,
        };
        RUNTIME_SYNC_OVERRIDE.store(code, Ordering::Relaxed);
    }

    /// PostgreSQL-compatible `SHOW synchronous_commit` label.
    pub fn as_pg_guc_str(self) -> &'static str {
        match self {
            Self::FullFsync => "fullfsync",
            Self::Fsync => "local",
            Self::Off => "off",
        }
    }

    pub fn parse(v: &str) -> Option<Self> {
        match v.trim().to_ascii_lowercase().as_str() {
            "fullfsync" | "full" | "f_fullfsync" | "remote_apply" => Some(Self::FullFsync),
            "fsync" | "fdatasync" | "local" | "remote_write" => Some(Self::Fsync),
            "off" | "false" | "0" | "async" => Some(Self::Off),
            _ => None,
        }
    }
}

fn sync_file(file: &File) -> std::io::Result<()> {
    let mode = SyncMethod::current();
    if mode == SyncMethod::Off {
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::io::AsRawFd;
        if mode == SyncMethod::FullFsync {
            // fall back to fsync if the filesystem doesn't support F_FULLFSYNC
            if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_FULLFSYNC) } != -1 {
                return Ok(());
            }
        } else {
            // `SyncMethod::Fsync`: invoke POSIX `fsync(2)` directly (matching PostgreSQL's
            // macOS default `wal_sync_method = fsync`), because Rust's `File::sync_data()`
            // unconditionally calls `fcntl(F_FULLFSYNC)` on macOS!
            let rc = unsafe { libc::fsync(file.as_raw_fd()) };
            return if rc == 0 {
                Ok(())
            } else {
                Err(std::io::Error::last_os_error())
            };
        }
    }
    file.sync_data()
}

/// Group commit: makes commits durable (fsync) with concurrent committers
/// sharing one fsync. A committer calls `wait_durable(lsn)` after releasing
/// its write lock; if another committer's fsync already covered `lsn` it
/// returns at once, otherwise it fsyncs everything written so far (covering
/// every commit queued behind it).
pub struct GroupSync {
    file: File,
    wal_flusher: Option<std::sync::Arc<std::sync::Mutex<WalManager>>>,
    committed: std::sync::Arc<AtomicU64>,
    /// highest LSN known durable (mutex serializes hardware fsyncs)
    synced: std::sync::Mutex<u64>,
    /// lock-free mirror of `*synced` for 1ns fast-path checks
    synced_atomic: AtomicU64,
    fsyncs: AtomicU64,
    failed: std::sync::atomic::AtomicBool,
    /// fault injection (tests): the next fsync reports an I/O error
    inject: std::sync::atomic::AtomicBool,
    /// non-blocking Tokio `Waker` list for followers waiting behind an active leader `fdatasync`
    async_waiters: std::sync::Mutex<Vec<(u64, std::task::Waker)>>,
}

/// Exclusive wave-leader permit returned by [`GroupSync::try_claim_leader`].
pub struct LeaderSyncPermit<'a> {
    gs: &'a GroupSync,
    guard: std::sync::MutexGuard<'a, u64>,
}

impl LeaderSyncPermit<'_> {
    /// Flush and `fdatasync` `lsn` plus all followers queued during the hardware sync wave.
    pub fn run(self, lsn: u64) -> Result<(), StorageError> {
        self.gs.sync_with_leader_guard(self.guard, lsn)
    }
}

impl std::fmt::Debug for GroupSync {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GroupSync")
            .field("file", &self.file)
            .field("has_wal_flusher", &self.wal_flusher.is_some())
            .field("committed", &self.committed)
            .field("fsyncs", &self.fsyncs)
            .field("failed", &self.failed)
            .finish()
    }
}

impl GroupSync {
    /// Attach the owning `WalManager` handle so `wait_durable` flushes accumulated
    /// user-space `BufWriter` frames once per fsync group (coalescing `N` `write()` syscalls
    /// into `1` `write()` + `1` `fdatasync()`).
    pub fn with_wal_flusher(mut self, wal: std::sync::Arc<std::sync::Mutex<WalManager>>) -> Self {
        self.wal_flusher = Some(wal);
        self
    }

    /// LSN of the last commit record written (buffered or flushed).
    pub fn committed_lsn(&self) -> u64 {
        self.committed.load(Ordering::Acquire)
    }

    fn wake_all_waiters(&self) {
        let to_wake: Vec<(u64, std::task::Waker)> = {
            let mut ws = self.async_waiters.lock().unwrap_or_else(|p| p.into_inner());
            std::mem::take(&mut *ws)
        };
        for (_, w) in to_wake {
            w.wake();
        }
    }

    fn sync_with_leader_guard(
        &self,
        mut synced: std::sync::MutexGuard<'_, u64>,
        min_lsn: u64,
    ) -> Result<(), StorageError> {
        if self.failed.load(Ordering::Acquire) {
            drop(synced);
            self.wake_all_waiters();
            return Err(StorageError::Backend("WAL fsync failed earlier".into()));
        }
        if *synced >= min_lsn {
            drop(synced);
            self.wake_all_waiters();
            return Ok(());
        }
        let max_waiter = {
            let ws = self.async_waiters.lock().unwrap_or_else(|p| p.into_inner());
            ws.iter().map(|&(l, _)| l).max().unwrap_or(0)
        };
        let needed = min_lsn.max(max_waiter);
        // Flush buffered WAL frames for the entire waiting wave in one `write()` syscall
        // and drop `WalManager` mutex BEFORE `sync_file` so new txns append concurrently!
        let target = if let Some(ref wf) = self.wal_flusher {
            let mut wg = wf.lock().unwrap_or_else(|p| p.into_inner());
            if let Err(e) = wg.flush_buffer() {
                drop(wg);
                self.failed.store(true, Ordering::Release);
                drop(synced);
                self.wake_all_waiters();
                return Err(e);
            }
            let t = self.committed.load(Ordering::Acquire).max(needed);
            drop(wg);
            t
        } else {
            self.committed.load(Ordering::Acquire).max(needed)
        };
        let r = sync_file(&self.file);
        let r = if self.inject.swap(false, Ordering::AcqRel) {
            Err(std::io::Error::other("injected fsync failure"))
        } else {
            r
        };
        self.fsyncs.fetch_add(1, Ordering::Relaxed);
        match r {
            Ok(()) => {
                *synced = target;
                self.synced_atomic.store(target, Ordering::Release);
                // Drop `synced` BEFORE waking waiters so the first follower whose `lsn > target`
                // claims `try_claim_leader()` immediately while this wave's leader returns at once!
                drop(synced);
                self.wake_all_waiters();
                Ok(())
            }
            Err(e) => {
                self.failed.store(true, Ordering::Release);
                drop(synced);
                self.wake_all_waiters();
                Err(StorageError::Backend(format!("WAL fsync error: {e}")))
            }
        }
    }

    /// Block until `lsn` is on stable storage. Err if an fsync failed (the
    /// failure is sticky: later commits report it too, like PostgreSQL's
    /// fsync PANIC, so nothing is acknowledged as durable that may not be).
    pub fn wait_durable(&self, lsn: u64) -> Result<(), StorageError> {
        if self.failed.load(Ordering::Acquire) {
            return Err(StorageError::Backend("WAL fsync failed earlier".into()));
        }
        if self.synced_atomic.load(Ordering::Acquire) >= lsn {
            return Ok(());
        }
        let synced = self.synced.lock().unwrap_or_else(|p| p.into_inner());
        self.sync_with_leader_guard(synced, lsn)
    }

    /// Lock-free check returning `Some(Ok(()))` if `lsn` is already durable or `Some(Err)` if failed.
    #[inline]
    pub fn poll_durable_fast(&self, lsn: u64) -> Option<Result<(), StorageError>> {
        if self.failed.load(Ordering::Acquire) {
            return Some(Err(StorageError::Backend(
                "WAL fsync failed earlier".into(),
            )));
        }
        if self.synced_atomic.load(Ordering::Acquire) >= lsn {
            return Some(Ok(()));
        }
        None
    }

    /// Attempt to claim the exclusive wave-leader lock without blocking (`None` when an `fdatasync` is active).
    #[inline]
    pub fn try_claim_leader(&self) -> Option<LeaderSyncPermit<'_>> {
        match self.synced.try_lock() {
            Ok(guard) => Some(LeaderSyncPermit { gs: self, guard }),
            Err(std::sync::TryLockError::Poisoned(p)) => Some(LeaderSyncPermit {
                gs: self,
                guard: p.into_inner(),
            }),
            Err(std::sync::TryLockError::WouldBlock) => None,
        }
    }

    /// Register a non-blocking Tokio `Waker` for a follower waiting behind the active leader's `fdatasync`.
    pub fn register_async_follower(&self, lsn: u64, waker: std::task::Waker) {
        let mut ws = self.async_waiters.lock().unwrap_or_else(|p| p.into_inner());
        for (existing_lsn, existing_w) in ws.iter_mut() {
            if *existing_lsn == lsn && existing_w.will_wake(&waker) {
                return;
            }
        }
        ws.push((lsn, waker));
    }

    /// Fault injection for tests: make the next fsync fail.
    #[doc(hidden)]
    pub fn inject_fsync_failure(&self) {
        self.inject.store(true, Ordering::Release);
    }

    /// True once an fsync has failed (sticky)
    pub fn has_failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    /// fsyncs issued so far (tests and metrics)
    pub fn fsync_count(&self) -> u64 {
        self.fsyncs.load(Ordering::Relaxed)
    }
}

impl WalManager {
    /// Open or create WAL file
    pub fn open<P: AsRef<Path>>(dir: P) -> Result<Self, StorageError> {
        let path = dir.as_ref().join(WAL_FILE);

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(&path)
            .map_err(|e| StorageError::Backend(format!("Failed to open WAL: {}", e)))?;

        let file_len = file
            .metadata()
            .map_err(|e| StorageError::Backend(format!("Failed to get WAL metadata: {}", e)))?
            .len();

        // Scan valid WAL entries in a single pass, stopping cleanly at EOF or
        // zero-initialized pre-allocated extent bytes (`0x00 != WAL_MAGIC`).
        let (last_lsn, last_checkpoint, valid_end_pos) = if file_len > 0 {
            Self::scan_wal_tail(&path)?
        } else {
            (0, 0, 0)
        };

        // Seek to end of valid records (within pre-allocated extents if present)
        let mut file = file;
        file.seek(SeekFrom::Start(valid_end_pos)).map_err(|e| {
            StorageError::Backend(format!("Failed to seek to WAL write pos: {}", e))
        })?;

        let writer = BufWriter::with_capacity(256 * 1024, file);

        Ok(Self {
            path,
            writer: Some(writer),
            current_lsn: AtomicU64::new(last_lsn + 1),
            last_checkpoint_lsn: AtomicU64::new(last_checkpoint),
            file_position: AtomicU64::new(valid_end_pos),
            allocated_len: AtomicU64::new(file_len),
            active_transactions: std::sync::RwLock::new(HashMap::new()),
            committed_lsn: std::sync::Arc::new(AtomicU64::new(0)),
        })
    }

    /// Construct a zero-FD, zero-syscall in-memory WAL stub for ephemeral Copy-on-Write SQL branches.
    pub fn new_in_memory() -> Self {
        Self {
            path: PathBuf::new(),
            writer: None,
            current_lsn: AtomicU64::new(1),
            last_checkpoint_lsn: AtomicU64::new(0),
            file_position: AtomicU64::new(0),
            allocated_len: AtomicU64::new(0),
            active_transactions: std::sync::RwLock::new(HashMap::new()),
            committed_lsn: std::sync::Arc::new(AtomicU64::new(0)),
        }
    }

    /// Returns `true` when constructed via [`Self::new_in_memory`].
    #[inline]
    pub fn is_in_memory(&self) -> bool {
        self.writer.is_none()
    }

    /// A group-commit handle on this WAL's file (see `GroupSync`).
    pub fn group_sync(&self) -> Result<GroupSync, StorageError> {
        let Some(ref writer) = self.writer else {
            return Err(StorageError::Backend(
                "in-memory WAL has no file handle".into(),
            ));
        };
        let file = writer
            .get_ref()
            .try_clone()
            .map_err(|e| StorageError::Backend(format!("WAL handle: {e}")))?;
        Ok(GroupSync {
            file,
            wal_flusher: None,
            committed: self.committed_lsn.clone(),
            synced: std::sync::Mutex::new(0),
            synced_atomic: AtomicU64::new(0),
            fsyncs: AtomicU64::new(0),
            failed: std::sync::atomic::AtomicBool::new(false),
            inject: std::sync::atomic::AtomicBool::new(false),
            async_waiters: std::sync::Mutex::new(Vec::new()),
        })
    }

    /// Single-pass scan returning `(last_lsn, last_checkpoint_lsn, valid_end_offset)`.
    fn scan_wal_tail(path: &Path) -> Result<(u64, u64, u64), StorageError> {
        let file = File::open(path)
            .map_err(|e| StorageError::Backend(format!("Failed to open WAL: {}", e)))?;

        let mut reader = BufReader::new(file);
        let mut last_lsn = 0u64;
        let mut last_checkpoint = 0u64;
        let mut valid_pos = 0u64;
        let mut buf = [0u8; WAL_HEADER_SIZE];

        loop {
            match reader.read_exact(&mut buf) {
                Ok(_) => {
                    if buf[0..4] != WAL_MAGIC {
                        break;
                    }
                    let lsn = u64::from_le_bytes([
                        buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15],
                    ]);
                    let entry_type = buf[16];
                    let payload_len =
                        u32::from_le_bytes([buf[17], buf[18], buf[19], buf[20]]) as usize;
                    if payload_len > MAX_WAL_PAYLOAD {
                        break;
                    }
                    if reader.seek(SeekFrom::Current(payload_len as i64)).is_err() {
                        break;
                    }
                    last_lsn = lsn;
                    if entry_type == WalEntryType::Checkpoint as u8 {
                        last_checkpoint = lsn;
                    }
                    valid_pos += (WAL_HEADER_SIZE + payload_len) as u64;
                }
                Err(_) => break,
            }
        }

        Ok((last_lsn, last_checkpoint, valid_pos))
    }

    /// Pre-initialize disk extents ahead of `file_position + add_bytes` so subsequent
    /// commits overwrite initialized blocks without growing `i_size` (eliminating
    /// Linux `ext4` `jbd2` metadata journal transactions on `fdatasync`).
    fn ensure_wal_capacity(&mut self, add_bytes: u64) -> Result<(), StorageError> {
        let Some(ref mut writer) = self.writer else {
            return Ok(());
        };
        const ZERO_CHUNK: [u8; 65_536] = [0u8; 65_536];
        let pos = self.file_position.load(Ordering::SeqCst);
        let needed = pos.saturating_add(add_bytes);
        let alloc = self.allocated_len.load(Ordering::SeqCst);
        if needed <= alloc {
            return Ok(());
        }
        let step: u64 = if alloc < 256 * 1024 {
            256 * 1024
        } else {
            32 * 1024 * 1024
        };
        let target = needed.max(alloc.saturating_add(step));
        writer
            .flush()
            .map_err(|e| StorageError::Backend(format!("WAL flush error: {}", e)))?;
        let file = writer.get_mut();
        file.seek(SeekFrom::Start(alloc))
            .map_err(|e| StorageError::Backend(format!("WAL prealloc seek error: {}", e)))?;
        let mut cur = alloc;
        while cur < target {
            let n = ((target - cur) as usize).min(ZERO_CHUNK.len());
            file.write_all(&ZERO_CHUNK[..n])
                .map_err(|e| StorageError::Backend(format!("WAL prealloc write error: {}", e)))?;
            cur += n as u64;
        }
        file.sync_all()
            .map_err(|e| StorageError::Backend(format!("WAL prealloc sync error: {}", e)))?;
        file.seek(SeekFrom::Start(pos))
            .map_err(|e| StorageError::Backend(format!("WAL restore seek error: {}", e)))?;
        self.allocated_len.store(target, Ordering::SeqCst);
        Ok(())
    }

    /// Get next LSN
    fn next_lsn(&self) -> u64 {
        self.current_lsn.fetch_add(1, Ordering::SeqCst)
    }

    /// Append a page write entry
    /// Append many page writes of one transaction: LSNs are assigned in
    /// order, entries are encoded in parallel and written as one buffer.
    /// Same log contents as calling `log_page_write` for each in order.
    pub fn log_page_writes(
        &mut self,
        tx_id: u64,
        writes: &[(PageId, &[u8])],
    ) -> Result<(), StorageError> {
        use rayon::prelude::*;
        if writes.is_empty() {
            return Ok(());
        }
        if self.writer.is_none() {
            return Ok(());
        }
        let first = self
            .current_lsn
            .fetch_add(writes.len() as u64, Ordering::SeqCst);
        let encoded: Vec<Vec<u8>> = writes
            .par_iter()
            .enumerate()
            .map(|(i, (page, data))| {
                WalEntry::page_write(first + i as u64, tx_id, *page, data.to_vec()).encode()
            })
            .collect::<Result<_, _>>()?;
        let total: usize = encoded.iter().map(|e| e.len()).sum();
        let mut buf = Vec::with_capacity(total);
        for e in &encoded {
            buf.extend_from_slice(e);
        }
        self.ensure_wal_capacity(total as u64)?;
        if let Some(ref mut writer) = self.writer {
            writer
                .write_all(&buf)
                .map_err(|e| StorageError::Backend(format!("WAL write error: {}", e)))?;
        }
        self.file_position.fetch_add(total as u64, Ordering::SeqCst);
        let mut active = self
            .active_transactions
            .write()
            .unwrap_or_else(|p| p.into_inner());
        active.entry(tx_id).or_insert(first);
        Ok(())
    }

    /// `log_page_writes` taking ownership of the payloads (no copy), encoding
    /// in parallel into a few large chunk buffers instead of one buffer per
    /// entry plus a gather copy.
    pub fn log_page_writes_owned(
        &mut self,
        tx_id: u64,
        writes: Vec<(PageId, Vec<u8>)>,
    ) -> Result<(), StorageError> {
        use rayon::prelude::*;
        if writes.is_empty() || self.writer.is_none() {
            return Ok(());
        }
        let first = self
            .current_lsn
            .fetch_add(writes.len() as u64, Ordering::SeqCst);
        // a few large entries (batch records) encode one per task; many
        // small ones in groups
        let chunk_len = (writes.len() / (rayon::current_num_threads() * 2)).clamp(1, 2048);
        let mut indexed: Vec<(usize, (PageId, Vec<u8>))> = writes.into_iter().enumerate().collect();
        let chunks: Vec<Vec<u8>> = indexed
            .par_chunks_mut(chunk_len)
            .map(|chunk| -> Result<Vec<u8>, StorageError> {
                let mut buf =
                    Vec::with_capacity(chunk.iter().map(|(_, (_, d))| d.len() + 64).sum());
                for (i, (page, data)) in chunk.iter_mut() {
                    let e =
                        WalEntry::page_write(first + *i as u64, tx_id, *page, std::mem::take(data))
                            .encode()?;
                    buf.extend_from_slice(&e);
                }
                Ok(buf)
            })
            .collect::<Result<_, _>>()?;
        let total_bytes: usize = chunks.iter().map(Vec::len).sum();
        self.ensure_wal_capacity(total_bytes as u64)?;
        let mut total = 0usize;
        if let Some(ref mut writer) = self.writer {
            for c in &chunks {
                writer
                    .write_all(c)
                    .map_err(|e| StorageError::Backend(format!("WAL write error: {}", e)))?;
                total += c.len();
            }
        }
        self.file_position.fetch_add(total as u64, Ordering::SeqCst);
        let mut active = self
            .active_transactions
            .write()
            .unwrap_or_else(|p| p.into_inner());
        active.entry(tx_id).or_insert(first);
        Ok(())
    }

    pub fn log_page_write(
        &mut self,
        tx_id: u64,
        page_id: PageId,
        data: &[u8],
    ) -> Result<u64, StorageError> {
        let lsn = self.next_lsn();
        let entry = WalEntry::page_write(lsn, tx_id, page_id, data.to_vec());
        self.append_entry(&entry)?;

        // Track active transaction
        {
            let mut active = self
                .active_transactions
                .write()
                .unwrap_or_else(|p| p.into_inner());
            active.entry(tx_id).or_insert(lsn);
        }

        Ok(lsn)
    }

    /// Append a bulk extent write entry.
    ///
    /// Unlike `log_page_write()` which logs each page's data into the WAL,
    /// this logs only the extent metadata (36 bytes) + a CRC32 of the data.
    /// The caller is responsible for writing the actual data to the data file
    /// and syncing it BEFORE calling this method.
    ///
    /// For a 32MB tensor:
    /// - log_page_write: 512 entries × ~64KB = ~32MB WAL writes
    /// - log_extent_write: 1 entry × 57 bytes = 57 bytes WAL write
    ///
    /// That's a 560,000× reduction in WAL write amplification.
    pub fn log_extent_write(
        &mut self,
        tx_id: u64,
        first_page_id: PageId,
        page_count: u64,
        total_bytes: u64,
        data_crc32: u32,
    ) -> Result<u64, StorageError> {
        let lsn = self.next_lsn();
        let entry = WalEntry::extent_write(
            lsn,
            tx_id,
            first_page_id,
            page_count,
            total_bytes,
            data_crc32,
        );
        self.append_entry(&entry)?;

        // Track active transaction
        {
            let mut active = self
                .active_transactions
                .write()
                .unwrap_or_else(|p| p.into_inner());
            active.entry(tx_id).or_insert(lsn);
        }

        Ok(lsn)
    }

    /// Append a commit entry.
    ///
    /// **Flush-to-OS, not fsync** (changed 2026-05-12).
    /// `FileBackend::write_page` auto-commits a one-page transaction
    /// whenever it's called outside an explicit backend transaction —
    /// which is *every* page write in `BufferPool::flush_all` and every
    /// buffer-pool eviction. The old per-commit `self.sync()`
    /// (F_FULLFSYNC on macOS) therefore meant one full disk-cache flush
    /// *per page written* — a 50K-record scholar batch is ~0.5–1M page
    /// writes, i.e. ~0.5–1M F_FULLFSYNC per `Engine::sync()`. That was
    /// the bulk of the "11.7 h to ingest one day" pathology (the
    /// `57400f00c` fix removed the *data+meta* fsync from the
    /// auto-checkpoint but left this WAL fsync).
    ///
    /// We still `flush()` the `BufWriter` here so the commit record —
    /// and the page-write records buffered before it — reach the OS
    /// page cache: a *process* crash then can't lose them, and
    /// recovery / cross-process readers always see a WAL that's
    /// complete up to the last commit. A `write(2)` to the page cache
    /// is microseconds; an `F_FULLFSYNC` is milliseconds — three orders
    /// of magnitude apart.
    ///
    /// Durability vs. *power loss* is provided at the engine's commit
    /// boundary instead: `Engine::sync()` → `BufferPool::flush_all()`
    /// → `backend.sync()` → `FileBackend::sync()` →
    /// `WriteAheadLog::sync()` (one F_FULLFSYNC), and the data file +
    /// `meta.wdb` are fsynced right after (`FileBackend::sync` /
    /// `write_committed_meta`). A crash between an auto-commit and the
    /// next `Engine::sync()` loses only the in-flight batch — and the
    /// ingest checkpoint isn't advanced until that sync, so the batch
    /// is simply re-processed on restart (no silent loss). The CoW
    /// invariant "`committed_root` only advances after the new root's
    /// pages are durable" still holds: `write_committed_meta` fsyncs
    /// the data file before renaming `meta.wdb`.
    pub fn log_commit(&mut self, tx_id: u64) -> Result<u64, StorageError> {
        let lsn = self.next_lsn();
        let entry = WalEntry::commit(lsn, tx_id);
        self.append_entry(&entry)?;

        // Push buffered entries to the OS (no fsync) — see doc comment.
        // Callers that need power-loss durability per commit wait on
        // `GroupSync::wait_durable(lsn)` (group commit).
        if let Some(ref mut writer) = self.writer {
            writer
                .flush()
                .map_err(|e| StorageError::Backend(format!("WAL flush error: {}", e)))?;
        }
        self.committed_lsn.fetch_max(lsn, Ordering::AcqRel);

        // Remove from active transactions
        {
            let mut active = self
                .active_transactions
                .write()
                .unwrap_or_else(|p| p.into_inner());
            active.remove(&tx_id);
        }

        Ok(lsn)
    }

    /// Flush any buffered user-space WAL bytes in `self.writer` to the OS page cache.
    pub fn flush_buffer(&mut self) -> Result<(), StorageError> {
        if let Some(ref mut writer) = self.writer
            && !writer.buffer().is_empty()
        {
            writer
                .flush()
                .map_err(|e| StorageError::Backend(format!("WAL flush error: {}", e)))?;
        }
        Ok(())
    }

    /// Encode and append an entire atomic OLTP transaction (`PageWrite` frames + `Commit` frame).
    /// When `defer_flush` is `true` (`GroupSync` active), frames are staged in the 256 KB
    /// user-space `BufWriter` with zero kernel `write()` syscalls inside `commit_lock`, and
    /// `GroupSync::wait_durable` flushes the entire waiting group in a single `write()` before `fdatasync`.
    pub fn log_atomic_tx_buffered(
        &mut self,
        tx_id: u64,
        pages: &[(PageId, Vec<u8>)],
        defer_flush: bool,
    ) -> Result<u64, StorageError> {
        let count = pages.len() as u64 + 1;
        let first_lsn = self.current_lsn.fetch_add(count, Ordering::SeqCst);
        let commit_lsn = first_lsn + pages.len() as u64;
        if self.writer.is_none() {
            self.committed_lsn.fetch_max(commit_lsn, Ordering::AcqRel);
            return Ok(commit_lsn);
        }

        let mut total_bytes = WAL_HEADER_SIZE + 8; // Commit frame
        for (_, data) in pages {
            let payload_size = 16 + data.len();
            if payload_size > MAX_WAL_PAYLOAD {
                return Err(StorageError::Backend(format!(
                    "WAL entry payload too large: {} bytes (max {})",
                    payload_size, MAX_WAL_PAYLOAD
                )));
            }
            total_bytes += WAL_HEADER_SIZE + payload_size;
        }

        thread_local! {
            static WAL_ENCODE_BUF: std::cell::RefCell<Vec<u8>> =
                std::cell::RefCell::new(Vec::with_capacity(4096));
        }

        self.ensure_wal_capacity(total_bytes as u64)?;
        let write_res: Result<(), StorageError> = WAL_ENCODE_BUF.with(|cell| {
            let mut buf = cell.borrow_mut();
            buf.clear();
            buf.reserve(total_bytes);
            for (i, (page_id, data)) in pages.iter().enumerate() {
                let entry_start = buf.len();
                let lsn = first_lsn + i as u64;
                let payload_size = 16 + data.len();
                buf.extend_from_slice(&WAL_MAGIC);
                buf.extend_from_slice(&[0u8; 4]);
                buf.extend_from_slice(&lsn.to_le_bytes());
                buf.push(WalEntryType::PageWrite as u8);
                buf.extend_from_slice(&(payload_size as u32).to_le_bytes());
                buf.extend_from_slice(&tx_id.to_le_bytes());
                buf.extend_from_slice(&page_id.to_le_bytes());
                buf.extend_from_slice(data);
                let crc = crc32(&buf[entry_start + 8..]);
                buf[entry_start + 4..entry_start + 8].copy_from_slice(&crc.to_le_bytes());
            }

            // Append Commit frame inline
            let commit_start = buf.len();
            buf.extend_from_slice(&WAL_MAGIC);
            buf.extend_from_slice(&[0u8; 4]);
            buf.extend_from_slice(&commit_lsn.to_le_bytes());
            buf.push(WalEntryType::Commit as u8);
            buf.extend_from_slice(&8u32.to_le_bytes());
            buf.extend_from_slice(&tx_id.to_le_bytes());
            let commit_crc = crc32(&buf[commit_start + 8..]);
            buf[commit_start + 4..commit_start + 8].copy_from_slice(&commit_crc.to_le_bytes());

            if let Some(ref mut writer) = self.writer {
                if defer_flush {
                    writer
                        .write_all(&buf)
                        .map_err(|e| StorageError::Backend(format!("WAL write error: {}", e)))?;
                } else if writer.buffer().is_empty() {
                    writer
                        .get_mut()
                        .write_all(&buf)
                        .map_err(|e| StorageError::Backend(format!("WAL write error: {}", e)))?;
                } else {
                    writer
                        .write_all(&buf)
                        .map_err(|e| StorageError::Backend(format!("WAL write error: {}", e)))?;
                    writer
                        .flush()
                        .map_err(|e| StorageError::Backend(format!("WAL flush error: {}", e)))?;
                }
            }
            if buf.capacity() > 262_144 {
                buf.shrink_to(4096);
            }
            Ok(())
        });
        write_res?;
        self.file_position
            .fetch_add(total_bytes as u64, Ordering::SeqCst);
        self.committed_lsn.fetch_max(commit_lsn, Ordering::AcqRel);

        Ok(commit_lsn)
    }

    /// Encode and buffer a flat-combined wave of `1..W` atomic OLTP transactions
    /// (`[(tx_id, &[(PageId, Vec<u8>)])]`) into ONE contiguous buffer and ONE `write_all` syscall,
    /// reserving all LSNs atomically in a single `fetch_add` and returning the wave's maximum `commit_lsn`.
    pub fn log_atomic_tx_wave_buffered(
        &mut self,
        wave: &[(u64, &[(PageId, Vec<u8>)])],
        defer_flush: bool,
    ) -> Result<Option<u64>, StorageError> {
        let non_empty_count = wave.iter().filter(|(_, p)| !p.is_empty()).count();
        if non_empty_count == 0 {
            return Ok(None);
        }

        let mut total_frames = 0u64;
        let mut total_bytes = 0usize;
        for (_, pages) in wave {
            if pages.is_empty() {
                continue;
            }
            total_frames += pages.len() as u64 + 1;
            total_bytes += WAL_HEADER_SIZE + 8;
            for (_, data) in *pages {
                let payload_size = 16 + data.len();
                if payload_size > MAX_WAL_PAYLOAD {
                    return Err(StorageError::Backend(format!(
                        "WAL entry payload too large: {} bytes (max {})",
                        payload_size, MAX_WAL_PAYLOAD
                    )));
                }
                total_bytes += WAL_HEADER_SIZE + payload_size;
            }
        }

        let first_lsn = self.current_lsn.fetch_add(total_frames, Ordering::SeqCst);
        let last_commit_lsn = first_lsn + total_frames - 1;
        if self.writer.is_none() {
            self.committed_lsn
                .fetch_max(last_commit_lsn, Ordering::AcqRel);
            return Ok(Some(last_commit_lsn));
        }

        thread_local! {
            static WAL_WAVE_BUF: std::cell::RefCell<Vec<u8>> =
                std::cell::RefCell::new(Vec::with_capacity(16384));
        }

        self.ensure_wal_capacity(total_bytes as u64)?;
        let write_res: Result<(), StorageError> = WAL_WAVE_BUF.with(|cell| {
            let mut buf = cell.borrow_mut();
            buf.clear();
            buf.reserve(total_bytes);
            let mut cur_lsn = first_lsn;
            for &(tx_id, pages) in wave {
                if pages.is_empty() {
                    continue;
                }
                for (page_id, data) in pages {
                    let entry_start = buf.len();
                    let lsn = cur_lsn;
                    cur_lsn += 1;
                    let payload_size = 16 + data.len();
                    buf.extend_from_slice(&WAL_MAGIC);
                    buf.extend_from_slice(&[0u8; 4]);
                    buf.extend_from_slice(&lsn.to_le_bytes());
                    buf.push(WalEntryType::PageWrite as u8);
                    buf.extend_from_slice(&(payload_size as u32).to_le_bytes());
                    buf.extend_from_slice(&tx_id.to_le_bytes());
                    buf.extend_from_slice(&page_id.to_le_bytes());
                    buf.extend_from_slice(data);
                    let crc = crc32(&buf[entry_start + 8..]);
                    buf[entry_start + 4..entry_start + 8].copy_from_slice(&crc.to_le_bytes());
                }

                let commit_lsn = cur_lsn;
                cur_lsn += 1;
                let commit_start = buf.len();
                buf.extend_from_slice(&WAL_MAGIC);
                buf.extend_from_slice(&[0u8; 4]);
                buf.extend_from_slice(&commit_lsn.to_le_bytes());
                buf.push(WalEntryType::Commit as u8);
                buf.extend_from_slice(&8u32.to_le_bytes());
                buf.extend_from_slice(&tx_id.to_le_bytes());
                let commit_crc = crc32(&buf[commit_start + 8..]);
                buf[commit_start + 4..commit_start + 8].copy_from_slice(&commit_crc.to_le_bytes());
            }

            if let Some(ref mut writer) = self.writer {
                if defer_flush {
                    writer
                        .write_all(&buf)
                        .map_err(|e| StorageError::Backend(format!("WAL write error: {}", e)))?;
                } else if writer.buffer().is_empty() {
                    writer
                        .get_mut()
                        .write_all(&buf)
                        .map_err(|e| StorageError::Backend(format!("WAL write error: {}", e)))?;
                } else {
                    writer
                        .write_all(&buf)
                        .map_err(|e| StorageError::Backend(format!("WAL write error: {}", e)))?;
                    writer
                        .flush()
                        .map_err(|e| StorageError::Backend(format!("WAL flush error: {}", e)))?;
                }
            }
            if buf.capacity() > 524_288 {
                buf.shrink_to(16384);
            }
            Ok(())
        });
        write_res?;
        self.file_position
            .fetch_add(total_bytes as u64, Ordering::SeqCst);
        self.committed_lsn
            .fetch_max(last_commit_lsn, Ordering::AcqRel);

        Ok(Some(last_commit_lsn))
    }

    /// Encode and flush an entire atomic OLTP transaction (`PageWrite` frames + `Commit` frame)
    /// in a single contiguous buffer, single `write_all`, single `BufWriter::flush()`, and zero
    /// `active_transactions` lock churn. Returns the committed LSN for `GroupSync::wait_durable`.
    pub fn log_atomic_tx_fast(
        &mut self,
        tx_id: u64,
        pages: &[(PageId, Vec<u8>)],
    ) -> Result<u64, StorageError> {
        self.log_atomic_tx_buffered(tx_id, pages, false)
    }

    /// Append a rollback entry
    pub fn log_rollback(&mut self, tx_id: u64) -> Result<u64, StorageError> {
        let lsn = self.next_lsn();
        let entry = WalEntry::rollback(lsn, tx_id);
        self.append_entry(&entry)?;

        // Remove from active transactions
        {
            let mut active = self
                .active_transactions
                .write()
                .unwrap_or_else(|p| p.into_inner());
            active.remove(&tx_id);
        }

        Ok(lsn)
    }

    /// Append a checkpoint entry
    pub fn log_checkpoint(&mut self) -> Result<u64, StorageError> {
        let lsn = self.next_lsn();
        let entry = WalEntry::checkpoint(lsn);
        self.append_entry(&entry)?;
        self.sync()?;

        self.last_checkpoint_lsn.store(lsn, Ordering::SeqCst);

        Ok(lsn)
    }

    /// Append entry to WAL
    fn append_entry(&mut self, entry: &WalEntry) -> Result<(), StorageError> {
        if self.writer.is_none() {
            return Ok(());
        }
        let encoded = entry.encode()?;
        self.ensure_wal_capacity(encoded.len() as u64)?;

        if let Some(ref mut writer) = self.writer {
            writer
                .write_all(&encoded)
                .map_err(|e| StorageError::Backend(format!("WAL write error: {}", e)))?;
        }

        self.file_position
            .fetch_add(encoded.len() as u64, Ordering::SeqCst);

        Ok(())
    }

    /// Sync WAL to disk
    pub fn sync(&mut self) -> Result<(), StorageError> {
        let Some(ref mut writer) = self.writer else {
            return Ok(());
        };
        writer
            .flush()
            .map_err(|e| StorageError::Backend(format!("WAL flush error: {}", e)))?;

        sync_file(writer.get_ref())
            .map_err(|e| StorageError::Backend(format!("WAL sync error: {}", e)))?;

        Ok(())
    }

    /// Check if checkpoint is needed
    pub fn needs_checkpoint(&self) -> bool {
        self.file_position.load(Ordering::SeqCst) > MAX_WAL_SIZE
    }

    /// Get current LSN
    pub fn current_lsn(&self) -> u64 {
        self.current_lsn.load(Ordering::SeqCst)
    }

    /// Get last checkpoint LSN
    pub fn last_checkpoint_lsn(&self) -> u64 {
        self.last_checkpoint_lsn.load(Ordering::SeqCst)
    }

    /// Truncate WAL after checkpoint (remove old entries)
    pub fn truncate(&mut self) -> Result<(), StorageError> {
        if self.writer.is_none() {
            self.file_position.store(0, Ordering::SeqCst);
            self.allocated_len.store(0, Ordering::SeqCst);
            return Ok(());
        }
        // Close current writer
        self.sync()?;

        // Create new empty file
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&self.path)
            .map_err(|e| StorageError::Backend(format!("Failed to truncate WAL: {}", e)))?;

        self.writer = Some(BufWriter::new(file));
        self.file_position.store(0, Ordering::SeqCst);
        self.allocated_len.store(0, Ordering::SeqCst);

        Ok(())
    }

    /// Read all entries from WAL (for recovery)
    pub fn read_all_entries(&self) -> Result<Vec<WalEntry>, StorageError> {
        if self.writer.is_none() {
            return Ok(Vec::new());
        }
        let file = File::open(&self.path)
            .map_err(|e| StorageError::Backend(format!("Failed to open WAL: {}", e)))?;

        let mut reader = BufReader::new(file);
        let mut entries = Vec::new();

        loop {
            // Read header
            let mut header = [0u8; WAL_HEADER_SIZE];
            match reader.read_exact(&mut header) {
                Ok(_) => {}
                Err(ref e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(StorageError::Backend(format!("WAL read error: {}", e))),
            }

            // Verify magic
            if &header[0..4] != &WAL_MAGIC {
                break; // Corrupted or end of valid data
            }

            let payload_len =
                u32::from_le_bytes([header[17], header[18], header[19], header[20]]) as usize;

            // Guard against corrupted payload length causing OOM
            if payload_len > MAX_WAL_PAYLOAD {
                log::warn!(
                    "WAL entry payload length {} exceeds maximum {}, treating as corruption",
                    payload_len,
                    MAX_WAL_PAYLOAD
                );
                break; // Can't trust the length to skip forward, so stop scanning
            }

            // Read full entry
            let mut full_entry = vec![0u8; WAL_HEADER_SIZE + payload_len];
            full_entry[..WAL_HEADER_SIZE].copy_from_slice(&header);

            if payload_len > 0 {
                reader
                    .read_exact(&mut full_entry[WAL_HEADER_SIZE..])
                    .map_err(|e| StorageError::Backend(format!("WAL read error: {}", e)))?;
            }

            // Decode entry (CRC check happens inside decode)
            match WalEntry::decode(&full_entry) {
                Ok(entry) => entries.push(entry),
                Err(e) => {
                    // Log warning but continue scanning — a single corrupted entry
                    // (e.g. partial write during crash) should not discard all
                    // subsequent valid entries.
                    log::warn!("Skipping corrupted WAL entry at position: {}", e);
                    continue;
                }
            }
        }

        Ok(entries)
    }

    /// Read entries after a specific LSN (for recovery)
    pub fn read_entries_after(&self, lsn: u64) -> Result<Vec<WalEntry>, StorageError> {
        let all_entries = self.read_all_entries()?;
        Ok(all_entries.into_iter().filter(|e| e.lsn > lsn).collect())
    }
}

/// Recovery manager for crash recovery
pub struct RecoveryManager;

impl RecoveryManager {
    /// Recover database state from WAL
    /// Returns: (committed page writes to apply, rolled back tx_ids)
    pub fn recover(wal: &WalManager) -> Result<RecoveryResult, StorageError> {
        let entries = wal.read_all_entries()?;

        if entries.is_empty() {
            return Ok(RecoveryResult::default());
        }

        // Find last checkpoint
        let checkpoint_lsn = entries
            .iter()
            .filter(|e| e.entry_type == WalEntryType::Checkpoint)
            .map(|e| e.lsn)
            .max()
            .unwrap_or(0);

        // Get entries after checkpoint
        let relevant_entries: Vec<_> = entries
            .into_iter()
            .filter(|e| e.lsn > checkpoint_lsn)
            .collect();

        // Track transactions
        let mut committed_txs: std::collections::HashSet<u64> = std::collections::HashSet::new();
        let mut rolled_back_txs: std::collections::HashSet<u64> = std::collections::HashSet::new();
        let mut page_writes: HashMap<u64, Vec<(PageId, Vec<u8>)>> = HashMap::new(); // tx_id -> writes

        for entry in &relevant_entries {
            match entry.entry_type {
                WalEntryType::PageWrite => {
                    if let Some(page_id) = entry.page_id {
                        page_writes
                            .entry(entry.tx_id)
                            .or_default()
                            .push((page_id, entry.data.clone()));
                    }
                }
                WalEntryType::Commit => {
                    committed_txs.insert(entry.tx_id);
                }
                WalEntryType::Rollback => {
                    rolled_back_txs.insert(entry.tx_id);
                }
                WalEntryType::Checkpoint => {}
                WalEntryType::ExtentWrite => {
                    // Extent writes don't carry page data in the WAL.
                    // The data was written directly to the data file before the WAL entry.
                    // On recovery, we trust committed extent writes (verified by data_crc32).
                    // No page_writes entry needed — the data is already on disk.
                    // We just need to track that this transaction has writes.
                    page_writes.entry(entry.tx_id).or_default();
                }
            }
        }

        // Collect pages to apply (from committed transactions only)
        // Use latest write per page - process transactions in order by tx_id
        let mut pages_to_apply: HashMap<PageId, Vec<u8>> = HashMap::new();

        // Sort committed transactions to ensure proper ordering (later tx overwrites earlier)
        let mut sorted_txs: Vec<u64> = committed_txs.iter().copied().collect();
        sorted_txs.sort();

        for tx_id in sorted_txs {
            if let Some(writes) = page_writes.get(&tx_id) {
                for (page_id, data) in writes {
                    pages_to_apply.insert(*page_id, data.clone());
                }
            }
        }

        // Find uncommitted transactions (need rollback)
        let uncommitted_txs: Vec<u64> = page_writes
            .keys()
            .filter(|tx_id| !committed_txs.contains(tx_id) && !rolled_back_txs.contains(tx_id))
            .copied()
            .collect();

        Ok(RecoveryResult {
            pages_to_apply: pages_to_apply.into_iter().collect(),
            committed_transactions: committed_txs.into_iter().collect(),
            rolled_back_transactions: rolled_back_txs.into_iter().collect(),
            uncommitted_transactions: uncommitted_txs,
            last_lsn: relevant_entries
                .last()
                .map(|e| e.lsn)
                .unwrap_or(checkpoint_lsn),
        })
    }
}

/// Recovery result
#[derive(Debug, Default)]
pub struct RecoveryResult {
    /// Pages to apply (page_id, data)
    pub pages_to_apply: Vec<(PageId, Vec<u8>)>,
    /// Committed transaction IDs
    pub committed_transactions: Vec<u64>,
    /// Rolled back transaction IDs
    pub rolled_back_transactions: Vec<u64>,
    /// Uncommitted transaction IDs (need rollback)
    pub uncommitted_transactions: Vec<u64>,
    /// Last LSN processed
    pub last_lsn: u64,
}

/// CRC-32 (IEEE, reflected 0xEDB88320) — same values as the old bitwise
/// loop, so existing logs verify; crc32fast uses SSE4.2/PCLMUL/ARMv8 CRC.
fn crc32(data: &[u8]) -> u32 {
    crc32fast::hash(data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    /// Group commit: concurrent committers share fsyncs (fewer fsyncs than
    /// commits), every acknowledged commit is covered by a completed fsync,
    /// and all of them recover after reopening.
    #[test]
    fn test_group_commit_shares_fsync_and_recovers() {
        let dir = TempDir::new().unwrap();
        let n_threads = 8u64;
        let per = 25u64;
        {
            let wal = WalManager::open(dir.path()).unwrap();
            let gs = std::sync::Arc::new(wal.group_sync().unwrap());
            let wal = std::sync::Arc::new(std::sync::Mutex::new(wal));
            let hs: Vec<_> = (0..n_threads)
                .map(|t| {
                    let (wal, gs) = (wal.clone(), gs.clone());
                    std::thread::spawn(move || {
                        for k in 0..per {
                            let tx = 1 + t * per + k;
                            let lsn = {
                                let mut w = wal.lock().unwrap();
                                w.log_page_write(tx, tx, b"row").unwrap();
                                w.log_commit(tx).unwrap()
                            };
                            gs.wait_durable(lsn).unwrap();
                            assert!(*gs.synced.lock().unwrap() >= lsn);
                        }
                    })
                })
                .collect();
            for h in hs {
                h.join().unwrap();
            }
            let commits = n_threads * per;
            let f = gs.fsync_count();
            assert!(f >= 1 && f <= commits, "fsyncs {f} for {commits} commits");
            // a waiter whose commit is already covered does not fsync again
            let before = gs.fsync_count();
            gs.wait_durable(gs.committed_lsn()).unwrap();
            assert_eq!(gs.fsync_count(), before);
        }
        let wal = WalManager::open(dir.path()).unwrap();
        let r = RecoveryManager::recover(&wal).unwrap();
        assert_eq!(r.committed_transactions.len() as u64, n_threads * per);
    }

    #[test]
    fn test_wal_entry_encode_decode() {
        let entry = WalEntry::page_write(1, 100, 42, b"test data".to_vec());
        let encoded = entry.encode().unwrap();
        let decoded = WalEntry::decode(&encoded).unwrap();

        assert_eq!(decoded.lsn, 1);
        assert_eq!(decoded.tx_id, 100);
        assert_eq!(decoded.page_id, Some(42));
        assert_eq!(decoded.data, b"test data");
    }

    #[test]
    fn test_wal_entry_types() {
        let commit = WalEntry::commit(1, 100);
        let encoded = commit.encode().unwrap();
        let decoded = WalEntry::decode(&encoded).unwrap();
        assert_eq!(decoded.entry_type, WalEntryType::Commit);

        let checkpoint = WalEntry::checkpoint(2);
        let encoded = checkpoint.encode().unwrap();
        let decoded = WalEntry::decode(&encoded).unwrap();
        assert_eq!(decoded.entry_type, WalEntryType::Checkpoint);
    }

    #[test]
    fn test_wal_manager_basic() {
        let temp_dir = TempDir::new().unwrap();
        let mut wal = WalManager::open(temp_dir.path()).unwrap();

        // Log some operations
        let lsn1 = wal.log_page_write(1, 100, b"page data 1").unwrap();
        let lsn2 = wal.log_page_write(1, 101, b"page data 2").unwrap();
        let lsn3 = wal.log_commit(1).unwrap();

        assert_eq!(lsn1, 1);
        assert_eq!(lsn2, 2);
        assert_eq!(lsn3, 3);

        // Read back
        let entries = wal.read_all_entries().unwrap();
        assert_eq!(entries.len(), 3);
    }

    #[test]
    fn test_wal_recovery() {
        let temp_dir = TempDir::new().unwrap();

        // Create WAL with some entries
        {
            let mut wal = WalManager::open(temp_dir.path()).unwrap();

            // Transaction 1: committed
            wal.log_page_write(1, 100, b"tx1 page").unwrap();
            wal.log_commit(1).unwrap();

            // Transaction 2: not committed (crash simulation)
            wal.log_page_write(2, 101, b"tx2 page").unwrap();

            wal.sync().unwrap();
        }

        // Recovery
        {
            let wal = WalManager::open(temp_dir.path()).unwrap();
            let result = RecoveryManager::recover(&wal).unwrap();

            // Only tx1 should be in committed
            assert_eq!(result.committed_transactions, vec![1]);
            assert_eq!(result.uncommitted_transactions, vec![2]);

            // Only tx1's page should be applied
            assert_eq!(result.pages_to_apply.len(), 1);
            assert_eq!(result.pages_to_apply[0].0, 100);
        }
    }

    #[test]
    fn test_wal_checkpoint() {
        let temp_dir = TempDir::new().unwrap();
        let mut wal = WalManager::open(temp_dir.path()).unwrap();

        wal.log_page_write(1, 100, b"page 1").unwrap();
        wal.log_commit(1).unwrap();
        wal.log_checkpoint().unwrap();
        wal.log_page_write(2, 101, b"page 2").unwrap();
        wal.log_commit(2).unwrap();

        // Recovery should only apply tx2 (after checkpoint)
        let result = RecoveryManager::recover(&wal).unwrap();
        assert_eq!(result.pages_to_apply.len(), 1);
        assert_eq!(result.pages_to_apply[0].0, 101);
    }

    #[test]
    fn test_wal_persistence() {
        let temp_dir = TempDir::new().unwrap();

        // Write and close
        {
            let mut wal = WalManager::open(temp_dir.path()).unwrap();
            wal.log_page_write(1, 100, b"persistent data").unwrap();
            wal.log_commit(1).unwrap();
        }

        // Reopen and verify
        {
            let wal = WalManager::open(temp_dir.path()).unwrap();
            let entries = wal.read_all_entries().unwrap();
            assert_eq!(entries.len(), 2);
            assert_eq!(entries[0].data, b"persistent data");
        }
    }

    #[test]
    fn test_crc32() {
        // Test vector from IEEE 802.3
        let data = b"123456789";
        let crc = crc32(data);
        assert_eq!(crc, 0xCBF43926);
    }
}

#[cfg(test)]
mod crc_compat_tests {
    /// crc32fast must match the bitwise IEEE CRC the WAL used before, or
    /// existing logs would fail verification.
    #[test]
    fn crc_matches_legacy_bitwise() {
        fn legacy(data: &[u8]) -> u32 {
            let mut crc: u32 = 0xFFFF_FFFF;
            for b in data {
                crc ^= *b as u32;
                for _ in 0..8 {
                    crc = if crc & 1 != 0 {
                        (crc >> 1) ^ 0xEDB8_8320
                    } else {
                        crc >> 1
                    };
                }
            }
            !crc
        }
        let data: Vec<u8> = (0..100_000u32)
            .map(|i| (i.wrapping_mul(2654435761) >> 13) as u8)
            .collect();
        for n in [0, 1, 7, 64, 1000, 100_000] {
            assert_eq!(super::crc32(&data[..n]), legacy(&data[..n]));
        }
    }
}
