//! Durable AmorphicStore with Write-Ahead Logging
//!
//! This module wraps AmorphicStore with WAL-based durability, ensuring crash recovery.
//!
//! ## Recovery Semantics
//!
//! On startup, the DurableAmorphicStore:
//! 1. Opens the WAL file
//! 2. Replays committed transactions
//! 3. Discards uncommitted changes
//!
//! ## Transaction Model
//!
//! Each `ingest_*` operation is its own transaction:
//! 1. Log the record data to WAL
//! 2. Apply to in-memory store
//! 3. Commit (sync to disk)
//!
//! For batch operations, use `begin_batch()` and `commit_batch()`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use joule_db_local::storage::wal::{GroupSync, RecoveryManager, RecoveryResult, WalManager};

use joule_db_hdc::BinaryHV;

use crate::{AmorphicError, AmorphicRecord, AmorphicResult, AmorphicStore, RecordId, Value};

/// Durable wrapper for AmorphicStore with WAL-based crash recovery
///
/// All write operations are logged to the WAL before being applied,
/// ensuring data survives crashes.
pub struct DurableAmorphicStore {
    /// The underlying in-memory store
    store: AmorphicStore,

    /// Write-ahead log manager (independently mutex-protected so OLTP WAL serialization
    /// and OS page-cache flushes never block concurrent `AmorphicStore` SQL readers)
    wal: std::sync::Arc<std::sync::Mutex<WalManager>>,

    /// Transaction counter
    tx_counter: std::sync::Arc<AtomicU64>,

    /// Database directory path
    path: PathBuf,

    /// Active batch transaction (if any)
    active_batch: Option<BatchTransaction>,

    /// Columnar bulk batches committed to the WAL but not yet materialized
    /// into row records / indexes (FIFO; ids ascending). `pending_off` is
    /// how many rows of the front batch are already materialized.
    pending: std::collections::VecDeque<std::sync::Arc<crate::column_batch::ColumnBatch>>,
    pending_off: usize,
    pending_rows: usize,
    /// Generation bumps from columnar ingests, and the store generation
    /// bumps caused by materializing them (which change no visible data)
    col_gen: u64,
    mat_gen: u64,
}

/// A batch transaction for grouping multiple operations
struct BatchTransaction {
    tx_id: u64,
    records: Vec<(RecordId, Vec<u8>)>,
}

/// Serializable record representation for WAL (legacy format, kept for backward compat)
#[derive(serde::Serialize, serde::Deserialize)]
struct WalRecordData {
    /// Record ID assigned
    id: RecordId,
    /// Field data (JSON serialized)
    fields: HashMap<String, Value>,
    /// Edges (if any)
    edges: Vec<(String, RecordId)>,
    /// Timestamp (if any)
    timestamp: Option<u64>,
}

/// Tagged WAL operation for new operation types (delete, update, edge)
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(tag = "op")]
enum WalOperation {
    /// Ingest a record (same data as WalRecordData)
    #[serde(rename = "ingest")]
    Ingest {
        id: RecordId,
        fields: HashMap<String, Value>,
        edges: Vec<(String, RecordId)>,
        timestamp: Option<u64>,
    },
    /// Ingest an edge between two named entities
    #[serde(rename = "ingest_edge")]
    IngestEdge {
        source: String,
        relation: String,
        target: String,
    },
    /// Delete a record by ID
    #[serde(rename = "delete")]
    Delete { id: RecordId },
    /// A chunk of batch-ingested records in one entry: column names once,
    /// then one value per column per row (`None` = field absent).
    #[serde(rename = "ingest_chunk")]
    IngestChunk {
        ids: Vec<RecordId>,
        columns: Vec<String>,
        rows: Vec<Vec<Option<Value>>>,
    },
    /// Delete many records in one entry (DROP TABLE, bulk DELETE)
    #[serde(rename = "delete_batch")]
    DeleteBatch { ids: Vec<RecordId> },
    /// Update specific fields of a record
    #[serde(rename = "update_fields")]
    UpdateFields {
        id: RecordId,
        updates: HashMap<String, Value>,
    },
}

impl DurableAmorphicStore {
    fn lock_wal(&self) -> std::sync::MutexGuard<'_, WalManager> {
        self.wal.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Shared WAL handle so OLTP commits can write and flush WAL frames without holding
    /// the `DurableAmorphicStore` `RwLockWriteGuard`.
    pub fn wal_handle(&self) -> std::sync::Arc<std::sync::Mutex<WalManager>> {
        self.wal.clone()
    }

    /// Shared atomic transaction counter handle.
    pub fn tx_counter_handle(&self) -> std::sync::Arc<AtomicU64> {
        self.tx_counter.clone()
    }

    /// Shared atomic `RecordId` counter handle.
    pub fn next_id_handle(&self) -> std::sync::Arc<AtomicU64> {
        self.store.next_id_counter()
    }

    /// Encode a single `Delete` WAL payload without acquiring any store lock.
    pub fn encode_delete_wal(id: RecordId) -> AmorphicResult<Vec<u8>> {
        let op = WalOperation::Delete { id };
        serde_json::to_vec(&op)
            .map_err(|e| AmorphicError::IngestionError(format!("Serialization failed: {}", e)))
    }

    /// Apply an already-WAL-committed OLTP `INSERT` to primary RAM storage (`HOT` deferred secondary indexes).
    pub fn apply_oltp_ram_insert(
        &mut self,
        id: RecordId,
        fields: HashMap<String, Value>,
    ) -> AmorphicResult<()> {
        self.store.apply_oltp_hot_insert(id, fields)
    }

    /// Apply an already-WAL-committed OLTP `UPDATE` to primary RAM storage (`HOT` deferred secondary indexes).
    pub fn apply_oltp_ram_update(
        &mut self,
        id: RecordId,
        updates: HashMap<String, Value>,
    ) -> AmorphicResult<()> {
        self.store.apply_oltp_hot_update(id, updates)
    }

    /// Number of `HOT` secondary/columnar index operations awaiting lazy catch-up.
    #[inline]
    pub fn pending_secondary_indexes(&self) -> usize {
        self.store.pending_secondary_indexes()
    }

    /// Flush all queued `HOT` secondary/columnar index operations.
    pub fn catch_up_secondary_indexes(&mut self) -> usize {
        self.store.catch_up_secondary_indexes()
    }

    /// Apply an already-WAL-committed OLTP `DELETE` to in-memory indexes.
    pub fn apply_oltp_ram_delete(&mut self, id: RecordId) -> AmorphicResult<()> {
        self.store.delete(id)
    }

    /// Group-commit handle for this store's WAL: after a write lock is
    /// released, `wait_durable(committed_lsn())` makes every commit made so
    /// far power-loss durable, sharing one fsync among concurrent writers.
    pub fn group_sync(&self) -> AmorphicResult<GroupSync> {
        let gs = self
            .lock_wal()
            .group_sync()
            .map_err(|e| AmorphicError::IngestionError(e.to_string()))?;
        Ok(gs.with_wal_flusher(self.wal.clone()))
    }

    /// Open or create a durable AmorphicStore at the given directory
    ///
    /// This will:
    /// 1. Open/create the WAL file
    /// 2. Recover any committed but not applied transactions
    /// 3. Initialize the in-memory store
    pub fn open<P: AsRef<Path>>(dir: P) -> AmorphicResult<Self> {
        let path = dir.as_ref().to_path_buf();

        // Create directory if it doesn't exist
        std::fs::create_dir_all(&path).map_err(|e| {
            AmorphicError::IngestionError(format!("Failed to create directory: {}", e))
        })?;

        // Open WAL manager
        let wal = WalManager::open(&path)
            .map_err(|e| AmorphicError::IngestionError(format!("Failed to open WAL: {}", e)))?;

        // Create empty store
        let mut store = AmorphicStore::new();

        // Recover from WAL
        let recovery_result = RecoveryManager::recover(&wal)
            .map_err(|e| AmorphicError::IngestionError(format!("Recovery failed: {}", e)))?;

        // Apply recovered records
        Self::apply_recovery(&mut store, &recovery_result)?;

        // Determine next transaction ID
        let max_tx_id = recovery_result
            .committed_transactions
            .iter()
            .max()
            .copied()
            .unwrap_or(0);

        Ok(Self {
            store,
            wal: std::sync::Arc::new(std::sync::Mutex::new(wal)),
            tx_counter: std::sync::Arc::new(AtomicU64::new(max_tx_id + 1)),
            path,
            active_batch: None,
            pending: Default::default(),
            pending_off: 0,
            pending_rows: 0,
            col_gen: 0,
            mat_gen: 0,
        })
    }

    /// Construct a pure-RAM `DurableAmorphicStore` backed by [`WalManager::new_in_memory`]
    /// (`0` disk directories, `0` file descriptors, `0` syscalls — designed for sub-millisecond
    /// ephemeral Copy-on-Write SQL branch executors).
    pub fn new_in_memory() -> Self {
        Self {
            store: AmorphicStore::new(),
            wal: std::sync::Arc::new(std::sync::Mutex::new(WalManager::new_in_memory())),
            tx_counter: std::sync::Arc::new(AtomicU64::new(1)),
            path: PathBuf::new(),
            active_batch: None,
            pending: Default::default(),
            pending_off: 0,
            pending_rows: 0,
            col_gen: 0,
            mat_gen: 0,
        }
    }

    /// Returns `true` when constructed via [`Self::new_in_memory`].
    pub fn is_in_memory(&self) -> bool {
        self.lock_wal().is_in_memory()
    }

    /// Apply recovery result to the store
    ///
    /// Handles both legacy WalRecordData format and new WalOperation format.
    /// Operations are sorted by page_id to ensure correct replay order:
    /// ingest operations use small record IDs as page_ids, while delete/update
    /// operations use virtual page_ids near u64::MAX, so ascending sort
    /// guarantees ingests are replayed before mutations.
    fn apply_recovery(store: &mut AmorphicStore, result: &RecoveryResult) -> AmorphicResult<()> {
        let mut applied = 0usize;

        // Replay record ingests (`page_id < 1 << 62`) first in ascending `RecordId` order,
        // followed by virtual `Update`/`Delete`/`IngestEdge` pages (`u64::MAX - tx_id * 65536 - op_idx - 1`)
        // in chronological `(tx_id, op_idx)` commit order (`u64::MAX - page_id` ascending!).
        let mut sorted_pages: Vec<_> = result.pages_to_apply.iter().collect();
        sorted_pages.sort_by_key(|(page_id, _)| {
            let pid = *page_id;
            if pid < (1u64 << 62) {
                (0u8, pid)
            } else {
                (1u8, u64::MAX - pid)
            }
        });

        for (_page_id, data) in sorted_pages {
            // Binary columnar batch (JWB1) first, then the JSON formats
            // older databases wrote (tagged WalOperation, legacy WalRecordData)
            if crate::wal_codec::is_binary(data) {
                match crate::wal_codec::decode_chunk(data) {
                    Ok(rows) => {
                        for (id, fields) in rows {
                            store.apply_recovered_record(id, fields, vec![], None)?;
                        }
                    }
                    Err(e) => {
                        eprintln!("⚠ Skipping corrupt binary WAL record during recovery: {e}");
                        continue;
                    }
                }
            } else if crate::wal_codec::is_binary_update(data) {
                match crate::wal_codec::decode_update(data) {
                    Ok((id, updates)) => {
                        let _ = store.update_fields_deferred_holo(id, updates);
                    }
                    Err(e) => {
                        eprintln!("⚠ Skipping corrupt JWU1 WAL update during recovery: {e}");
                        continue;
                    }
                }
            } else if let Ok(op) = serde_json::from_slice::<WalOperation>(data) {
                match op {
                    WalOperation::Ingest {
                        id,
                        fields,
                        edges,
                        timestamp,
                    } => {
                        store.apply_recovered_record(id, fields, edges, timestamp)?;
                    }
                    WalOperation::IngestEdge {
                        source,
                        relation,
                        target,
                    } => {
                        let _ = store.ingest_edge(&source, &relation, &target);
                    }
                    WalOperation::Delete { id } => {
                        let _ = store.delete(id);
                    }
                    WalOperation::DeleteBatch { ids } => {
                        store.delete_batch(&ids);
                    }
                    WalOperation::IngestChunk { ids, columns, rows } => {
                        for (id, vals) in ids.into_iter().zip(rows) {
                            let fields: HashMap<String, Value> = columns
                                .iter()
                                .zip(vals)
                                .filter_map(|(c, v)| v.map(|v| (c.clone(), v)))
                                .collect();
                            store.apply_recovered_record(id, fields, vec![], None)?;
                        }
                    }
                    WalOperation::UpdateFields { id, updates } => {
                        let _ = store.update_fields(id, updates);
                    }
                }
            } else if let Ok(record_data) = serde_json::from_slice::<WalRecordData>(data) {
                // Legacy format: plain WalRecordData without "op" tag
                store.apply_recovered_record(
                    record_data.id,
                    record_data.fields,
                    record_data.edges,
                    record_data.timestamp,
                )?;
            } else {
                eprintln!("⚠ Skipping unrecognized WAL record during recovery");
                continue;
            }

            applied += 1;
        }

        eprintln!(
            "✓ Recovered {} committed transactions, {} operations applied",
            result.committed_transactions.len(),
            applied
        );

        if !result.uncommitted_transactions.is_empty() {
            eprintln!(
                "⚠ Discarded {} uncommitted transactions",
                result.uncommitted_transactions.len()
            );
        }

        Ok(())
    }

    /// Get next transaction ID
    fn next_tx_id(&self) -> u64 {
        self.tx_counter.fetch_add(1, Ordering::SeqCst)
    }

    /// Ingest a JSON document with durability
    ///
    /// This logs to WAL, applies to store, and commits atomically.
    pub fn ingest_json(&mut self, json: &str) -> AmorphicResult<RecordId> {
        self.settle_pending()?;
        let tx_id = self.next_tx_id();

        // Parse and prepare the record
        let (id, fields) = self.store.prepare_json_ingest(json)?;

        // Create WAL record data
        let record_data = WalRecordData {
            id,
            fields: fields.clone(),
            edges: vec![],
            timestamp: None,
        };
        let serialized = serde_json::to_vec(&record_data)
            .map_err(|e| AmorphicError::IngestionError(format!("Serialization failed: {}", e)))?;

        // Log to WAL BEFORE applying
        self.lock_wal()
            .log_page_write(tx_id, id, &serialized)
            .map_err(|e| AmorphicError::IngestionError(format!("WAL write failed: {}", e)))?;

        // Apply to in-memory store
        self.store.apply_prepared_ingest(id, fields)?;

        // Commit transaction (syncs to disk)
        self.lock_wal()
            .log_commit(tx_id)
            .map_err(|e| AmorphicError::IngestionError(format!("WAL commit failed: {}", e)))?;

        Ok(id)
    }

    /// Hypervector work still queued from bulk ingest.
    /// See `AmorphicStore::plan_catch_up` (shared-borrow encode phase).
    #[allow(clippy::type_complexity)]
    pub fn plan_catch_up(
        &self,
        max: usize,
        run: impl FnOnce(
            &(dyn Fn() -> Vec<Option<joule_db_hdc::BinaryHV>> + Sync),
        ) -> Vec<Option<joule_db_hdc::BinaryHV>>,
    ) -> Option<(Vec<RecordId>, Vec<Option<joule_db_hdc::BinaryHV>>)> {
        self.store.plan_catch_up(max, run)
    }

    /// See `AmorphicStore::plan_catch_up_until`.
    pub fn plan_catch_up_until(
        &self,
        max: usize,
        stop: &(dyn Fn() -> bool + Sync),
        run: impl FnOnce(
            &(dyn Fn() -> Vec<Option<joule_db_hdc::BinaryHV>> + Sync),
        ) -> Vec<Option<joule_db_hdc::BinaryHV>>,
    ) -> Option<(Vec<RecordId>, Vec<Option<joule_db_hdc::BinaryHV>>)> {
        self.store.plan_catch_up_until(max, stop, run)
    }

    /// See `AmorphicStore::apply_catch_up_plan`.
    pub fn apply_catch_up_plan(
        &mut self,
        ids: Vec<RecordId>,
        holos: Vec<Option<joule_db_hdc::BinaryHV>>,
    ) -> bool {
        self.store.apply_catch_up_plan(ids, holos)
    }

    pub fn pending_holograms(&self) -> usize {
        self.store.pending_holograms()
    }

    /// Build up to `max` queued hypervectors (see
    /// `AmorphicStore::catch_up_holograms`).
    pub fn catch_up_holograms(&mut self, max: usize) -> usize {
        self.store.catch_up_holograms(max)
    }

    /// Ingest many records in one WAL transaction (one commit for the batch:
    /// a group commit). Records are applied with
    /// `apply_prepared_ingest_batch` and are visible when this returns.
    pub fn ingest_fields_batch(
        &mut self,
        rows: Vec<HashMap<String, Value>>,
    ) -> AmorphicResult<Vec<RecordId>> {
        self.ingest_fields_batch_with(rows, |_| ())
            .map(|(ids, ())| ids)
    }

    /// `ingest_fields_batch` that also runs `extra` over the batch's
    /// (id, fields) rows, in parallel with the index updates and WAL encode
    /// (e.g. appending to a column snapshot). `extra`'s result is returned
    /// with the ids; it runs before the commit record is logged.
    pub fn ingest_fields_batch_with<X: Send>(
        &mut self,
        rows: Vec<HashMap<String, Value>>,
        extra: impl FnOnce(&[(RecordId, HashMap<String, Value>)]) -> X + Send,
    ) -> AmorphicResult<(Vec<RecordId>, X)> {
        self.settle_pending()?;
        let tx_id = self.next_tx_id();
        let t_wal = std::time::Instant::now();
        let mut prepared = Vec::with_capacity(rows.len());
        for fields in rows {
            prepared.push(self.store.prepare_fields_ingest(fields)?);
        }
        let ids: Vec<RecordId> = prepared.iter().map(|(id, _)| *id).collect();
        // WAL records are serialized and appended (in id order) in parallel
        // with the index updates; the commit is logged after both, so a
        // crash before it leaves an uncommitted (ignored) transaction.
        let wal_arc = self.wal.clone();
        let t_apply = std::time::Instant::now();
        let wal_result = self
            .store
            .apply_prepared_ingest_batch_with(prepared, |rows| {
                let (w, x) = rayon::join(
                    || {
                        let mut wal = wal_arc.lock().unwrap_or_else(|p| p.into_inner());
                        Self::wal_chunks(&mut wal, tx_id, rows)
                    },
                    || extra(rows),
                );
                w.map(|()| x)
            })?;
        let x = wal_result?;
        if std::env::var_os("JOULEDB_INGEST_TRACE").is_some() {
            eprintln!(
                "durable batch prep={:?} wal+apply={:?}",
                t_apply - t_wal,
                t_apply.elapsed()
            );
        }
        self.lock_wal()
            .log_commit(tx_id)
            .map_err(|e| AmorphicError::IngestionError(format!("WAL commit failed: {}", e)))?;
        Ok((ids, x))
    }

    /// WAL page records for a batch: binary columnar chunks, in id order.
    fn wal_chunks(
        wal: &mut WalManager,
        tx_id: u64,
        rows: &[(RecordId, HashMap<String, Value>)],
    ) -> AmorphicResult<()> {
        use rayon::prelude::*;
        // binary columnar chunk records (JWB1: typed column blocks,
        // crc32), one WAL entry per CHUNK rows; page id = first
        // record id, so replay order and dedup stay per id range
        const CHUNK: usize = 4096;
        let t_enc = std::time::Instant::now();
        let writes: Vec<(RecordId, Vec<u8>)> = rows
            .par_chunks(CHUNK)
            .map(|chunk| (chunk[0].0, crate::wal_codec::encode_chunk(chunk)))
            .collect();
        let t_log = std::time::Instant::now();
        let r = wal.log_page_writes_owned(tx_id, writes);
        if std::env::var_os("JOULEDB_INGEST_TRACE").is_some() {
            eprintln!(
                "wal encode={:?} frame+write={:?}",
                t_log - t_enc,
                t_log.elapsed()
            );
        }
        r.map_err(|e| AmorphicError::IngestionError(format!("WAL write failed: {}", e)))
    }

    /// Ingest a row (columns + values) with durability
    pub fn ingest_row(&mut self, columns: &[&str], values: &[&str]) -> AmorphicResult<RecordId> {
        self.settle_pending()?;
        let tx_id = self.next_tx_id();

        // Parse and prepare the record
        let (id, fields) = self.store.prepare_row_ingest(columns, values)?;

        // Create WAL record data
        let record_data = WalRecordData {
            id,
            fields: fields.clone(),
            edges: vec![],
            timestamp: None,
        };
        let serialized = serde_json::to_vec(&record_data)
            .map_err(|e| AmorphicError::IngestionError(format!("Serialization failed: {}", e)))?;

        // Log to WAL
        self.lock_wal()
            .log_page_write(tx_id, id, &serialized)
            .map_err(|e| AmorphicError::IngestionError(format!("WAL write failed: {}", e)))?;

        // Apply to store
        self.store.apply_prepared_ingest(id, fields)?;

        // Commit
        self.lock_wal()
            .log_commit(tx_id)
            .map_err(|e| AmorphicError::IngestionError(format!("WAL commit failed: {}", e)))?;

        Ok(id)
    }

    /// Begin a batch transaction
    ///
    /// Multiple operations can be grouped and committed together.
    pub fn begin_batch(&mut self) -> AmorphicResult<()> {
        self.settle_pending()?;
        if self.active_batch.is_some() {
            return Err(AmorphicError::IngestionError("Batch already active".into()));
        }

        let tx_id = self.next_tx_id();
        self.active_batch = Some(BatchTransaction {
            tx_id,
            records: Vec::new(),
        });

        Ok(())
    }

    /// Add a JSON document to the current batch
    pub fn batch_ingest_json(&mut self, json: &str) -> AmorphicResult<RecordId> {
        let batch = self
            .active_batch
            .as_mut()
            .ok_or_else(|| AmorphicError::IngestionError("No active batch".into()))?;

        let tx_id = batch.tx_id;

        // Parse and prepare
        let (id, fields) = self.store.prepare_json_ingest(json)?;

        // Create WAL record
        let record_data = WalRecordData {
            id,
            fields: fields.clone(),
            edges: vec![],
            timestamp: None,
        };
        let serialized = serde_json::to_vec(&record_data)
            .map_err(|e| AmorphicError::IngestionError(format!("Serialization failed: {}", e)))?;

        // Log to WAL (no commit yet)
        self.lock_wal()
            .log_page_write(tx_id, id, &serialized)
            .map_err(|e| AmorphicError::IngestionError(format!("WAL write failed: {}", e)))?;

        // Apply to store
        self.store.apply_prepared_ingest(id, fields)?;

        // Track in batch
        let batch = self
            .active_batch
            .as_mut()
            .ok_or_else(|| AmorphicError::IngestionError("No active batch".into()))?;
        batch.records.push((id, serialized));

        Ok(id)
    }

    /// Add a pre-built field map to the current batch using binary `JWB1` WAL framing
    /// and deferred hypervector encoding (zero JSON serialization, zero synchronous HDC stall).
    pub fn batch_ingest_fields(
        &mut self,
        fields: HashMap<String, Value>,
    ) -> AmorphicResult<RecordId> {
        let tx_id = self
            .active_batch
            .as_ref()
            .ok_or_else(|| AmorphicError::IngestionError("No active batch".into()))?
            .tx_id;
        let (id, fields) = self.store.prepare_fields_ingest(fields)?;
        let serialized = crate::wal_codec::encode_single_row(id, &fields);

        self.lock_wal()
            .log_page_write(tx_id, id, &serialized)
            .map_err(|e| AmorphicError::IngestionError(format!("WAL write failed: {}", e)))?;

        self.store.apply_prepared_ingest_deferred_holo(id, fields)?;
        let batch = self
            .active_batch
            .as_mut()
            .ok_or_else(|| AmorphicError::IngestionError("No active batch".into()))?;
        batch.records.push((id, serialized));
        Ok(id)
    }

    /// Single-record durable field-map ingest using binary `JWB1` WAL framing and
    /// deferred hypervector encoding (safe to pair with `GroupSync::wait_durable`).
    pub fn ingest_fields_deferred_sync(
        &mut self,
        fields: HashMap<String, Value>,
    ) -> AmorphicResult<RecordId> {
        self.settle_pending()?;
        let tx_id = self.next_tx_id();
        let (id, fields) = self.store.prepare_fields_ingest(fields)?;
        let serialized = crate::wal_codec::encode_single_row(id, &fields);

        self.lock_wal()
            .log_atomic_tx_fast(tx_id, &[(id, serialized)])
            .map_err(|e| AmorphicError::IngestionError(format!("WAL commit failed: {}", e)))?;

        self.store.apply_prepared_ingest_deferred_holo(id, fields)?;

        Ok(id)
    }

    /// Delete a record within the current batch transaction
    pub fn batch_delete(&mut self, id: RecordId) -> AmorphicResult<()> {
        let (tx_id, rec_len) = {
            let batch = self
                .active_batch
                .as_ref()
                .ok_or_else(|| AmorphicError::IngestionError("No active batch".into()))?;
            (batch.tx_id, batch.records.len())
        };

        // WAL-log the delete operation
        let op = WalOperation::Delete { id };
        let serialized = serde_json::to_vec(&op)
            .map_err(|e| AmorphicError::IngestionError(format!("Serialization failed: {}", e)))?;

        let virtual_page_id = u64::MAX - tx_id.wrapping_mul(65_536) - rec_len as u64 - 1;
        self.lock_wal()
            .log_page_write(tx_id, virtual_page_id, &serialized)
            .map_err(|e| AmorphicError::IngestionError(format!("WAL write failed: {}", e)))?;

        // Apply to store
        self.store.delete(id)?;

        // Track in batch (for rollback — re-ingest is not straightforward, but we track it)
        let batch = self
            .active_batch
            .as_mut()
            .ok_or_else(|| AmorphicError::IngestionError("No active batch".into()))?;
        batch.records.push((virtual_page_id, serialized));

        Ok(())
    }

    /// Update specific fields of a record within the current batch transaction
    /// using binary `JWU1` WAL framing and deferred hologram re-encoding.
    pub fn batch_update_fields(
        &mut self,
        id: RecordId,
        updates: HashMap<String, Value>,
    ) -> AmorphicResult<()> {
        let (tx_id, rec_len) = {
            let batch = self
                .active_batch
                .as_ref()
                .ok_or_else(|| AmorphicError::IngestionError("No active batch".into()))?;
            (batch.tx_id, batch.records.len())
        };

        let serialized = crate::wal_codec::encode_update(id, &updates);

        let virtual_page_id = u64::MAX - tx_id.wrapping_mul(65_536) - rec_len as u64 - 1;
        self.lock_wal()
            .log_page_write(tx_id, virtual_page_id, &serialized)
            .map_err(|e| AmorphicError::IngestionError(format!("WAL write failed: {}", e)))?;

        self.store.update_fields_deferred_holo(id, updates)?;
        let batch = self
            .active_batch
            .as_mut()
            .ok_or_else(|| AmorphicError::IngestionError("No active batch".into()))?;
        batch.records.push((virtual_page_id, serialized));

        Ok(())
    }

    /// Commit the current batch transaction
    pub fn commit_batch(&mut self) -> AmorphicResult<usize> {
        let batch = self
            .active_batch
            .take()
            .ok_or_else(|| AmorphicError::IngestionError("No active batch".into()))?;

        let count = batch.records.len();

        // Commit transaction (syncs to disk)
        self.lock_wal()
            .log_commit(batch.tx_id)
            .map_err(|e| AmorphicError::IngestionError(format!("WAL commit failed: {}", e)))?;

        Ok(count)
    }

    /// Rollback the current batch transaction
    pub fn rollback_batch(&mut self) -> AmorphicResult<()> {
        let batch = self
            .active_batch
            .take()
            .ok_or_else(|| AmorphicError::IngestionError("No active batch".into()))?;

        // Log rollback
        self.lock_wal()
            .log_rollback(batch.tx_id)
            .map_err(|e| AmorphicError::IngestionError(format!("WAL rollback failed: {}", e)))?;

        // Undo changes in store (remove records added in this batch)
        for (id, _) in batch.records {
            // Best effort removal - may fail if record wasn't fully applied
            let _ = self.store.delete(id);
        }

        Ok(())
    }

    /// Create a checkpoint
    ///
    /// This marks a point in the WAL where all prior transactions are
    /// guaranteed to be committed. Used to truncate old WAL entries.
    pub fn checkpoint(&mut self) -> AmorphicResult<u64> {
        let lsn = self
            .lock_wal()
            .log_checkpoint()
            .map_err(|e| AmorphicError::IngestionError(format!("Checkpoint failed: {}", e)))?;

        Ok(lsn)
    }

    /// Sync WAL to disk without creating checkpoint
    pub fn sync(&mut self) -> AmorphicResult<()> {
        self.lock_wal()
            .sync()
            .map_err(|e| AmorphicError::IngestionError(format!("Sync failed: {}", e)))?;

        Ok(())
    }

    // ==================== Write Operations (WAL-logged) ====================

    /// Ingest a graph edge with durability
    ///
    /// Creates an edge between two named entities. If the entities don't exist,
    /// they are auto-created. The edge operation is logged to WAL for crash recovery.
    pub fn ingest_edge(
        &mut self,
        source: &str,
        relation: &str,
        target: &str,
    ) -> AmorphicResult<RecordId> {
        self.settle_pending()?;
        let tx_id = self.next_tx_id();

        // WAL-log the edge operation BEFORE applying
        let op = WalOperation::IngestEdge {
            source: source.to_string(),
            relation: relation.to_string(),
            target: target.to_string(),
        };
        let serialized = serde_json::to_vec(&op)
            .map_err(|e| AmorphicError::IngestionError(format!("Serialization failed: {}", e)))?;

        // Use virtual page_id to avoid colliding with record-based page_ids
        let virtual_page_id = u64::MAX - tx_id.wrapping_mul(65_536) - 1;
        self.lock_wal()
            .log_page_write(tx_id, virtual_page_id, &serialized)
            .map_err(|e| AmorphicError::IngestionError(format!("WAL write failed: {}", e)))?;

        // Apply to store
        let id = self.store.ingest_edge(source, relation, target)?;

        // Commit
        self.lock_wal()
            .log_commit(tx_id)
            .map_err(|e| AmorphicError::IngestionError(format!("WAL commit failed: {}", e)))?;

        Ok(id)
    }

    /// Delete a record by ID with durability
    ///
    /// Removes the record from all indices. The deletion is logged to WAL.
    /// Note: The global hologram retains traces of deleted records until rebuild.
    pub fn delete(&mut self, id: RecordId) -> AmorphicResult<()> {
        self.settle_pending()?;
        let tx_id = self.next_tx_id();

        // WAL-log the delete operation BEFORE applying.
        // Use a virtual page_id (`u64::MAX - tx_id * 65536 - 1`) to avoid colliding with
        // record-based page_ids used by ingest operations.
        let op = WalOperation::Delete { id };
        let serialized = serde_json::to_vec(&op)
            .map_err(|e| AmorphicError::IngestionError(format!("Serialization failed: {}", e)))?;

        let virtual_page_id = u64::MAX - tx_id.wrapping_mul(65_536) - 1;
        self.lock_wal()
            .log_page_write(tx_id, virtual_page_id, &serialized)
            .map_err(|e| AmorphicError::IngestionError(format!("WAL write failed: {}", e)))?;

        // Apply to store
        self.store.delete(id)?;

        // Commit
        self.lock_wal()
            .log_commit(tx_id)
            .map_err(|e| AmorphicError::IngestionError(format!("WAL commit failed: {}", e)))?;

        Ok(())
    }

    /// Delete many records in one WAL entry and one index pass.
    /// Returns how many existed. O(deleted + touched index entries), not
    /// O(deleted x table) like a loop over [`Self::delete`].
    pub fn delete_batch(&mut self, ids: &[RecordId]) -> AmorphicResult<usize> {
        self.settle_pending()?;
        if ids.is_empty() {
            return Ok(0);
        }
        let tx_id = self.next_tx_id();
        let op = WalOperation::DeleteBatch { ids: ids.to_vec() };
        let serialized = serde_json::to_vec(&op)
            .map_err(|e| AmorphicError::IngestionError(format!("Serialization failed: {}", e)))?;
        self.lock_wal()
            .log_page_write(
                tx_id,
                u64::MAX - tx_id.wrapping_mul(65_536) - 1,
                &serialized,
            )
            .map_err(|e| AmorphicError::IngestionError(format!("WAL write failed: {}", e)))?;
        let n = self.store.delete_batch(ids);
        self.lock_wal()
            .log_commit(tx_id)
            .map_err(|e| AmorphicError::IngestionError(format!("WAL commit failed: {}", e)))?;
        Ok(n)
    }

    /// Update specific fields of a record with durability
    ///
    /// Updates the specified fields and re-encodes the HDC hologram.
    /// The update is logged to WAL for crash recovery.
    pub fn update_fields(
        &mut self,
        id: RecordId,
        updates: HashMap<String, Value>,
    ) -> AmorphicResult<()> {
        self.settle_pending()?;
        let tx_id = self.next_tx_id();

        // WAL-log the update operation BEFORE applying.
        // Use virtual page_id to avoid colliding with the record's ingest WAL entry.
        let op = WalOperation::UpdateFields {
            id,
            updates: updates.clone(),
        };
        let serialized = serde_json::to_vec(&op)
            .map_err(|e| AmorphicError::IngestionError(format!("Serialization failed: {}", e)))?;

        let virtual_page_id = u64::MAX - tx_id.wrapping_mul(65_536) - 1;
        self.lock_wal()
            .log_page_write(tx_id, virtual_page_id, &serialized)
            .map_err(|e| AmorphicError::IngestionError(format!("WAL write failed: {}", e)))?;

        // Apply to store
        self.store.update_fields(id, updates)?;

        // Commit
        self.lock_wal()
            .log_commit(tx_id)
            .map_err(|e| AmorphicError::IngestionError(format!("WAL commit failed: {}", e)))?;

        Ok(())
    }

    // ==================== Read Operations (delegate to inner store) ====================

    /// Query by exact field-value match
    pub fn query_equals(&self, field: &str, value: &Value) -> crate::QueryResult {
        self.store.query_equals(field, value)
    }

    /// See [`crate::AmorphicStore::generation`].
    pub fn generation(&self) -> (u64, usize) {
        (
            self.store
                .generation()
                .wrapping_add(self.col_gen)
                .wrapping_sub(self.mat_gen),
            self.store.len() + self.pending_rows,
        )
    }

    // ==================== Columnar-first bulk ingest ====================

    /// Commit a columnar bulk batch: ids are assigned, the rows are logged
    /// to the WAL as `JWB1` records (same format as the row path, so
    /// recovery rebuilds them as ordinary records) and committed. The rows
    /// are NOT yet in the row records / indexes: they are queued until
    /// `materialize_pending`. `extra` runs on the batch (ids assigned) in
    /// parallel with the WAL encode, e.g. to append a column snapshot.
    pub fn ingest_column_batch_with<X: Send>(
        &mut self,
        mut batch: crate::column_batch::ColumnBatch,
        extra: impl FnOnce(&crate::column_batch::ColumnBatch) -> X + Send,
    ) -> AmorphicResult<(RecordId, X)> {
        use rayon::prelude::*;
        batch.validate().map_err(AmorphicError::IngestionError)?;
        if batch.cols.len() + 1 > crate::MAX_FIELDS_ERROR {
            return Err(AmorphicError::FieldCountExceeded(
                batch.cols.len() + 1,
                crate::MAX_FIELDS_ERROR,
            ));
        }
        let first = self.store.reserve_ids(batch.len);
        batch.first_id = first;
        let tx_id = self.next_tx_id();
        const CHUNK: usize = 4096;
        let b = &batch;
        let (writes, x) = rayon::join(
            || {
                (0..b.len)
                    .step_by(CHUNK)
                    .collect::<Vec<_>>()
                    .into_par_iter()
                    .map(|s| {
                        (
                            b.first_id + s as u64,
                            b.encode_chunk(s, (s + CHUNK).min(b.len)),
                        )
                    })
                    .collect::<Vec<(RecordId, Vec<u8>)>>()
            },
            || extra(b),
        );
        {
            let mut wal = self.lock_wal();
            wal.log_page_writes_owned(tx_id, writes)
                .map_err(|e| AmorphicError::IngestionError(format!("WAL write failed: {}", e)))?;
            wal.log_commit(tx_id)
                .map_err(|e| AmorphicError::IngestionError(format!("WAL commit failed: {}", e)))?;
        }
        self.pending_rows += batch.len;
        self.pending.push_back(std::sync::Arc::new(batch));
        self.col_gen = self.col_gen.wrapping_add(1);
        Ok((first, x))
    }

    /// Reserve monotonic `RecordId`s and bump the columnar generation when a
    /// bulk batch is persisted directly to out-of-core `.jcol` segment files.
    pub fn reserve_disk_segment_ids(&mut self, count: usize) -> RecordId {
        let first = if count > 0 {
            self.store.reserve_ids(count)
        } else {
            self.store.reserve_ids(0)
        };
        self.col_gen = self.col_gen.wrapping_add(1);
        first
    }

    /// Drain any queued `pending` columnar batches and any already-materialized
    /// row records belonging to `(table_field == table)` so they can be spilled
    /// into durable on-disk `.jcol` segments without retaining duplicate copies
    /// in RAM.
    pub fn drain_table_for_disk_spill(
        &mut self,
        table_field: &str,
        table: &str,
    ) -> AmorphicResult<(
        Vec<(usize, std::sync::Arc<crate::column_batch::ColumnBatch>)>,
        Vec<crate::AmorphicRecord>,
    )> {
        let mut drained_batches = Vec::new();
        let mut kept = std::collections::VecDeque::with_capacity(self.pending.len());
        let mut idx = 0usize;
        let front_off = self.pending_off;
        while let Some(b) = self.pending.pop_front() {
            let off = if idx == 0 { front_off } else { 0 };
            idx += 1;
            if b.table_field == table_field && b.table == table {
                let rem = b.len.saturating_sub(off);
                self.pending_rows = self.pending_rows.saturating_sub(rem);
                if rem > 0 {
                    drained_batches.push((off, b));
                }
            } else {
                kept.push_back((off, b));
            }
        }
        self.pending_off = kept.front().map_or(0, |(off, _)| *off);
        self.pending = kept.into_iter().map(|(_, b)| b).collect();
        self.store.catch_up_secondary_indexes();

        let tag = Value::String(table.to_string());
        let existing_recs: Vec<crate::AmorphicRecord> = self
            .store
            .records_equal(table_field, &tag)
            .into_iter()
            .cloned()
            .collect();
        if !existing_recs.is_empty() {
            let ids: Vec<RecordId> = existing_recs.iter().map(|r| r.id).collect();
            let tx_id = self.next_tx_id();
            let op = WalOperation::DeleteBatch { ids: ids.clone() };
            let serialized = serde_json::to_vec(&op).map_err(|e| {
                AmorphicError::IngestionError(format!("Serialization failed: {}", e))
            })?;
            self.lock_wal()
                .log_page_write(
                    tx_id,
                    u64::MAX - tx_id.wrapping_mul(65_536) - 1,
                    &serialized,
                )
                .map_err(|e| AmorphicError::IngestionError(format!("WAL write failed: {}", e)))?;
            self.store.delete_batch(&ids);
            self.lock_wal()
                .log_commit(tx_id)
                .map_err(|e| AmorphicError::IngestionError(format!("WAL commit failed: {}", e)))?;
        }
        self.col_gen = self.col_gen.wrapping_add(1);
        Ok((drained_batches, existing_recs))
    }

    /// Materialize every queued columnar row (row writes need the row
    /// records current: deletes/updates of those ids, id order).
    pub fn settle_pending(&mut self) -> AmorphicResult<()> {
        self.store.catch_up_secondary_indexes();
        if self.pending_rows > 0 {
            self.materialize_pending(usize::MAX)?;
        }
        Ok(())
    }

    /// Rows committed by columnar ingest that are not yet row records.
    pub fn pending_rows(&self) -> usize {
        self.pending_rows
    }

    /// Queued (not yet materialized) columnar batches, oldest first, with
    /// the number of leading rows of the first that are already records.
    pub fn pending_batches(
        &self,
    ) -> (usize, Vec<std::sync::Arc<crate::column_batch::ColumnBatch>>) {
        (self.pending_off, self.pending.iter().cloned().collect())
    }

    /// Turn up to `max_rows` queued columnar rows into row records and
    /// indexes (same records and index entries as the row path; their
    /// hypervectors are deferred like any bulk ingest). Visible data is
    /// unchanged, so the generation is too. Returns rows materialized.
    pub fn materialize_pending(&mut self, max_rows: usize) -> AmorphicResult<usize> {
        let mut done = 0;
        while done < max_rows {
            let Some(b) = self.pending.front().cloned() else {
                break;
            };
            let from = self.pending_off;
            let to = b.len.min(from.saturating_add(max_rows - done));
            if to > from {
                let rows = b.rows(from, to);
                let before = self.store.generation();
                self.store.apply_prepared_ingest_batch_with(rows, |_| ())?;
                self.mat_gen = self
                    .mat_gen
                    .wrapping_add(self.store.generation().wrapping_sub(before));
                done += to - from;
                self.pending_rows -= to - from;
            }
            if to == b.len {
                self.pending.pop_front();
                self.pending_off = 0;
            } else {
                self.pending_off = to;
            }
        }
        Ok(done)
    }

    /// Borrowing variant of `query_equals` (no record clones).
    pub fn records_equal(&self, field: &str, value: &Value) -> Vec<&crate::AmorphicRecord> {
        self.store.records_equal(field, value)
    }

    /// Zero-allocation visitor variant of `query_equals`.
    #[inline]
    pub fn for_each_record_equal<F>(&self, field: &str, value: &Value, f: F)
    where
        F: FnMut(&crate::AmorphicRecord) -> bool,
    {
        self.store.for_each_record_equal(field, value, f);
    }

    /// Query by range
    pub fn query_range(&self, field: &str, min: f64, max: f64) -> crate::QueryResult {
        self.store.query_range(field, min, max)
    }

    /// Query by field existence
    pub fn query_has_field(&self, field: &str) -> crate::QueryResult {
        self.store.query_has_field(field)
    }

    /// Query similar records by name
    pub fn query_similar_to(&self, name: &str, k: usize) -> crate::QueryResult {
        self.store.query_similar_to(name, k)
    }

    /// Query similar records by probe vector
    pub fn query_similar(&self, probe: &BinaryHV, threshold: f32) -> crate::QueryResult {
        self.store.query_similar(probe, threshold)
    }

    /// Graph traversal query
    pub fn query_graph(&self, start: &str, relation: &str, depth: usize) -> crate::QueryResult {
        self.store.query_graph(start, relation, depth)
    }

    /// Time range query
    pub fn query_time_range(&self, start: u64, end: u64) -> crate::QueryResult {
        self.store.query_time_range(start, end)
    }

    /// SQL-like query
    pub fn query_sql(&self, query: &str) -> AmorphicResult<crate::QueryResult> {
        self.store.query_sql(query)
    }

    /// Get record by ID
    pub fn get(&self, id: RecordId) -> Option<&AmorphicRecord> {
        self.store.get(id)
    }

    /// Get by name
    pub fn get_by_name(&self, name: &str) -> Option<&AmorphicRecord> {
        self.store.get_by_name(name)
    }

    /// Get record count
    pub fn len(&self) -> usize {
        self.store.len() + self.pending_rows
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.store.is_empty()
    }

    /// Health check
    pub fn health_check(&self) -> crate::HealthStatus {
        self.store.health_check()
    }

    /// Get statistics
    pub fn stats(&self) -> crate::StoreStats {
        self.store.stats()
    }

    /// Access the columnar store for aggregate operations
    pub fn columnar(&self) -> &crate::ColumnarStore {
        self.store.columnar()
    }

    /// Get database directory path
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Get current WAL LSN
    pub fn current_lsn(&self) -> u64 {
        self.lock_wal().current_lsn()
    }

    /// Check if the WAL needs a checkpoint (exceeds size threshold)
    pub fn needs_checkpoint(&self) -> bool {
        self.lock_wal().needs_checkpoint()
    }

    /// Find amorphic RecordId for a SQL table row matching given column/value pairs.
    /// Returns the first matching record's ID, or None.
    pub fn find_record_id(
        &self,
        table: &str,
        columns: &[String],
        values: &[Value],
    ) -> Option<RecordId> {
        let table_val = Value::String(table.to_string());
        let result = self.store.query_equals("__table__", &table_val);
        for record in result.records() {
            let mut matches = true;
            for (col, val) in columns.iter().zip(values.iter()) {
                if record.get(col) != Some(val) {
                    matches = false;
                    break;
                }
            }
            if matches {
                return Some(record.id);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn test_durable_basic_ingest() {
        let temp_dir = TempDir::new().unwrap();

        let mut store = DurableAmorphicStore::open(temp_dir.path()).unwrap();

        let id = store
            .ingest_json(r#"{"name": "Alice", "age": 30}"#)
            .unwrap();

        assert_eq!(store.len(), 1);

        let record = store.get(id).unwrap();
        assert_eq!(
            record.get("name"),
            Some(&Value::String("Alice".to_string()))
        );
    }

    #[test]
    fn test_durable_crash_recovery() {
        let temp_dir = TempDir::new().unwrap();

        // Write some data
        {
            let mut store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
            store
                .ingest_json(r#"{"name": "Bob", "value": 42}"#)
                .unwrap();
            store
                .ingest_json(r#"{"name": "Carol", "value": 100}"#)
                .unwrap();
            // Drop store (simulates crash - data is in WAL but store is gone)
        }

        // Recover
        {
            let store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
            assert_eq!(store.len(), 2);

            assert!(store.get_by_name("Bob").is_some());
            assert!(store.get_by_name("Carol").is_some());
        }
    }

    #[test]
    fn test_durable_batch_commit() {
        let temp_dir = TempDir::new().unwrap();

        let mut store = DurableAmorphicStore::open(temp_dir.path()).unwrap();

        store.begin_batch().unwrap();
        store.batch_ingest_json(r#"{"name": "Item1"}"#).unwrap();
        store.batch_ingest_json(r#"{"name": "Item2"}"#).unwrap();
        store.batch_ingest_json(r#"{"name": "Item3"}"#).unwrap();
        let count = store.commit_batch().unwrap();

        assert_eq!(count, 3);
        assert_eq!(store.len(), 3);
    }

    #[test]
    fn test_durable_batch_rollback() {
        let temp_dir = TempDir::new().unwrap();

        let mut store = DurableAmorphicStore::open(temp_dir.path()).unwrap();

        // First, commit some data
        store.ingest_json(r#"{"name": "Committed"}"#).unwrap();

        // Start a batch that we'll rollback
        store.begin_batch().unwrap();
        store.batch_ingest_json(r#"{"name": "Rollback1"}"#).unwrap();
        store.batch_ingest_json(r#"{"name": "Rollback2"}"#).unwrap();
        store.rollback_batch().unwrap();

        // Only the first record should remain
        assert_eq!(store.len(), 1);
        assert!(store.get_by_name("Committed").is_some());
        assert!(store.get_by_name("Rollback1").is_none());
    }

    #[test]
    fn test_durable_uncommitted_discarded() {
        let temp_dir = TempDir::new().unwrap();

        // Write committed data
        {
            let mut store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
            store.ingest_json(r#"{"name": "Committed"}"#).unwrap();
        }

        // Simulate a crash during batch (no commit)
        {
            let mut store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
            store.begin_batch().unwrap();
            store
                .batch_ingest_json(r#"{"name": "Uncommitted"}"#)
                .unwrap();
            // Drop without commit (simulates crash)
        }

        // Recover - uncommitted should be discarded
        {
            let store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
            assert_eq!(store.len(), 1);
            assert!(store.get_by_name("Committed").is_some());
            // Uncommitted is gone
            assert!(store.get_by_name("Uncommitted").is_none());
        }
    }

    #[test]
    fn test_bulk_batch_recovers_from_wal() {
        let temp_dir = TempDir::new().unwrap();
        {
            let mut store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
            let rows: Vec<HashMap<String, Value>> = (0..300)
                .map(|i| {
                    let mut m = HashMap::new();
                    m.insert("k".to_string(), Value::Int(i % 3));
                    m.insert("s".to_string(), Value::String(format!("x{i}")));
                    m
                })
                .collect();
            let ids = store.ingest_fields_batch(rows).unwrap();
            assert_eq!(ids.len(), 300);
            // read-your-writes before the hypervector catch-up
            assert_eq!(store.query_equals("k", &Value::Int(1)).records.len(), 100);
            assert_eq!(store.pending_holograms(), 300);
        }
        let store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
        assert_eq!(store.len(), 300);
        assert_eq!(store.query_equals("k", &Value::Int(2)).records.len(), 100);
        assert_eq!(store.pending_holograms(), 0);
    }

    /// Chunked batch WAL records (> one chunk, sparse fields, mixed types)
    /// replay exactly after a crash (store dropped without checkpoint), and
    /// later deletes still apply after the replayed chunks.
    /// Sync commit: after `wait_durable`, single-row and batch commits are
    /// fsynced, and survive a crash that skips every destructor/checkpoint
    /// (`mem::forget` = no Drop, no flush of anything not already durable).
    #[test]
    fn test_sync_commit_crash_durability() {
        let temp_dir = TempDir::new().unwrap();
        let ids;
        {
            let mut store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
            let gs = store.group_sync().unwrap();
            let mut m = HashMap::new();
            m.insert("k".to_string(), Value::Int(-1));
            let one = store.ingest_fields_batch(vec![m]).unwrap();
            gs.wait_durable(gs.committed_lsn()).unwrap();
            let f1 = gs.fsync_count();
            assert!(f1 >= 1, "single commit fsynced");
            let rows: Vec<HashMap<String, Value>> = (0..5_000i64)
                .map(|i| HashMap::from([("k".to_string(), Value::Int(i))]))
                .collect();
            let mut b = store.ingest_fields_batch(rows).unwrap();
            gs.wait_durable(gs.committed_lsn()).unwrap();
            assert!(gs.fsync_count() > f1, "batch commit fsynced");
            b.extend(one);
            ids = b;
            std::mem::forget(store);
        }
        let store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
        assert_eq!(store.len(), 5_001);
        for id in &ids {
            assert!(store.get(*id).is_some(), "record {id} durable");
        }
    }

    /// Mixed log: JSON entries written by older versions (an `ingest_chunk`
    /// record and single-row ingests) followed by binary JWB1 batches all
    /// replay after a crash.
    #[test]
    fn test_mixed_json_and_binary_wal_recovery() {
        let temp_dir = TempDir::new().unwrap();
        let old_ids;
        let new_ids;
        {
            let mut store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
            // a new binary batch
            let rows: Vec<HashMap<String, Value>> = (0..10_000i64)
                .map(|i| {
                    let mut m = HashMap::from([("k".to_string(), Value::Int(i))]);
                    if i % 2 == 0 {
                        m.insert("s".into(), Value::String(format!("n{i}")));
                    }
                    if i % 9 == 0 {
                        m.insert("f".into(), Value::Float(i as f64 * 0.5));
                    }
                    m
                })
                .collect();
            new_ids = store.ingest_fields_batch(rows).unwrap();
            // then an old-format JSON chunk (ids right after the batch, so the
            // dense id space stays small)
            let last = *new_ids.iter().max().unwrap();
            old_ids = [last + 1, last + 2];
            let tx = store.next_tx_id();
            let op = WalOperation::IngestChunk {
                ids: old_ids.to_vec(),
                columns: vec!["k".into(), "s".into()],
                rows: vec![
                    vec![Some(Value::Int(-7)), Some(Value::String("old".into()))],
                    vec![Some(Value::Int(-8)), None],
                ],
            };
            let bytes = serde_json::to_vec(&op).unwrap();
            assert_eq!(bytes[0], b'{');
            store
                .lock_wal()
                .log_page_writes_owned(tx, vec![(old_ids[0], bytes)])
                .unwrap();
            store.lock_wal().log_commit(tx).unwrap();
            std::mem::forget(store);
        }
        let store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
        let r = store.get(old_ids[0]).expect("old JSON chunk replayed");
        assert_eq!(r.get("s"), Some(&Value::String("old".into())));
        assert!(store.get(old_ids[1]).is_some());
        for (i, id) in new_ids.iter().enumerate() {
            let r = store.get(*id).expect("binary chunk replayed");
            assert_eq!(r.get("k"), Some(&Value::Int(i as i64)));
            assert_eq!(r.get("s").is_some(), i % 2 == 0);
        }
        assert_eq!(store.len(), 10_002);
    }

    fn rows_of(
        store: &DurableAmorphicStore,
        ids: impl Iterator<Item = RecordId>,
    ) -> Vec<(RecordId, HashMap<String, Value>)> {
        ids.filter_map(|id| {
            store.get(id).map(|r| {
                (
                    id,
                    r.fields_iter()
                        .map(|(k, v)| (k.to_string(), v.clone()))
                        .collect(),
                )
            })
        })
        .collect()
    }

    fn col_batch(n: usize) -> crate::column_batch::ColumnBatch {
        use crate::column_batch::*;
        let mut offsets = vec![0u32];
        let mut bytes = Vec::new();
        for i in 0..n {
            bytes.extend_from_slice(format!("/p{}", i % 11).as_bytes());
            offsets.push(bytes.len() as u32);
        }
        ColumnBatch {
            table_field: "_table".into(),
            table: "hits".into(),
            first_id: 0,
            len: n,
            cols: vec![
                BatchColumn {
                    name: "id".into(),
                    data: ColData::Int((0..n as i64).collect()),
                    valid: None,
                },
                BatchColumn {
                    name: "d".into(),
                    data: ColData::Float((0..n).map(|i| i as f64 * 0.25).collect()),
                    valid: Some((0..n).map(|i| i % 9 != 0).collect()),
                },
                BatchColumn {
                    name: "url".into(),
                    data: ColData::Str { offsets, bytes },
                    valid: None,
                },
            ],
        }
    }

    #[test]
    fn test_column_batch_matches_row_path_and_survives_crash_mid_materialize() {
        let n = 10_000usize;
        // reference: the same rows through the row path
        let ref_dir = TempDir::new().unwrap();
        let reference = {
            let mut s = DurableAmorphicStore::open(ref_dir.path()).unwrap();
            let rows: Vec<HashMap<String, Value>> = col_batch(n)
                .rows(0, n)
                .into_iter()
                .map(|(_, f)| f)
                .collect();
            let ids = s.ingest_fields_batch(rows).unwrap();
            rows_of(&s, ids.into_iter())
        };
        for materialize_first in [0usize, 3_333, n] {
            let dir = TempDir::new().unwrap();
            let (first, gen_after_ingest) = {
                let mut s = DurableAmorphicStore::open(dir.path()).unwrap();
                let (first, ()) = s.ingest_column_batch_with(col_batch(n), |_| ()).unwrap();
                assert_eq!(s.len(), n);
                assert_eq!(s.pending_rows(), n);
                let g = s.generation();
                assert_eq!(
                    s.materialize_pending(materialize_first).unwrap(),
                    materialize_first
                );
                // materializing changes no visible data, so no generation change
                assert_eq!(s.generation(), g);
                assert_eq!(s.pending_rows(), n - materialize_first);
                // materialized prefix already equals the row path
                let got = rows_of(&s, first..first + materialize_first as u64);
                assert_eq!(got.len(), materialize_first);
                for ((_, a), (_, b)) in got.iter().zip(&reference) {
                    assert_eq!(a, b);
                }
                (first, g)
                // simulated crash with background indexing unfinished
            };
            let _ = gen_after_ingest;
            let s = DurableAmorphicStore::open(dir.path()).unwrap();
            assert_eq!(s.pending_rows(), 0);
            assert_eq!(s.len(), n);
            let got = rows_of(&s, first..first + n as u64);
            assert_eq!(got.len(), n);
            for ((_, a), (_, b)) in got.iter().zip(&reference) {
                assert_eq!(a, b);
            }
            assert_eq!(s.query_equals("id", &Value::Int(9_999)).records.len(), 1);
            assert_eq!(
                s.query_equals("_table", &Value::String("hits".into()))
                    .records
                    .len(),
                n
            );
        }
    }

    #[test]
    fn test_row_writes_after_column_batch_settle_first() {
        let dir = TempDir::new().unwrap();
        let mut s = DurableAmorphicStore::open(dir.path()).unwrap();
        let (first, ()) = s.ingest_column_batch_with(col_batch(100), |_| ()).unwrap();
        s.delete(first + 5).unwrap();
        assert_eq!(s.pending_rows(), 0);
        assert_eq!(s.len(), 99);
        let mut up = HashMap::new();
        up.insert("d".to_string(), Value::Float(-1.0));
        s.update_fields(first + 6, up).unwrap();
        drop(s);
        let s = DurableAmorphicStore::open(dir.path()).unwrap();
        assert_eq!(s.len(), 99);
        assert!(s.get(first + 5).is_none());
        assert_eq!(
            s.get(first + 6).unwrap().get("d"),
            Some(&Value::Float(-1.0))
        );
    }

    #[test]
    fn test_chunked_batch_wal_crash_recovery() {
        let temp_dir = TempDir::new().unwrap();
        let n = 10_000i64;
        let mut before: Vec<(RecordId, HashMap<String, Value>)> = Vec::new();
        {
            let mut store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
            let rows: Vec<HashMap<String, Value>> = (0..n)
                .map(|i| {
                    let mut m = HashMap::new();
                    m.insert("i".to_string(), Value::Int(i));
                    if i % 3 != 0 {
                        m.insert("f".to_string(), Value::Float(i as f64 / 4.0));
                    }
                    if i % 5 == 0 {
                        m.insert("s".to_string(), Value::String(format!("v{i}")));
                    }
                    if i % 7 == 0 {
                        m.insert("z".to_string(), Value::Null);
                    }
                    m
                })
                .collect();
            let ids = store.ingest_fields_batch(rows).unwrap();
            assert_eq!(ids.len(), n as usize);
            store.delete(ids[42]).unwrap();
            for id in &ids {
                if let Some(r) = store.get(*id) {
                    before.push((
                        *id,
                        r.fields_iter()
                            .map(|(k, v)| (k.to_string(), v.clone()))
                            .collect(),
                    ));
                }
            }
            // simulated crash: drop without checkpoint
        }
        let store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
        assert_eq!(store.len(), n as usize - 1);
        for (id, fields) in &before {
            let r = store.get(*id).expect("record replayed");
            let got: HashMap<String, Value> = r
                .fields_iter()
                .map(|(k, v)| (k.to_string(), v.clone()))
                .collect();
            assert_eq!(&got, fields, "record {id}");
        }
        assert_eq!(store.query_equals("i", &Value::Int(9_999)).records.len(), 1);
    }

    #[test]
    fn test_durable_checkpoint() {
        let temp_dir = TempDir::new().unwrap();

        let mut store = DurableAmorphicStore::open(temp_dir.path()).unwrap();

        store.ingest_json(r#"{"name": "Before"}"#).unwrap();
        let checkpoint_lsn = store.checkpoint().unwrap();
        store.ingest_json(r#"{"name": "After"}"#).unwrap();

        assert!(checkpoint_lsn > 0);
        assert_eq!(store.len(), 2);
    }

    #[test]
    fn test_durable_ingest_edge() {
        let temp_dir = TempDir::new().unwrap();

        let mut store = DurableAmorphicStore::open(temp_dir.path()).unwrap();

        // Create entities first
        store
            .ingest_json(r#"{"name": "Alice", "age": 30}"#)
            .unwrap();
        store.ingest_json(r#"{"name": "Bob", "age": 25}"#).unwrap();

        // Create edge
        let edge_id = store.ingest_edge("Alice", "KNOWS", "Bob").unwrap();
        assert!(edge_id > 0);

        // Verify graph traversal works
        let result = store.query_graph("Alice", "KNOWS", 1);
        assert!(!result.is_empty());
    }

    #[test]
    fn test_durable_ingest_edge_recovery() {
        let temp_dir = TempDir::new().unwrap();

        // Create entities and edge, then "crash"
        {
            let mut store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
            store.ingest_json(r#"{"name": "Alice"}"#).unwrap();
            store.ingest_json(r#"{"name": "Bob"}"#).unwrap();
            store.ingest_edge("Alice", "KNOWS", "Bob").unwrap();
        }

        // Recover and verify
        {
            let store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
            assert!(store.get_by_name("Alice").is_some());
            assert!(store.get_by_name("Bob").is_some());
            // Edge entities are recovered; graph traversal should work
            let result = store.query_graph("Alice", "KNOWS", 1);
            assert!(!result.is_empty());
        }
    }

    #[test]
    fn test_durable_delete() {
        let temp_dir = TempDir::new().unwrap();

        let mut store = DurableAmorphicStore::open(temp_dir.path()).unwrap();

        let id1 = store.ingest_json(r#"{"name": "Alice"}"#).unwrap();
        let _id2 = store.ingest_json(r#"{"name": "Bob"}"#).unwrap();
        assert_eq!(store.len(), 2);

        // Delete Alice
        store.delete(id1).unwrap();
        assert_eq!(store.len(), 1);
        assert!(store.get(id1).is_none());
        assert!(store.get_by_name("Alice").is_none());
    }

    #[test]
    fn test_durable_delete_recovery() {
        let temp_dir = TempDir::new().unwrap();

        // Ingest then delete, then "crash"
        {
            let mut store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
            let id = store.ingest_json(r#"{"name": "Alice"}"#).unwrap();
            store.ingest_json(r#"{"name": "Bob"}"#).unwrap();
            store.delete(id).unwrap();
        }

        // Recover — Alice should still be deleted
        {
            let store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
            assert_eq!(store.len(), 1);
            assert!(store.get_by_name("Alice").is_none());
            assert!(store.get_by_name("Bob").is_some());
        }
    }

    #[test]
    fn test_durable_update_fields() {
        let temp_dir = TempDir::new().unwrap();

        let mut store = DurableAmorphicStore::open(temp_dir.path()).unwrap();

        let id = store
            .ingest_json(r#"{"name": "Alice", "age": 30}"#)
            .unwrap();

        // Update age
        let mut updates = HashMap::new();
        updates.insert("age".to_string(), Value::Int(31));
        store.update_fields(id, updates).unwrap();

        let record = store.get(id).unwrap();
        assert_eq!(record.get("age"), Some(&Value::Int(31)));
        assert_eq!(
            record.get("name"),
            Some(&Value::String("Alice".to_string()))
        );
    }

    #[test]
    fn test_durable_update_fields_recovery() {
        let temp_dir = TempDir::new().unwrap();

        // Ingest then update, then "crash"
        {
            let mut store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
            let id = store
                .ingest_json(r#"{"name": "Alice", "age": 30}"#)
                .unwrap();

            let mut updates = HashMap::new();
            updates.insert("age".to_string(), Value::Int(31));
            updates.insert("city".to_string(), Value::String("NYC".to_string()));
            store.update_fields(id, updates).unwrap();
        }

        // Recover — update should be applied
        {
            let store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
            let record = store.get_by_name("Alice").unwrap();
            assert_eq!(record.get("age"), Some(&Value::Int(31)));
            assert_eq!(record.get("city"), Some(&Value::String("NYC".to_string())));
        }
    }

    #[test]
    fn test_durable_delete_nonexistent() {
        let temp_dir = TempDir::new().unwrap();

        let mut store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
        store.ingest_json(r#"{"name": "Alice"}"#).unwrap();

        // Deleting a non-existent record should fail
        let result = store.delete(999);
        assert!(result.is_err());
    }

    #[test]
    fn test_batch_delete_recovery() {
        let temp_dir = TempDir::new().unwrap();

        // Ingest two records in a batch, then delete one within a second batch, then crash
        {
            let mut store = DurableAmorphicStore::open(temp_dir.path()).unwrap();

            // First batch: ingest two records
            store.begin_batch().unwrap();
            store.batch_ingest_json(r#"{"name": "Alice"}"#).unwrap();
            store.batch_ingest_json(r#"{"name": "Bob"}"#).unwrap();
            store.commit_batch().unwrap();
            assert_eq!(store.len(), 2);

            // Find Alice's ID
            let alice_id = store.get_by_name("Alice").unwrap().id;

            // Second batch: delete Alice
            store.begin_batch().unwrap();
            store.batch_delete(alice_id).unwrap();
            store.commit_batch().unwrap();
            assert_eq!(store.len(), 1);
        }

        // Recover — Alice should still be deleted, Bob should survive
        {
            let store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
            assert_eq!(store.len(), 1);
            assert!(store.get_by_name("Alice").is_none());
            assert!(store.get_by_name("Bob").is_some());
        }
    }

    #[test]
    fn test_batch_update_recovery() {
        let temp_dir = TempDir::new().unwrap();

        // Ingest a record, then update it in a batch, then crash
        {
            let mut store = DurableAmorphicStore::open(temp_dir.path()).unwrap();

            let id = store
                .ingest_json(r#"{"name": "Alice", "age": 30}"#)
                .unwrap();

            // Update via batch
            store.begin_batch().unwrap();
            let mut updates = HashMap::new();
            updates.insert("age".to_string(), Value::Int(31));
            updates.insert("city".to_string(), Value::String("NYC".to_string()));
            store.batch_update_fields(id, updates).unwrap();
            store.commit_batch().unwrap();

            // Verify update applied in-memory
            let record = store.get(id).unwrap();
            assert_eq!(record.get("age"), Some(&Value::Int(31)));
        }

        // Recover — update should be applied
        {
            let store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
            let record = store.get_by_name("Alice").unwrap();
            assert_eq!(record.get("age"), Some(&Value::Int(31)));
            assert_eq!(record.get("city"), Some(&Value::String("NYC".to_string())));
        }
    }

    #[test]
    fn test_durable_query_has_field() {
        let temp_dir = TempDir::new().unwrap();

        let mut store = DurableAmorphicStore::open(temp_dir.path()).unwrap();
        store
            .ingest_json(r#"{"name": "Alice", "age": 30}"#)
            .unwrap();
        store.ingest_json(r#"{"name": "Bob"}"#).unwrap();

        let with_age = store.query_has_field("age");
        assert_eq!(with_age.len(), 1);

        let with_name = store.query_has_field("name");
        assert_eq!(with_name.len(), 2);
    }
}
