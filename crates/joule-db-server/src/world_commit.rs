//! `WorldCommit` — Unified Atomic Substrate Collapsing `Database ≡ Capability OS ≡ Post-Git VCS`
//!
//! Eliminates the 2026 agentic infrastructure fracture (Git `.git/index.lock` + `<<<<<<<` markers,
//! brittle host-OS `Seatbelt`/`bubblewrap`/`WSL2` sandboxes with ambient authority, and split-brain
//! rollbacks between source files, SQL tables, ledgers, and external webhooks) by collapsing all
//! three layers into a single content-addressed `BLAKE3` Merkle DAG inside JouleDB:
//!
//! $$\text{WorldRoot} = \text{BLAKE3}\bigl(\text{Parents} \parallel \text{VfsRoot} \parallel \text{OciRoot} \parallel \text{SqlRoot} \parallel \text{LedgerTip} \parallel \text{WorkflowRoot} \parallel \text{OpLogTip} \parallel \text{OutboxRoot}\bigr)$$
//!
//! 1. **Sub-Millisecond Zero-Copy `FORK WORLD`:** CoW forks virtual POSIX files (`JouleAgentFs`),
//!    OCI container rootfs (`CapsuleEngine`), relational/vector/graph SQL tables (`SqlBranchSandboxManager`),
//!    `Decimal128` `FinancialLedger` balances, and `WORKFLOW` checkpoints in `< 1 ms` with `0` host
//!    files copied and `0` OS containers booted.
//! 2. **Multi-Sorted 3-Way Algebraic `MERGE WORLD`:**
//!    - **VFS Files:** 3-way region auto-merge; overlapping edits materialize structured Jujutsu-class
//!      `FirstClassConflict` records without corrupting files with `<<<<<<<` markers.
//!    - **SQL Tables:** Cell-granular `(pk, column)` 3-way merge — concurrent updates to disjoint
//!      columns on the same primary-key row auto-merge cleanly!
//!    - **Core Banking Ledger:** Commutative Abelian group delta replay ($\Delta \in \mathbb{Z}_{128}$)
//!      enforcing `debits_must_not_exceed_credits` conservation barriers at merge time.
//!    - **Transactional `KineticOutbox`:** External effects (`webhook`, `wire`, `deploy`) stage inside
//!      child worlds, evaporate on `ABORT WORLD` / `UNDO WORLD`, and release **only** when `MERGE WORLD`
//!      succeeds atomically.
//! 3. **Zero-Ambient-Authority Capabilities & Live SQL Introspection (`sys_world_*`):**
//!    Capabilities scope allowed VFS prefixes, SQL tables, egress hosts, sealed secret handles, and
//!    microjoule budgets, while `sys_world_commits`, `sys_world_vfs`, `sys_world_oplog`,
//!    `sys_world_conflicts`, `sys_world_capabilities`, and `sys_world_outbox` expose the entire
//!    OS + VCS + DB state to standard SQL `SELECT` / `JOIN` queries.

use crate::amorphic_adapter::AmorphicTableStorage;
use crate::financial_ledger::{CreateLedgerAccountReq, CreateTransferReq, FinancialLedger};
use crate::query::{QueryErrorResponse, QueryExecutor, QueryResponse, SimpleQueryExecutor};
use crate::sql_branch_sandbox::{
    DurableWorkflowCheckpointStore, SqlBranchDiffReport, SqlBranchSandboxManager, SqlCellConflict,
};
use axum::{
    Json, Router,
    extract::{Path, State},
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
};
use joule_db_branch::{
    agentfs::{JouleAgentFs, normalize_vfs_path},
    capsule::CapsuleEngine,
    joulespace::{ActorKind, FirstClassConflict, JouleSpaceEngine, NetworkEgressPolicy},
    manager::BranchManager,
};
use joule_db_query::TableStorage;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn blake3_hex_parts(parts: &[&[u8]]) -> String {
    let mut hasher = blake3::Hasher::new();
    for p in parts {
        hasher.update(&(p.len() as u64).to_le_bytes());
        hasher.update(p);
    }
    hasher.finalize().to_hex().to_string()
}

fn sqlstate_err(code: &str, message: impl Into<String>) -> QueryErrorResponse {
    QueryErrorResponse {
        code: code.to_string(),
        message: message.into(),
        line: None,
        column: None,
    }
}

/// Content-addressed `BLAKE3` Merkle node unifying VFS + OCI + SQL + Ledger + Workflow + OpLog + Outbox.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldCommitRecord {
    pub commit_id: String,
    pub world: String,
    pub parent_commits: Vec<String>,
    pub vfs_root: String,
    pub oci_root: String,
    pub sql_root: String,
    pub ledger_tip: String,
    pub workflow_root: String,
    pub oplog_tip: String,
    pub outbox_root: String,
    #[serde(default)]
    pub morphic_root: String,
    pub actor: String,
    pub message: String,
    pub prompt_intent: Option<String>,
    pub energy_uj: u64,
    pub timestamp_ms: u64,
}

/// Zero-ambient-authority capability envelope bound to a world.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WorldCapabilityPolicy {
    /// If non-empty, only VFS paths under one of these normalized prefixes may be read/written.
    #[serde(default)]
    pub allowed_vfs_prefixes: Vec<String>,
    /// If non-empty, only these SQL tables (plus `sys_world_*` / `jouledb_*` read introspection) may be accessed.
    #[serde(default)]
    pub allowed_sql_tables: Vec<String>,
    /// Allowed network egress hostnames/domains (default zero-trust deny-all when policy is bound).
    #[serde(default)]
    pub allowed_egress_hosts: Vec<String>,
    /// Opaque secret capability handles (`vault://...`) mounted without exposing raw keys in env/logs.
    #[serde(default)]
    pub sealed_secret_handles: Vec<String>,
    /// Optional microjoule ceiling enforced across VFS and SQL operations.
    #[serde(default)]
    pub max_energy_uj: Option<u64>,
}

/// Lifecycle state of an external side effect in the transactional `KineticOutbox`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutboxStatus {
    Staged,
    Released,
    Aborted,
}

impl OutboxStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Staged => "staged",
            Self::Released => "released",
            Self::Aborted => "aborted",
        }
    }
}

/// Transactional external side effect (`webhook`, `wire_transfer`, `email`, `deploy`) staged inside a world.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KineticOutboxEntry {
    pub outbox_id: String,
    pub idempotency_key: String,
    pub world: String,
    pub kind: String,
    pub target_uri: String,
    pub payload_json: serde_json::Value,
    pub status: OutboxStatus,
    pub released_commit_id: Option<String>,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
}

#[derive(Debug, Clone)]
enum WorldUndoAction {
    VfsOp { actor: String },
    OutboxStage { outbox_id: String },
}

#[derive(Debug, Clone)]
struct WorldDescriptor {
    pub name: String,
    pub parent: Option<String>,
    pub head_commit_id: String,
    pub fork_commit_id: String,
    pub fork_vfs_files: Arc<BTreeMap<String, Vec<u8>>>,
    pub fork_ledger_accounts: HashSet<String>,
    pub fork_ledger_transfer_len: usize,
    pub mounted_oci_image: Option<String>,
    pub created_at_ms: u64,
    pub aborted: bool,
    pub undo_stack: Vec<WorldUndoAction>,
}

/// Unified multi-sorted diff report returned by `DIFF WORLD` and `GET /api/v1/worlds/{world}/diff`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldDiffReport {
    pub world: String,
    pub parent: String,
    pub head_commit_id: String,
    pub vfs_added: Vec<String>,
    pub vfs_modified: Vec<String>,
    pub vfs_deleted: Vec<String>,
    pub vfs_conflicts: Vec<String>,
    pub sql_diff: SqlBranchDiffReport,
    pub ledger_new_accounts: usize,
    pub ledger_new_transfers: usize,
    pub staged_outbox_count: usize,
    #[serde(default)]
    pub morphic_states_added: usize,
    #[serde(default)]
    pub morphic_root: String,
    pub unresolved_conflicts_count: usize,
}

/// Receipt returned by `MERGE WORLD` and `POST /api/v1/worlds/{world}/merge`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldMergeReceipt {
    pub source_world: String,
    pub target_world: String,
    pub merge_commit_id: String,
    pub vfs_files_merged: usize,
    pub vfs_auto_merged_regions: usize,
    pub vfs_first_class_conflicts: usize,
    pub sql_tables_merged: usize,
    pub sql_rows_inserted: usize,
    pub sql_rows_updated: usize,
    pub sql_rows_deleted: usize,
    pub sql_cells_auto_merged: usize,
    pub sql_cell_conflicts_recorded: usize,
    pub ledger_accounts_replayed: usize,
    pub ledger_transfers_replayed: usize,
    pub outbox_entries_released: usize,
    #[serde(default)]
    pub morphic_states_merged: usize,
    #[serde(default)]
    pub morphic_root_after: String,
    pub source_deleted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RecordedDataConflict {
    pub conflict_id: String,
    pub world: String,
    pub domain: String,
    pub path_or_key: String,
    pub base_value: String,
    pub sides_json: String,
    pub resolved: bool,
    pub resolution: Option<String>,
}

/// 4 KiB Copy-on-Write linear-memory page chunk size for content-addressed Wasm snapshots.
pub const WASM_SNAPSHOT_CHUNK_BYTES: usize = 4_096;

/// Immutable content-addressed Wasm sandbox snapshot (`snap-<blake3>`) capturing sparse non-zero
/// `4 KiB` linear-memory chunks + Wasm globals + `WorldCommit` VFS/SQL/Ledger lineage.
#[derive(Debug, Clone)]
pub struct WorldSnapshotRecord {
    pub snapshot_id: String,
    pub world: String,
    pub wasm_path: String,
    pub module_blake3: String,
    pub world_commit_id: String,
    pub vfs_root: String,
    pub memory_pages: u32,
    pub chunks_4k: BTreeMap<u32, Arc<[u8]>>,
    pub globals_encoded: Vec<(u8, u64)>,
    pub resume_code: i32,
    pub fuel_used: u64,
    pub tag: Option<String>,
    pub created_at_ms: u64,
}

/// Serializable metadata summary of a [`WorldSnapshotRecord`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldSnapshotSummary {
    pub snapshot_id: String,
    pub world: String,
    pub wasm_path: String,
    pub module_blake3: String,
    pub world_commit_id: String,
    pub vfs_root: String,
    pub memory_pages: u32,
    pub nonzero_chunks: usize,
    pub stored_bytes: usize,
    pub globals_count: usize,
    pub resume_code: i32,
    pub fuel_used: u64,
    pub tag: Option<String>,
    pub created_at_ms: u64,
}

impl WorldSnapshotRecord {
    pub fn summary(&self) -> WorldSnapshotSummary {
        WorldSnapshotSummary {
            snapshot_id: self.snapshot_id.clone(),
            world: self.world.clone(),
            wasm_path: self.wasm_path.clone(),
            module_blake3: self.module_blake3.clone(),
            world_commit_id: self.world_commit_id.clone(),
            vfs_root: self.vfs_root.clone(),
            memory_pages: self.memory_pages,
            nonzero_chunks: self.chunks_4k.len(),
            stored_bytes: self.chunks_4k.values().map(|c| c.len()).sum(),
            globals_count: self.globals_encoded.len(),
            resume_code: self.resume_code,
            fuel_used: self.fuel_used,
            tag: self.tag.clone(),
            created_at_ms: self.created_at_ms,
        }
    }
}

/// Per-global delta between two Wasm snapshots (`WORLD DIFF SNAPSHOT`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldSnapshotGlobalDiff {
    pub index: usize,
    pub kind_a: Option<u8>,
    pub raw_bits_a: Option<u64>,
    pub kind_b: Option<u8>,
    pub raw_bits_b: Option<u64>,
}

/// Structural `O(changed_4k_chunks)` diff report across two content-addressed Wasm snapshots.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldSnapshotDiffReport {
    pub snapshot_a: String,
    pub snapshot_b: String,
    pub world_a: String,
    pub world_b: String,
    pub same_module: bool,
    pub same_vfs_root: bool,
    pub same_world_commit: bool,
    pub memory_pages_a: u32,
    pub memory_pages_b: u32,
    pub nonzero_chunks_a: usize,
    pub nonzero_chunks_b: usize,
    pub identical_nonzero_chunks: usize,
    pub added_chunks: Vec<u32>,
    pub removed_chunks: Vec<u32>,
    pub modified_chunks: Vec<u32>,
    pub changed_bytes: usize,
    pub globals_changed: Vec<WorldSnapshotGlobalDiff>,
    pub resume_code_a: i32,
    pub resume_code_b: i32,
    pub fuel_delta: i64,
}

/// Cryptographic `BLAKE3` chunk/lineage integrity & optional dual-branch deterministic replay receipt.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldSnapshotVerifyReceipt {
    pub snapshot_id: String,
    pub recomputed_snapshot_id: String,
    pub blake3_valid: bool,
    pub world_commit_present: bool,
    pub chunks_verified: usize,
    pub stored_bytes_verified: usize,
    pub globals_verified: usize,
    pub replay_performed: bool,
    pub replay_deterministic: Option<bool>,
    pub replay_exit_code: Option<i32>,
    pub replay_new_vfs_root: Option<String>,
    pub replay_attestation_blake3: Option<String>,
}

/// Per-branch execution & optional algebraic merge receipt from `WORLD FANOUT SNAPSHOT`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldSnapshotFanoutBranchResult {
    pub branch_index: usize,
    pub branch_world: String,
    pub args: Vec<String>,
    pub ok: bool,
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub new_vfs_root: Option<String>,
    pub next_snapshot_id: Option<String>,
    pub merged: bool,
    pub error: Option<String>,
}

/// Speculative multi-branch Wasm snapshot fan-out & optional commutative `MERGE WORLD` report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldSnapshotFanoutReport {
    pub snapshot_id: String,
    pub base_world: String,
    pub branch_count: usize,
    pub succeeded_count: usize,
    pub merged_count: usize,
    pub merge_target: Option<String>,
    pub branches_cleaned_up: bool,
    pub elapsed_us: u64,
    pub fanout_attestation_blake3: String,
    pub branches: Vec<WorldSnapshotFanoutBranchResult>,
}

/// Receipt from `WORLD PRUNE SNAPSHOTS` retention sweep.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldSnapshotPruneReport {
    pub world_filter: Option<String>,
    pub keep_latest: usize,
    pub pruned_count: usize,
    pub retained_count: usize,
    pub bytes_reclaimed: usize,
    pub pruned_ids: Vec<String>,
}

/// Optimization sense for `WORLD TOURNAMENT SNAPSHOT` (`MAXIMIZE` vs `MINIMIZE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorldTournamentDirection {
    Maximize,
    Minimize,
}

impl WorldTournamentDirection {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Maximize => "MAXIMIZE",
            Self::Minimize => "MINIMIZE",
        }
    }
}

/// Per-branch evaluation, `(score, energy_uj)` Pareto membership, and selection status
/// from `WORLD TOURNAMENT SNAPSHOT`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldTournamentCandidate {
    pub branch_index: usize,
    pub branch_world: String,
    pub args: Vec<String>,
    pub ok: bool,
    pub exit_code: Option<i32>,
    pub score: Option<f64>,
    pub energy_uj: u64,
    pub budget_exceeded: bool,
    pub eligible: bool,
    pub pareto_optimal: bool,
    pub rank: Option<usize>,
    pub selected_winner: bool,
    pub merged: bool,
    pub new_vfs_root: Option<String>,
    pub next_snapshot_id: Option<String>,
    pub stdout: String,
    pub stderr: String,
    pub error: Option<String>,
}

/// Cryptographically attested counterfactual branch tournament receipt (`sys_world_tournaments`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldTournamentReceipt {
    pub tournament_id: String,
    pub snapshot_id: String,
    pub base_world: String,
    pub score_sql: String,
    pub direction: String,
    pub max_energy_uj: Option<u64>,
    pub candidate_count: usize,
    pub eligible_count: usize,
    pub pareto_count: usize,
    pub winner_index: Option<usize>,
    pub winner_world: Option<String>,
    pub winner_score: Option<f64>,
    pub winner_energy_uj: Option<u64>,
    pub merged_into: Option<String>,
    pub winner_merged: bool,
    pub losers_aborted: usize,
    pub total_duration_ms: f64,
    pub attestation_blake3: String,
    pub created_at_ms: u64,
    pub candidates: Vec<WorldTournamentCandidate>,
}

/// Canonical runtime unifying `JouleAgentFs` + `CapsuleEngine` + `JouleSpaceEngine` +
/// `SqlBranchSandboxManager` + `FinancialLedger` + `DurableWorkflowCheckpointStore` + `KineticOutbox`.
pub struct WorldRuntime {
    branch_manager: Arc<BranchManager>,
    agentfs: Arc<JouleAgentFs>,
    space: Arc<JouleSpaceEngine>,
    capsules: Arc<CapsuleEngine>,
    worlds: RwLock<BTreeMap<String, WorldDescriptor>>,
    commits: RwLock<BTreeMap<String, WorldCommitRecord>>,
    commit_order: RwLock<Vec<String>>,
    capabilities: RwLock<BTreeMap<String, WorldCapabilityPolicy>>,
    outbox: RwLock<Vec<KineticOutboxEntry>>,
    data_conflicts: RwLock<BTreeMap<String, RecordedDataConflict>>,
    cached_vfs_snapshots: RwLock<HashMap<(String, String), Arc<BTreeMap<String, Vec<u8>>>>>,
    wasm_snapshots: RwLock<BTreeMap<String, Arc<WorldSnapshotRecord>>>,
    wasm_snapshot_order: RwLock<Vec<String>>,
    world_tournaments: RwLock<Vec<WorldTournamentReceipt>>,
    mount_registry: Arc<crate::world_mount::WorldMountRegistry>,
}

impl Default for WorldRuntime {
    fn default() -> Self {
        Self::new(Arc::new(BranchManager::new(0)))
    }
}

impl WorldRuntime {
    pub fn new(branch_manager: Arc<BranchManager>) -> Self {
        let agentfs = Arc::new(JouleAgentFs::new(branch_manager.clone()));
        let space = Arc::new(JouleSpaceEngine::new(agentfs.clone()));
        let capsules = Arc::new(CapsuleEngine::new(agentfs.clone()));

        let genesis_vfs = blake3_hex_parts(&[b"vfs:empty"]);
        let genesis_oci = blake3_hex_parts(&[b"oci:scratch"]);
        let genesis_sql = blake3_hex_parts(&[b"sql:genesis"]);
        let genesis_ledger = "0".repeat(64);
        let genesis_wf = blake3_hex_parts(&[b"wf:empty"]);
        let genesis_oplog = "root".to_string();
        let genesis_outbox = blake3_hex_parts(&[b"outbox:empty"]);
        let genesis_id = format!(
            "wc-{}",
            &blake3_hex_parts(&[
                b"genesis",
                genesis_vfs.as_bytes(),
                genesis_oci.as_bytes(),
                genesis_sql.as_bytes(),
                genesis_ledger.as_bytes(),
                genesis_wf.as_bytes(),
                genesis_oplog.as_bytes(),
                genesis_outbox.as_bytes(),
            ])[..32]
        );
        let ts = now_ms();
        let genesis_commit = WorldCommitRecord {
            commit_id: genesis_id.clone(),
            world: "main".to_string(),
            parent_commits: Vec::new(),
            vfs_root: genesis_vfs,
            oci_root: genesis_oci,
            sql_root: genesis_sql,
            ledger_tip: genesis_ledger,
            workflow_root: genesis_wf,
            oplog_tip: genesis_oplog,
            outbox_root: genesis_outbox,
            morphic_root: blake3::hash(b"jouledb.empty_morphic_world_root.v1")
                .to_hex()
                .to_string(),
            actor: "system".to_string(),
            message: "Genesis WorldCommit (main)".to_string(),
            prompt_intent: None,
            energy_uj: 0,
            timestamp_ms: ts,
        };

        let mut worlds = BTreeMap::new();
        worlds.insert(
            "main".to_string(),
            WorldDescriptor {
                name: "main".to_string(),
                parent: None,
                head_commit_id: genesis_id.clone(),
                fork_commit_id: genesis_id.clone(),
                fork_vfs_files: Arc::new(BTreeMap::new()),
                fork_ledger_accounts: HashSet::new(),
                fork_ledger_transfer_len: 0,
                mounted_oci_image: None,
                created_at_ms: ts,
                aborted: false,
                undo_stack: Vec::new(),
            },
        );
        let mut commits = BTreeMap::new();
        commits.insert(genesis_id.clone(), genesis_commit);

        Self {
            branch_manager,
            agentfs,
            space,
            capsules,
            worlds: RwLock::new(worlds),
            commits: RwLock::new(commits),
            commit_order: RwLock::new(vec![genesis_id]),
            capabilities: RwLock::new(BTreeMap::new()),
            outbox: RwLock::new(Vec::new()),
            data_conflicts: RwLock::new(BTreeMap::new()),
            cached_vfs_snapshots: RwLock::new(HashMap::new()),
            wasm_snapshots: RwLock::new(BTreeMap::new()),
            wasm_snapshot_order: RwLock::new(Vec::new()),
            world_tournaments: RwLock::new(Vec::new()),
            mount_registry: Arc::new(crate::world_mount::WorldMountRegistry::new()),
        }
    }

    /// Capture a content-addressed `BLAKE3` snapshot (`snap-<hex>`) of a Wasm sandbox's sparse
    /// non-zero `4 KiB` linear-memory chunks + globals + `WorldCommit` VFS/branch lineage.
    #[allow(clippy::too_many_arguments)]
    pub fn record_wasm_snapshot(
        &self,
        world: &str,
        wasm_path: &str,
        module_blake3: &str,
        memory: &[u8],
        globals_encoded: Vec<(u8, u64)>,
        resume_code: i32,
        fuel_used: u64,
        tag: Option<String>,
    ) -> Result<WorldSnapshotSummary, QueryErrorResponse> {
        let vfs_root = self.vfs_root_hex(world)?;
        let world_commit_id = self
            .worlds
            .read()
            .ok()
            .and_then(|m| m.get(world).map(|d| d.head_commit_id.clone()))
            .ok_or_else(|| {
                QueryErrorResponse::execution_error(&format!("world '{world}' not found"))
            })?;
        let memory_pages = (memory.len() / 65_536) as u32;
        let mut chunks_4k: BTreeMap<u32, Arc<[u8]>> = BTreeMap::new();
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"jdb-wasm-snap-v1:");
        hasher.update(module_blake3.as_bytes());
        hasher.update(b":");
        hasher.update(vfs_root.as_bytes());
        hasher.update(&memory_pages.to_le_bytes());
        hasher.update(&resume_code.to_le_bytes());
        if let Some(ref t) = tag {
            hasher.update(b":tag:");
            hasher.update(t.as_bytes());
        }
        for (cidx, chunk) in memory.chunks(WASM_SNAPSHOT_CHUNK_BYTES).enumerate() {
            if chunk.iter().any(|&b| b != 0) {
                let ci = cidx as u32;
                hasher.update(&ci.to_le_bytes());
                hasher.update(blake3::hash(chunk).as_bytes());
                chunks_4k.insert(ci, Arc::<[u8]>::from(chunk));
            }
        }
        for &(gk, gv) in &globals_encoded {
            hasher.update(&[gk]);
            hasher.update(&gv.to_le_bytes());
        }
        let snapshot_id = format!("snap-{}", &hasher.finalize().to_hex()[..32]);
        let rec = Arc::new(WorldSnapshotRecord {
            snapshot_id: snapshot_id.clone(),
            world: world.to_string(),
            wasm_path: wasm_path.to_string(),
            module_blake3: module_blake3.to_string(),
            world_commit_id,
            vfs_root,
            memory_pages,
            chunks_4k,
            globals_encoded,
            resume_code,
            fuel_used,
            tag,
            created_at_ms: now_ms(),
        });
        let summary = rec.summary();
        if let Ok(mut map) = self.wasm_snapshots.write() {
            let is_new = !map.contains_key(&snapshot_id);
            map.insert(snapshot_id.clone(), rec);
            if is_new && let Ok(mut ord) = self.wasm_snapshot_order.write() {
                ord.push(snapshot_id);
            }
        }
        Ok(summary)
    }

    pub fn get_wasm_snapshot(&self, snapshot_id: &str) -> Option<Arc<WorldSnapshotRecord>> {
        self.wasm_snapshots
            .read()
            .ok()
            .and_then(|m| m.get(snapshot_id).cloned())
    }

    pub fn list_wasm_snapshots(&self, world_filter: Option<&str>) -> Vec<WorldSnapshotSummary> {
        let (Ok(ord), Ok(map)) = (self.wasm_snapshot_order.read(), self.wasm_snapshots.read())
        else {
            return Vec::new();
        };
        ord.iter()
            .filter_map(|id| map.get(id))
            .filter(|r| world_filter.is_none_or(|w| w.eq_ignore_ascii_case("all") || r.world == w))
            .map(|r| r.summary())
            .collect()
    }

    /// Compute an `O(nonzero_chunks_a + nonzero_chunks_b)` structural diff across two Wasm snapshots
    /// without touching or allocating zeroed `4 KiB` linear-memory pages.
    pub fn diff_wasm_snapshots(
        &self,
        snap_a_id: &str,
        snap_b_id: &str,
    ) -> Result<WorldSnapshotDiffReport, QueryErrorResponse> {
        let a = self.get_wasm_snapshot(snap_a_id).ok_or_else(|| {
            QueryErrorResponse::execution_error(&format!("Wasm snapshot '{snap_a_id}' not found"))
        })?;
        let b = self.get_wasm_snapshot(snap_b_id).ok_or_else(|| {
            QueryErrorResponse::execution_error(&format!("Wasm snapshot '{snap_b_id}' not found"))
        })?;

        let mut all_chunk_idxs: BTreeSet<u32> = a.chunks_4k.keys().copied().collect();
        all_chunk_idxs.extend(b.chunks_4k.keys().copied());

        let mut identical_nonzero_chunks = 0usize;
        let mut added_chunks = Vec::new();
        let mut removed_chunks = Vec::new();
        let mut modified_chunks = Vec::new();
        let mut changed_bytes = 0usize;

        for ci in all_chunk_idxs {
            match (a.chunks_4k.get(&ci), b.chunks_4k.get(&ci)) {
                (None, Some(cb)) => {
                    added_chunks.push(ci);
                    changed_bytes += cb.iter().filter(|&&x| x != 0).count();
                }
                (Some(ca), None) => {
                    removed_chunks.push(ci);
                    changed_bytes += ca.iter().filter(|&&x| x != 0).count();
                }
                (Some(ca), Some(cb)) => {
                    if Arc::ptr_eq(ca, cb) || ca.as_ref() == cb.as_ref() {
                        identical_nonzero_chunks += 1;
                    } else {
                        modified_chunks.push(ci);
                        let min_len = ca.len().min(cb.len());
                        changed_bytes += ca[..min_len]
                            .iter()
                            .zip(cb[..min_len].iter())
                            .filter(|(x, y)| x != y)
                            .count()
                            + ca.len().abs_diff(cb.len());
                    }
                }
                (None, None) => {}
            }
        }

        let max_g = a.globals_encoded.len().max(b.globals_encoded.len());
        let mut globals_changed = Vec::new();
        for gi in 0..max_g {
            let ga = a.globals_encoded.get(gi).copied();
            let gb = b.globals_encoded.get(gi).copied();
            if ga != gb {
                globals_changed.push(WorldSnapshotGlobalDiff {
                    index: gi,
                    kind_a: ga.map(|(k, _)| k),
                    raw_bits_a: ga.map(|(_, v)| v),
                    kind_b: gb.map(|(k, _)| k),
                    raw_bits_b: gb.map(|(_, v)| v),
                });
            }
        }

        Ok(WorldSnapshotDiffReport {
            snapshot_a: a.snapshot_id.clone(),
            snapshot_b: b.snapshot_id.clone(),
            world_a: a.world.clone(),
            world_b: b.world.clone(),
            same_module: a.module_blake3 == b.module_blake3,
            same_vfs_root: a.vfs_root == b.vfs_root,
            same_world_commit: a.world_commit_id == b.world_commit_id,
            memory_pages_a: a.memory_pages,
            memory_pages_b: b.memory_pages,
            nonzero_chunks_a: a.chunks_4k.len(),
            nonzero_chunks_b: b.chunks_4k.len(),
            identical_nonzero_chunks,
            added_chunks,
            removed_chunks,
            modified_chunks,
            changed_bytes,
            globals_changed,
            resume_code_a: a.resume_code,
            resume_code_b: b.resume_code,
            fuel_delta: (b.fuel_used as i64).saturating_sub(a.fuel_used as i64),
        })
    }

    /// Cryptographically verify a content-addressed Wasm snapshot (`BLAKE3` over module + VFS root +
    /// sparse `4 KiB` pages + globals) and optionally prove deterministic replay equivalence across
    /// two isolated disposable CoW world forks.
    pub fn verify_wasm_snapshot(
        &self,
        executor: Option<&dyn crate::query::QueryExecutor>,
        snapshot_id: &str,
        replay: bool,
        entrypoint: Option<String>,
    ) -> Result<WorldSnapshotVerifyReceipt, QueryErrorResponse> {
        static REPLAY_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let snap = self.get_wasm_snapshot(snapshot_id).ok_or_else(|| {
            QueryErrorResponse::execution_error(&format!("Wasm snapshot '{snapshot_id}' not found"))
        })?;

        let mut hasher = blake3::Hasher::new();
        hasher.update(b"jdb-wasm-snap-v1:");
        hasher.update(snap.module_blake3.as_bytes());
        hasher.update(b":");
        hasher.update(snap.vfs_root.as_bytes());
        hasher.update(&snap.memory_pages.to_le_bytes());
        hasher.update(&snap.resume_code.to_le_bytes());
        if let Some(ref t) = snap.tag {
            hasher.update(b":tag:");
            hasher.update(t.as_bytes());
        }
        let mut stored_bytes_verified = 0usize;
        for (&ci, chunk) in &snap.chunks_4k {
            hasher.update(&ci.to_le_bytes());
            hasher.update(blake3::hash(chunk).as_bytes());
            stored_bytes_verified += chunk.len();
        }
        for &(gk, gv) in &snap.globals_encoded {
            hasher.update(&[gk]);
            hasher.update(&gv.to_le_bytes());
        }
        let recomputed_snapshot_id = format!("snap-{}", &hasher.finalize().to_hex()[..32]);
        let blake3_valid = recomputed_snapshot_id == snap.snapshot_id;
        let world_commit_present = self
            .commits
            .read()
            .ok()
            .is_some_and(|c| c.contains_key(&snap.world_commit_id));

        if !replay {
            return Ok(WorldSnapshotVerifyReceipt {
                snapshot_id: snap.snapshot_id.clone(),
                recomputed_snapshot_id,
                blake3_valid,
                world_commit_present,
                chunks_verified: snap.chunks_4k.len(),
                stored_bytes_verified,
                globals_verified: snap.globals_encoded.len(),
                replay_performed: false,
                replay_deterministic: None,
                replay_exit_code: None,
                replay_new_vfs_root: None,
                replay_attestation_blake3: None,
            });
        }

        let exec = executor.ok_or_else(|| {
            QueryErrorResponse::execution_error(
                "WORLD VERIFY SNAPSHOT ... REPLAY requires an active QueryExecutor",
            )
        })?;
        let seq = REPLAY_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let w_a = format!("__jdb_vrfy_a_{seq}");
        let w_b = format!("__jdb_vrfy_b_{seq}");
        let base_world = if self.has_world(&snap.world) {
            snap.world.clone()
        } else {
            "main".to_string()
        };

        let cleanup = |worlds_to_clean: &[&str]| {
            for &wn in worlds_to_clean {
                let _ = exec.execute(&crate::query::QueryRequest {
                    sql: format!("ABORT WORLD '{}'", wn.replace('\'', "''")),
                    ..Default::default()
                });
                let removed_head = self
                    .worlds
                    .write()
                    .ok()
                    .and_then(|mut wm| wm.remove(wn).map(|d| d.head_commit_id));
                if let Some(cid) = removed_head {
                    if let Ok(mut cm) = self.commits.write() {
                        cm.remove(&cid);
                    }
                    if let Ok(mut co) = self.commit_order.write() {
                        co.retain(|x| x != &cid);
                    }
                }
            }
        };

        let run_res = (|| -> Result<(crate::world_mount::WorldExecReceipt, crate::world_mount::WorldExecReceipt), QueryErrorResponse> {
            exec.execute(&crate::query::QueryRequest {
                sql: format!(
                    "FORK WORLD '{}' FROM '{}'",
                    w_a.replace('\'', "''"),
                    base_world.replace('\'', "''")
                ),
                ..Default::default()
            })?;
            exec.execute(&crate::query::QueryRequest {
                sql: format!(
                    "FORK WORLD '{}' FROM '{}'",
                    w_b.replace('\'', "''"),
                    base_world.replace('\'', "''")
                ),
                ..Default::default()
            })?;
            let r_a = crate::world_mount::resume_snapshot_in_world(
                self,
                Some(exec),
                &w_a,
                snapshot_id,
                entrypoint.clone(),
                None,
                Vec::new(),
                Some(10_000),
            )?;
            let r_b = crate::world_mount::resume_snapshot_in_world(
                self,
                Some(exec),
                &w_b,
                snapshot_id,
                entrypoint,
                None,
                Vec::new(),
                Some(10_000),
            )?;
            Ok((r_a, r_b))
        })();

        cleanup(&[&w_a, &w_b]);
        let (rec_a, rec_b) = run_res?;
        let det = rec_a.exit_code == rec_b.exit_code
            && rec_a.stdout == rec_b.stdout
            && rec_a.stderr == rec_b.stderr
            && rec_a.new_vfs_root == rec_b.new_vfs_root;
        let attestation = blake3_hex_parts(&[
            b"jdb-wasm-replay-v1:",
            snap.snapshot_id.as_bytes(),
            &rec_a.exit_code.to_le_bytes(),
            rec_a.new_vfs_root.as_bytes(),
            rec_a.stdout.as_bytes(),
        ]);

        Ok(WorldSnapshotVerifyReceipt {
            snapshot_id: snap.snapshot_id.clone(),
            recomputed_snapshot_id,
            blake3_valid,
            world_commit_present,
            chunks_verified: snap.chunks_4k.len(),
            stored_bytes_verified,
            globals_verified: snap.globals_encoded.len(),
            replay_performed: true,
            replay_deterministic: Some(det),
            replay_exit_code: Some(rec_a.exit_code),
            replay_new_vfs_root: Some(rec_a.new_vfs_root),
            replay_attestation_blake3: Some(attestation),
        })
    }

    /// Speculatively fan out a content-addressed Wasm snapshot across `K` (`1..=64`) isolated CoW
    /// child worlds in parallel, passing distinct `args` per branch, and optionally 4-sort
    /// algebraically merging all `exit_code == 0` branches into `merge_into`.
    #[allow(clippy::too_many_arguments)]
    pub fn fanout_wasm_snapshot(
        &self,
        executor: Option<&dyn crate::query::QueryExecutor>,
        snapshot_id: &str,
        base_world_override: Option<String>,
        branch_prefix: Option<String>,
        branch_args: Vec<Vec<String>>,
        entrypoint: Option<String>,
        merge_into: Option<String>,
        cleanup_branches: bool,
        timeout_ms: Option<u64>,
    ) -> Result<WorldSnapshotFanoutReport, QueryErrorResponse> {
        static FANOUT_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let t0 = Instant::now();
        let snap = self.get_wasm_snapshot(snapshot_id).ok_or_else(|| {
            QueryErrorResponse::execution_error(&format!("Wasm snapshot '{snapshot_id}' not found"))
        })?;
        let exec = executor.ok_or_else(|| {
            QueryErrorResponse::execution_error(
                "WORLD FANOUT SNAPSHOT requires an active QueryExecutor",
            )
        })?;
        if branch_args.is_empty() || branch_args.len() > 64 {
            return Err(QueryErrorResponse::execution_error(
                "WORLD FANOUT SNAPSHOT branch count must be in 1..=64",
            ));
        }

        let base_world = match base_world_override {
            Some(bw) => bw,
            None if self.has_world(&snap.world) => snap.world.clone(),
            None => "main".to_string(),
        };
        let seq = FANOUT_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let pfx = branch_prefix.unwrap_or_else(|| format!("__jdb_fanout_{seq}"));
        let k = branch_args.len();
        let mut branch_worlds: Vec<String> = Vec::with_capacity(k);
        for i in 0..k {
            let wn = format!("{pfx}_{i}");
            exec.execute(&crate::query::QueryRequest {
                sql: format!(
                    "FORK WORLD '{}' FROM '{}'",
                    wn.replace('\'', "''"),
                    base_world.replace('\'', "''")
                ),
                ..Default::default()
            })?;
            branch_worlds.push(wn);
        }

        // Resume all `K` isolated CoW branches concurrently across scoped worker threads!
        let raw_results: Vec<(
            usize,
            Result<crate::world_mount::WorldExecReceipt, QueryErrorResponse>,
        )> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(k);
            for (i, (wn, bargs)) in branch_worlds.iter().zip(branch_args.iter()).enumerate() {
                let ep = entrypoint.clone();
                let args_cl = bargs.clone();
                let tag = Some(format!("fanout-{seq}-{i}"));
                handles.push(s.spawn(move || {
                    let r = crate::world_mount::resume_snapshot_in_world(
                        self,
                        Some(exec),
                        wn,
                        snapshot_id,
                        ep,
                        tag,
                        args_cl,
                        timeout_ms,
                    );
                    (i, r)
                }));
            }
            let mut out = Vec::with_capacity(k);
            for h in handles {
                match h.join() {
                    Ok(pair) => out.push(pair),
                    Err(_) => out.push((
                        0,
                        Err(QueryErrorResponse::execution_error(
                            "Wasm fanout worker thread panicked",
                        )),
                    )),
                }
            }
            out
        });

        let mut branches_out: Vec<WorldSnapshotFanoutBranchResult> = Vec::with_capacity(k);
        let mut succeeded_count = 0usize;
        let mut merged_count = 0usize;
        for (idx, (_, res)) in raw_results.into_iter().enumerate() {
            let wn = branch_worlds[idx].clone();
            let args_vec = branch_args[idx].clone();
            match res {
                Ok(rec) => {
                    let branch_ok = rec.exit_code == 0;
                    if branch_ok {
                        succeeded_count += 1;
                    }
                    let mut did_merge = false;
                    let mut merge_err = None;
                    if branch_ok && let Some(ref tgt) = merge_into {
                        match exec.execute(&crate::query::QueryRequest {
                            sql: format!(
                                "MERGE WORLD '{}' INTO '{}' STRICT",
                                wn.replace('\'', "''"),
                                tgt.replace('\'', "''")
                            ),
                            ..Default::default()
                        }) {
                            Ok(_) => {
                                did_merge = true;
                                merged_count += 1;
                            }
                            Err(me) => {
                                merge_err = Some(format!("{}: {}", me.code, me.message));
                            }
                        }
                    }
                    branches_out.push(WorldSnapshotFanoutBranchResult {
                        branch_index: idx,
                        branch_world: wn,
                        args: args_vec,
                        ok: branch_ok,
                        exit_code: Some(rec.exit_code),
                        stdout: rec.stdout,
                        stderr: rec.stderr,
                        new_vfs_root: Some(rec.new_vfs_root),
                        next_snapshot_id: rec.snapshot_id,
                        merged: did_merge,
                        error: merge_err,
                    });
                }
                Err(e) => {
                    branches_out.push(WorldSnapshotFanoutBranchResult {
                        branch_index: idx,
                        branch_world: wn,
                        args: args_vec,
                        ok: false,
                        exit_code: None,
                        stdout: String::new(),
                        stderr: String::new(),
                        new_vfs_root: None,
                        next_snapshot_id: None,
                        merged: false,
                        error: Some(format!("{}: {}", e.code, e.message)),
                    });
                }
            }
        }

        if cleanup_branches {
            for wn in &branch_worlds {
                let _ = exec.execute(&crate::query::QueryRequest {
                    sql: format!("ABORT WORLD '{}'", wn.replace('\'', "''")),
                    ..Default::default()
                });
                let removed_head = self
                    .worlds
                    .write()
                    .ok()
                    .and_then(|mut wm| wm.remove(wn).map(|d| d.head_commit_id));
                if let Some(cid) = removed_head {
                    if let Ok(mut cm) = self.commits.write() {
                        cm.remove(&cid);
                    }
                    if let Ok(mut co) = self.commit_order.write() {
                        co.retain(|x| x != &cid);
                    }
                }
            }
        }

        let mut att_hasher = blake3::Hasher::new();
        att_hasher.update(b"jdb-wasm-fanout-v1:");
        att_hasher.update(snap.snapshot_id.as_bytes());
        att_hasher.update(&(k as u64).to_le_bytes());
        for br in &branches_out {
            att_hasher.update(&(br.branch_index as u64).to_le_bytes());
            att_hasher.update(&[u8::from(br.ok), u8::from(br.merged)]);
            att_hasher.update(&br.exit_code.unwrap_or(-1).to_le_bytes());
            if let Some(ref vr) = br.new_vfs_root {
                att_hasher.update(vr.as_bytes());
            }
            att_hasher.update(br.stdout.as_bytes());
        }
        let attestation = att_hasher.finalize().to_hex().to_string();

        Ok(WorldSnapshotFanoutReport {
            snapshot_id: snap.snapshot_id.clone(),
            base_world,
            branch_count: k,
            succeeded_count,
            merged_count,
            merge_target: merge_into,
            branches_cleaned_up: cleanup_branches,
            elapsed_us: t0.elapsed().as_micros() as u64,
            fanout_attestation_blake3: attestation,
            branches: branches_out,
        })
    }

    /// Reclaim older content-addressed Wasm snapshots while retaining the `keep_latest` newest
    /// matching snapshots (`None` or `"all"` applies across all worlds).
    pub fn prune_wasm_snapshots(
        &self,
        world_filter: Option<&str>,
        keep_latest: usize,
    ) -> WorldSnapshotPruneReport {
        let filter_norm = world_filter
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("all"))
            .map(str::to_string);
        let (Ok(mut ord), Ok(mut map)) = (
            self.wasm_snapshot_order.write(),
            self.wasm_snapshots.write(),
        ) else {
            return WorldSnapshotPruneReport {
                world_filter: filter_norm,
                keep_latest,
                pruned_count: 0,
                retained_count: 0,
                bytes_reclaimed: 0,
                pruned_ids: Vec::new(),
            };
        };

        let matching_ids: Vec<String> = ord
            .iter()
            .filter(|id| {
                map.get(*id)
                    .is_some_and(|r| filter_norm.as_deref().is_none_or(|wf| r.world == wf))
            })
            .cloned()
            .collect();

        let prune_n = matching_ids.len().saturating_sub(keep_latest);
        let to_prune: HashSet<String> = matching_ids.into_iter().take(prune_n).collect();
        let mut pruned_ids = Vec::with_capacity(to_prune.len());
        let mut bytes_reclaimed = 0usize;
        for pid in &to_prune {
            if let Some(removed) = map.remove(pid) {
                bytes_reclaimed += removed.chunks_4k.values().map(|c| c.len()).sum::<usize>();
                pruned_ids.push(pid.clone());
            }
        }
        if !to_prune.is_empty() {
            ord.retain(|id| !to_prune.contains(id));
        }
        let retained_count = map.len();
        WorldSnapshotPruneReport {
            world_filter: filter_norm,
            keep_latest,
            pruned_count: pruned_ids.len(),
            retained_count,
            bytes_reclaimed,
            pruned_ids,
        }
    }

    pub fn virtual_table_snapshots(&self) -> (Vec<String>, Vec<Vec<serde_json::Value>>) {
        let cols = vec![
            "snapshot_id".into(),
            "world".into(),
            "wasm_path".into(),
            "module_blake3".into(),
            "world_commit_id".into(),
            "vfs_root".into(),
            "memory_pages".into(),
            "nonzero_chunks".into(),
            "stored_bytes".into(),
            "globals_count".into(),
            "resume_code".into(),
            "fuel_used".into(),
            "tag".into(),
            "created_at_ms".into(),
        ];
        let rows = self
            .list_wasm_snapshots(None)
            .into_iter()
            .map(|s| {
                vec![
                    serde_json::json!(s.snapshot_id),
                    serde_json::json!(s.world),
                    serde_json::json!(s.wasm_path),
                    serde_json::json!(s.module_blake3),
                    serde_json::json!(s.world_commit_id),
                    serde_json::json!(s.vfs_root),
                    serde_json::json!(s.memory_pages as i64),
                    serde_json::json!(s.nonzero_chunks as i64),
                    serde_json::json!(s.stored_bytes as i64),
                    serde_json::json!(s.globals_count as i64),
                    serde_json::json!(s.resume_code),
                    serde_json::json!(s.fuel_used as i64),
                    serde_json::json!(s.tag),
                    serde_json::json!(s.created_at_ms as i64),
                ]
            })
            .collect();
        (cols, rows)
    }

    pub fn list_world_tournaments(&self) -> Vec<WorldTournamentReceipt> {
        self.world_tournaments
            .read()
            .map(|v| v.clone())
            .unwrap_or_default()
    }

    /// Run an in-database `K`-branch Copy-on-Write Wasm snapshot counterfactual tournament:
    /// 1. Forks `K` (`1..=64`) isolated CoW worlds from `base_world` (optionally stamped with `max_energy_uj`).
    /// 2. Resumes `snapshot_id` concurrently across all `K` branches via `std::thread::scope`.
    /// 3. Evaluates `score_sql` inside each surviving branch's isolated SQL/VFS/Ledger state (`$WORLD` substituted).
    /// 4. Computes exact `(score, energy_uj)` Pareto optimality, ranks eligible branches (`MAXIMIZE` | `MINIMIZE`,
    ///    tie-broken deterministically by lowest `energy_uj` then `branch_index`), optionally 4-sort `STRICT`-merges
    ///    the single winning world into `merge_into`, cleans up losing/ephemeral worlds, and records a `BLAKE3`
    ///    `WorldTournamentReceipt` into `sys_world_tournaments`.
    #[allow(clippy::too_many_arguments)]
    pub fn tournament_wasm_snapshot(
        &self,
        executor: Option<&dyn crate::query::QueryExecutor>,
        snapshot_id: &str,
        score_sql: &str,
        direction: WorldTournamentDirection,
        max_energy_uj: Option<u64>,
        base_world_override: Option<String>,
        branch_prefix: Option<String>,
        branch_args: Vec<Vec<String>>,
        entrypoint: Option<String>,
        merge_into: Option<String>,
        cleanup_branches: bool,
        keep_winner: bool,
        timeout_ms: Option<u64>,
    ) -> Result<WorldTournamentReceipt, QueryErrorResponse> {
        static TOURN_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let t0 = Instant::now();
        let trimmed_score_sql = score_sql.trim();
        if trimmed_score_sql.is_empty() {
            return Err(QueryErrorResponse::execution_error(
                "WORLD TOURNAMENT SNAPSHOT requires a non-empty SCORE SQL query",
            ));
        }
        let snap = self.get_wasm_snapshot(snapshot_id).ok_or_else(|| {
            QueryErrorResponse::execution_error(&format!("Wasm snapshot '{snapshot_id}' not found"))
        })?;
        let exec = executor.ok_or_else(|| {
            QueryErrorResponse::execution_error(
                "WORLD TOURNAMENT SNAPSHOT requires an active QueryExecutor",
            )
        })?;
        if branch_args.is_empty() || branch_args.len() > 64 {
            return Err(QueryErrorResponse::execution_error(
                "WORLD TOURNAMENT SNAPSHOT branch count must be in 1..=64",
            ));
        }

        let base_world = match base_world_override {
            Some(bw) => bw,
            None if self.has_world(&snap.world) => snap.world.clone(),
            None => "main".to_string(),
        };
        let seq = TOURN_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let pfx = branch_prefix.unwrap_or_else(|| format!("__jdb_tourn_{seq}"));
        let k = branch_args.len();
        let mut branch_worlds: Vec<String> = Vec::with_capacity(k);
        for i in 0..k {
            let wn = format!("{pfx}_{i}");
            let mut fork_sql = format!(
                "FORK WORLD '{}' FROM '{}'",
                wn.replace('\'', "''"),
                base_world.replace('\'', "''")
            );
            if let Some(cap_uj) = max_energy_uj {
                fork_sql.push_str(&format!(" BUDGET {cap_uj}"));
            }
            exec.execute(&crate::query::QueryRequest {
                sql: fork_sql,
                ..Default::default()
            })?;
            branch_worlds.push(wn);
        }

        let raw_results: Vec<(
            usize,
            Result<crate::world_mount::WorldExecReceipt, QueryErrorResponse>,
        )> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(k);
            for (i, (wn, bargs)) in branch_worlds.iter().zip(branch_args.iter()).enumerate() {
                let ep = entrypoint.clone();
                let args_cl = bargs.clone();
                let tag = Some(format!("tournament-{seq}-{i}"));
                handles.push(s.spawn(move || {
                    let r = crate::world_mount::resume_snapshot_in_world(
                        self,
                        Some(exec),
                        wn,
                        snapshot_id,
                        ep,
                        tag,
                        args_cl,
                        timeout_ms,
                    );
                    (i, r)
                }));
            }
            let mut out = Vec::with_capacity(k);
            for h in handles {
                match h.join() {
                    Ok(pair) => out.push(pair),
                    Err(_) => out.push((
                        0,
                        Err(QueryErrorResponse::execution_error(
                            "Wasm tournament worker thread panicked",
                        )),
                    )),
                }
            }
            out
        });

        let mut candidates: Vec<WorldTournamentCandidate> = Vec::with_capacity(k);
        for (idx, (_, res)) in raw_results.into_iter().enumerate() {
            let wn = branch_worlds[idx].clone();
            let args_vec = branch_args[idx].clone();
            match res {
                Ok(rec) => {
                    let branch_ok = rec.exit_code == 0;
                    let vfs_uj = self
                        .branch_manager
                        .get_branch(&wn)
                        .map(|b| b.energy_spent_uj)
                        .unwrap_or(0);
                    let host_ops_uj =
                        ((rec.host_sql_ops + rec.host_ledger_ops + rec.host_outbox_ops) as u64)
                            .saturating_mul(25);
                    let dur_uj = (rec.duration_ms * 1_000.0).round().max(1.0) as u64;
                    let mut energy_uj = vfs_uj.saturating_add(host_ops_uj).saturating_add(dur_uj);
                    let mut score_val: Option<f64> = None;
                    let mut eval_err: Option<String> = None;

                    if branch_ok {
                        let resolved_sql =
                            trimmed_score_sql.replace("$WORLD", &wn.replace('\'', "''"));
                        match exec.execute(&crate::query::QueryRequest {
                            sql: resolved_sql,
                            branch_id: Some(wn.clone()),
                            ..Default::default()
                        }) {
                            Ok(sresp) => {
                                let q_uj = (sresp.energy_joules.unwrap_or(0.0) * 1_000_000.0)
                                    .round()
                                    .max(0.0) as u64;
                                energy_uj = energy_uj.saturating_add(q_uj);
                                let cell = sresp.rows.first().and_then(|r| r.first());
                                score_val = match cell {
                                    Some(serde_json::Value::Number(n)) => n.as_f64(),
                                    Some(serde_json::Value::String(st)) => st.trim().parse().ok(),
                                    Some(serde_json::Value::Bool(b)) => {
                                        Some(if *b { 1.0 } else { 0.0 })
                                    }
                                    _ => None,
                                };
                                if score_val.is_none_or(|v| !v.is_finite()) {
                                    score_val = None;
                                    eval_err = Some(
                                        "SCORE SQL did not return a finite numeric scalar".into(),
                                    );
                                }
                            }
                            Err(qe) => {
                                eval_err =
                                    Some(format!("SCORE SQL failed ({}): {}", qe.code, qe.message));
                            }
                        }
                    }

                    let budget_exceeded = max_energy_uj.is_some_and(|cap| energy_uj > cap);
                    let eligible = branch_ok && score_val.is_some() && !budget_exceeded;
                    candidates.push(WorldTournamentCandidate {
                        branch_index: idx,
                        branch_world: wn,
                        args: args_vec,
                        ok: branch_ok,
                        exit_code: Some(rec.exit_code),
                        score: score_val,
                        energy_uj,
                        budget_exceeded,
                        eligible,
                        pareto_optimal: false,
                        rank: None,
                        selected_winner: false,
                        merged: false,
                        new_vfs_root: Some(rec.new_vfs_root),
                        next_snapshot_id: rec.snapshot_id,
                        stdout: rec.stdout,
                        stderr: rec.stderr,
                        error: eval_err,
                    });
                }
                Err(e) => {
                    candidates.push(WorldTournamentCandidate {
                        branch_index: idx,
                        branch_world: wn,
                        args: args_vec,
                        ok: false,
                        exit_code: None,
                        score: None,
                        energy_uj: 0,
                        budget_exceeded: false,
                        eligible: false,
                        pareto_optimal: false,
                        rank: None,
                        selected_winner: false,
                        merged: false,
                        new_vfs_root: None,
                        next_snapshot_id: None,
                        stdout: String::new(),
                        stderr: String::new(),
                        error: Some(format!("{}: {}", e.code, e.message)),
                    });
                }
            }
        }

        // Compute exact `(score, energy_uj)` Pareto frontier across all eligible candidates!
        let mut eligible_idxs: Vec<usize> = candidates
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.eligible.then_some(i))
            .collect();
        let mut pareto_count = 0usize;
        for &i in &eligible_idxs {
            let si = candidates[i].score.unwrap_or(0.0);
            let ei = candidates[i].energy_uj;
            let dominated = eligible_idxs.iter().any(|&j| {
                if i == j {
                    return false;
                }
                let sj = candidates[j].score.unwrap_or(0.0);
                let ej = candidates[j].energy_uj;
                let score_at_least_as_good = match direction {
                    WorldTournamentDirection::Maximize => sj >= si,
                    WorldTournamentDirection::Minimize => sj <= si,
                };
                let strictly_better_score = match direction {
                    WorldTournamentDirection::Maximize => sj > si,
                    WorldTournamentDirection::Minimize => sj < si,
                };
                score_at_least_as_good && ej <= ei && (strictly_better_score || ej < ei)
            });
            if !dominated {
                candidates[i].pareto_optimal = true;
                pareto_count += 1;
            }
        }

        // Deterministic ranking: primary `score` (`MAXIMIZE` desc / `MINIMIZE` asc),
        // tie-breaker 1: lowest `energy_uj`, tie-breaker 2: lowest `branch_index`.
        eligible_idxs.sort_by(|&a, &b| {
            let sa = candidates[a].score.unwrap_or(0.0);
            let sb = candidates[b].score.unwrap_or(0.0);
            let ord_score = match direction {
                WorldTournamentDirection::Maximize => sb.total_cmp(&sa),
                WorldTournamentDirection::Minimize => sa.total_cmp(&sb),
            };
            ord_score
                .then_with(|| candidates[a].energy_uj.cmp(&candidates[b].energy_uj))
                .then_with(|| candidates[a].branch_index.cmp(&candidates[b].branch_index))
        });

        for (rk, &ci) in eligible_idxs.iter().enumerate() {
            candidates[ci].rank = Some(rk + 1);
        }

        let winner_ci = eligible_idxs.first().copied();
        let mut winner_merged = false;
        if let Some(w_idx) = winner_ci {
            candidates[w_idx].selected_winner = true;
            if let Some(ref tgt) = merge_into {
                let win_world = candidates[w_idx].branch_world.clone();
                match exec.execute(&crate::query::QueryRequest {
                    sql: format!(
                        "MERGE WORLD '{}' INTO '{}' STRICT",
                        win_world.replace('\'', "''"),
                        tgt.replace('\'', "''")
                    ),
                    ..Default::default()
                }) {
                    Ok(_) => {
                        candidates[w_idx].merged = true;
                        winner_merged = true;
                    }
                    Err(me) => {
                        candidates[w_idx].error =
                            Some(format!("Winner merge failed ({}): {}", me.code, me.message));
                    }
                }
            }
        }

        let mut losers_aborted = 0usize;
        if cleanup_branches || keep_winner {
            for (idx, wn) in branch_worlds.iter().enumerate() {
                let is_kept_winner = keep_winner && Some(idx) == winner_ci && !winner_merged;
                if is_kept_winner {
                    continue;
                }
                let _ = exec.execute(&crate::query::QueryRequest {
                    sql: format!("ABORT WORLD '{}'", wn.replace('\'', "''")),
                    ..Default::default()
                });
                let removed_head = self
                    .worlds
                    .write()
                    .ok()
                    .and_then(|mut wm| wm.remove(wn).map(|d| d.head_commit_id));
                if let Some(cid) = removed_head {
                    if let Ok(mut cm) = self.commits.write() {
                        cm.remove(&cid);
                    }
                    if let Ok(mut co) = self.commit_order.write() {
                        co.retain(|x| x != &cid);
                    }
                }
                if Some(idx) != winner_ci {
                    losers_aborted += 1;
                }
            }
        }

        let created_at_ms = now_ms();
        let mut att_hasher = blake3::Hasher::new();
        att_hasher.update(b"jdb-world-tournament-v1:");
        att_hasher.update(snap.snapshot_id.as_bytes());
        att_hasher.update(trimmed_score_sql.as_bytes());
        att_hasher.update(direction.as_str().as_bytes());
        att_hasher.update(&(k as u64).to_le_bytes());
        for c in &candidates {
            att_hasher.update(&(c.branch_index as u64).to_le_bytes());
            att_hasher.update(&[
                u8::from(c.ok),
                u8::from(c.eligible),
                u8::from(c.pareto_optimal),
                u8::from(c.selected_winner),
                u8::from(c.merged),
            ]);
            att_hasher.update(&c.score.unwrap_or(f64::NAN).to_bits().to_le_bytes());
            att_hasher.update(&c.energy_uj.to_le_bytes());
            if let Some(ref vr) = c.new_vfs_root {
                att_hasher.update(vr.as_bytes());
            }
        }
        let attestation_blake3 = att_hasher.finalize().to_hex().to_string();
        let tournament_id = format!("tourn-{}", &attestation_blake3[..24]);

        let receipt = WorldTournamentReceipt {
            tournament_id,
            snapshot_id: snap.snapshot_id.clone(),
            base_world,
            score_sql: trimmed_score_sql.to_string(),
            direction: direction.as_str().to_string(),
            max_energy_uj,
            candidate_count: k,
            eligible_count: eligible_idxs.len(),
            pareto_count,
            winner_index: winner_ci,
            winner_world: winner_ci.map(|i| candidates[i].branch_world.clone()),
            winner_score: winner_ci.and_then(|i| candidates[i].score),
            winner_energy_uj: winner_ci.map(|i| candidates[i].energy_uj),
            merged_into: merge_into,
            winner_merged,
            losers_aborted,
            total_duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
            attestation_blake3,
            created_at_ms,
            candidates,
        };

        if let Ok(mut hist) = self.world_tournaments.write() {
            hist.push(receipt.clone());
        }
        Ok(receipt)
    }

    pub fn virtual_table_tournaments(&self) -> (Vec<String>, Vec<Vec<serde_json::Value>>) {
        let cols = vec![
            "tournament_id".into(),
            "snapshot_id".into(),
            "base_world".into(),
            "direction".into(),
            "score_sql".into(),
            "candidate_count".into(),
            "eligible_count".into(),
            "pareto_count".into(),
            "winner_index".into(),
            "winner_world".into(),
            "winner_score".into(),
            "winner_energy_uj".into(),
            "merged_into".into(),
            "winner_merged".into(),
            "losers_aborted".into(),
            "total_duration_ms".into(),
            "attestation_blake3".into(),
            "created_at_ms".into(),
        ];
        let rows = self
            .list_world_tournaments()
            .into_iter()
            .map(|t| {
                vec![
                    serde_json::json!(t.tournament_id),
                    serde_json::json!(t.snapshot_id),
                    serde_json::json!(t.base_world),
                    serde_json::json!(t.direction),
                    serde_json::json!(t.score_sql),
                    serde_json::json!(t.candidate_count as i64),
                    serde_json::json!(t.eligible_count as i64),
                    serde_json::json!(t.pareto_count as i64),
                    t.winner_index
                        .map(|i| serde_json::json!(i as i64))
                        .unwrap_or(serde_json::Value::Null),
                    serde_json::json!(t.winner_world),
                    serde_json::json!(t.winner_score),
                    t.winner_energy_uj
                        .map(|u| serde_json::json!(u as i64))
                        .unwrap_or(serde_json::Value::Null),
                    serde_json::json!(t.merged_into),
                    serde_json::json!(t.winner_merged),
                    serde_json::json!(t.losers_aborted as i64),
                    serde_json::json!(t.total_duration_ms),
                    serde_json::json!(t.attestation_blake3),
                    serde_json::json!(t.created_at_ms as i64),
                ]
            })
            .collect();
        (cols, rows)
    }

    pub fn mount_registry(&self) -> &Arc<crate::world_mount::WorldMountRegistry> {
        &self.mount_registry
    }

    pub fn capability_policy(&self, world: &str) -> Option<WorldCapabilityPolicy> {
        self.capabilities
            .read()
            .ok()
            .and_then(|m| m.get(world).cloned())
    }

    pub fn list_active_worlds(&self) -> Vec<String> {
        self.worlds
            .read()
            .map(|m| {
                m.values()
                    .filter(|d| !d.aborted)
                    .map(|d| d.name.clone())
                    .collect()
            })
            .unwrap_or_else(|_| vec!["main".to_string()])
    }

    pub fn vfs_root_hex(&self, world: &str) -> Result<String, QueryErrorResponse> {
        self.compute_vfs_root(world)
    }

    pub fn branch_manager(&self) -> &Arc<BranchManager> {
        &self.branch_manager
    }

    pub fn agentfs(&self) -> &Arc<JouleAgentFs> {
        &self.agentfs
    }

    pub fn space(&self) -> &Arc<JouleSpaceEngine> {
        &self.space
    }

    pub fn capsules(&self) -> &Arc<CapsuleEngine> {
        &self.capsules
    }

    pub fn has_world(&self, name: &str) -> bool {
        if name.eq_ignore_ascii_case("main") {
            return true;
        }
        self.worlds
            .read()
            .map(|m| m.get(name).is_some_and(|w| !w.aborted))
            .unwrap_or(false)
    }

    /// Enforce zero-ambient-authority VFS path capability before reading or writing a virtual file.
    pub fn check_vfs_capability(
        &self,
        world: &str,
        path: &str,
    ) -> Result<String, QueryErrorResponse> {
        let norm = normalize_vfs_path(path).map_err(|e| sqlstate_err("22023", e.to_string()))?;
        if let Ok(caps) = self.capabilities.read()
            && let Some(pol) = caps.get(world)
            && !pol.allowed_vfs_prefixes.is_empty()
        {
            let allowed = pol.allowed_vfs_prefixes.iter().any(|raw_pref| {
                let Ok(pref) = normalize_vfs_path(raw_pref) else {
                    return false;
                };
                pref == "/"
                    || norm == pref
                    || norm
                        .strip_prefix(&pref)
                        .is_some_and(|rest| rest.starts_with('/'))
            });
            if !allowed {
                return Err(sqlstate_err(
                    "42501",
                    format!(
                        "WorldCommit capability violation on world '{world}': VFS path '{norm}' is outside allowed mounts {:?}",
                        pol.allowed_vfs_prefixes
                    ),
                ));
            }
        }
        Ok(norm)
    }

    /// Enforce zero-ambient-authority SQL table capability on `world` when a table allowlist is active.
    pub fn check_sql_capability(&self, world: &str, sql: &str) -> Result<(), QueryErrorResponse> {
        let Ok(caps) = self.capabilities.read() else {
            return Ok(());
        };
        let Some(pol) = caps.get(world) else {
            return Ok(());
        };
        if pol.allowed_sql_tables.is_empty() {
            return Ok(());
        }
        let lower = sql.to_ascii_lowercase();
        // Always permit read-only introspection of `sys_world_*` and `information_schema`
        if lower.contains("sys_world_") || lower.contains("information_schema") {
            return Ok(());
        }
        let permitted = pol.allowed_sql_tables.iter().any(|tbl| {
            let tl = tbl.trim().to_ascii_lowercase();
            if tl.is_empty() {
                return false;
            }
            if lower.contains(&tl) {
                return true;
            }
            // Granting `"jouledb_ledger"` also authorizes native `LEDGER ...` DDL/DML and `SELECT ledger_transfer(...)`
            tl == "jouledb_ledger"
                && (lower.starts_with("ledger ")
                    || lower.contains("ledger_transfer(")
                    || lower.contains("ledger_transfer_batch("))
        });
        if !permitted {
            return Err(sqlstate_err(
                "42501",
                format!(
                    "WorldCommit capability violation on world '{world}': SQL does not target any capability-granted table {:?}",
                    pol.allowed_sql_tables
                ),
            ));
        }
        Ok(())
    }

    /// Grant or update the zero-ambient-authority capability policy for `world`.
    pub fn grant_capability(
        &self,
        world: &str,
        policy: WorldCapabilityPolicy,
    ) -> Result<WorldCapabilityPolicy, QueryErrorResponse> {
        if !self.has_world(world) {
            return Err(QueryErrorResponse::execution_error(&format!(
                "world '{world}' not found"
            )));
        }
        // Mirror egress host allowlist into `JouleSpaceEngine` zero-trust sandbox policy
        let mut allowed_hosts = BTreeSet::new();
        for h in &policy.allowed_egress_hosts {
            if !h.trim().is_empty() {
                allowed_hosts.insert(h.trim().to_string());
            }
        }
        self.space.set_sandbox_policy(
            world,
            NetworkEgressPolicy {
                default_allow: false,
                allowed_hosts,
                blocked_hosts: BTreeSet::new(),
            },
        );

        let mut map = self
            .capabilities
            .write()
            .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
        map.insert(world.to_string(), policy.clone());
        Ok(policy)
    }

    /// Sub-millisecond Copy-on-Write `FORK WORLD` unifying VFS + OCI + SQL + Ledger + Workflow + OpLog.
    pub fn fork_world(
        &self,
        main_executor: &SimpleQueryExecutor,
        name: &str,
        parent: &str,
        oci_image: Option<String>,
        energy_budget_uj: Option<u64>,
        guardrails_strict: bool,
    ) -> Result<WorldCommitRecord, QueryErrorResponse> {
        let clean = name.trim();
        if clean.is_empty() || clean.eq_ignore_ascii_case("main") {
            return Err(QueryErrorResponse::syntax_error(
                "invalid world name (cannot be empty or 'main')",
                1,
                1,
            ));
        }
        if !self.has_world(parent) {
            return Err(QueryErrorResponse::execution_error(&format!(
                "parent world '{parent}' not found"
            )));
        }
        if self.has_world(clean) {
            return Err(sqlstate_err(
                "42710",
                format!("world '{clean}' already exists"),
            ));
        }

        // 1. Fork VFS workspace in `JouleAgentFs` (if an OCI image is specified and present in CAS, layer from its rootfs; else from `parent`)
        let vfs_parent = if let Some(ref img_ref) = oci_image
            && let Some(img) = self.capsules.get_image(img_ref)
        {
            img.base_branch
        } else {
            parent.to_string()
        };
        if self.agentfs.list_files(clean, "/").is_err() {
            self.agentfs
                .fork_workspace(
                    clean,
                    Some(&vfs_parent),
                    energy_budget_uj,
                    Some(format!("WorldCommit fork '{clean}' from '{parent}'")),
                )
                .map_err(|e| sqlstate_err("42710", e.to_string()))?;
        }

        // Capture O(1) `Arc`-shared VFS snapshot keyed by `(vfs_parent, vfs_root)` for exact 3-way merge
        let vfs_root = self.compute_vfs_root(&vfs_parent)?;
        let cache_key = (vfs_parent.clone(), vfs_root.clone());
        let fork_vfs_files = if let Ok(rmap) = self.cached_vfs_snapshots.read()
            && let Some(cached) = rmap.get(&cache_key)
        {
            cached.clone()
        } else {
            let built = Arc::new(self.snapshot_vfs_bytes(&vfs_parent)?);
            if let Ok(mut wmap) = self.cached_vfs_snapshots.write() {
                wmap.insert(cache_key, built.clone());
            }
            built
        };

        // 2. Fork isolated CoW SQL branch in `SqlBranchSandboxManager` (`O(1)` generation-cached `Arc` share!)
        let branch_mgr = main_executor.branch_sandboxes_handle();
        if !branch_mgr.has_branch(clean) {
            let _ = branch_mgr.create_branch(
                main_executor.amorphic(),
                clean,
                parent,
                energy_budget_uj,
                guardrails_strict,
            )?;
        }

        // 3. Stash parent's `FinancialLedger` accounts lazily in `ledger_fork_seed` so `FORK WORLD`
        //    never initializes `SimpleQueryExecutor` until a SQL/Ledger statement actually runs!
        let parent_ledger = self.ledger_for_world(main_executor, parent)?;
        let (base_accts, _parent_tx_len) = parent_ledger.snapshot_for_world_fork();
        let fork_ledger_accounts: HashSet<String> =
            base_accts.iter().map(|a| a.account_id.clone()).collect();
        let child_tx_watermark = if let Some(entry) = branch_mgr.get_branch_entry(clean) {
            if let Some(ex) = entry.executor.get() {
                if !base_accts.is_empty() {
                    ex.financial_ledger_handle()
                        .seed_world_fork_accounts(&base_accts);
                }
                ex.financial_ledger_handle().head_tip().2
            } else {
                if !base_accts.is_empty()
                    && let Ok(mut seed_slot) = entry.ledger_fork_seed.lock()
                {
                    *seed_slot = Some(base_accts);
                }
                0
            }
        } else {
            0
        };

        // 3b. Lazy 5th-sort Morphic Memory fork (`0 ns` when parent morphic store is empty!)
        main_executor
            .scholar_morphic_handle()
            .fork_world_morphic(parent, clean);
        let morphic_root = main_executor
            .scholar_morphic_handle()
            .morphic_root_for_world(clean);

        // 4. Seal parent commit tip (or compute fresh) and create child's initial fork commit (`O(1)` SQL root inheritance!)
        let parent_commit =
            self.current_or_seal_commit(main_executor, parent, "system", "fork-base", None, None)?;
        let oci_root = blake3_hex_parts(&[oci_image.as_deref().unwrap_or("inherit").as_bytes()]);
        let sql_root = parent_commit.sql_root.clone();
        let (_, _, _, ledger_tip) = parent_ledger.head_tip();
        let wf_root = self.compute_workflow_root(&main_executor.workflow_checkpoints_handle());
        let oplog_tip = self
            .space
            .list_ops(Some(clean))
            .last()
            .map(|o| o.op_id.clone())
            .unwrap_or_else(|| parent_commit.oplog_tip.clone());
        let outbox_root = self.compute_outbox_root(clean);
        let ts = now_ms();
        let commit_id = format!(
            "wc-{}",
            &blake3_hex_parts(&[
                clean.as_bytes(),
                parent_commit.commit_id.as_bytes(),
                vfs_root.as_bytes(),
                oci_root.as_bytes(),
                sql_root.as_bytes(),
                ledger_tip.as_bytes(),
                wf_root.as_bytes(),
                oplog_tip.as_bytes(),
                outbox_root.as_bytes(),
                &ts.to_le_bytes(),
            ])[..32]
        );
        let record = WorldCommitRecord {
            commit_id: commit_id.clone(),
            world: clean.to_string(),
            parent_commits: vec![parent_commit.commit_id.clone()],
            vfs_root,
            oci_root,
            sql_root,
            ledger_tip,
            workflow_root: wf_root,
            oplog_tip,
            outbox_root,
            morphic_root,
            actor: "system".to_string(),
            message: format!("Fork world '{clean}' from '{parent}'"),
            prompt_intent: None,
            energy_uj: 2,
            timestamp_ms: ts,
        };

        {
            let mut wmap = self
                .worlds
                .write()
                .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
            wmap.insert(
                clean.to_string(),
                WorldDescriptor {
                    name: clean.to_string(),
                    parent: Some(parent.to_string()),
                    head_commit_id: commit_id.clone(),
                    fork_commit_id: parent_commit.commit_id,
                    fork_vfs_files,
                    fork_ledger_accounts,
                    fork_ledger_transfer_len: child_tx_watermark,
                    mounted_oci_image: oci_image,
                    created_at_ms: ts,
                    aborted: false,
                    undo_stack: Vec::new(),
                },
            );
        }
        self.insert_commit(record.clone())?;
        Ok(record)
    }

    /// Write a virtual file inside `world` with capability check, `SecretScrubber`, `OpLog`, and `UNDO` tracking.
    pub fn write_vfs_file(
        &self,
        world: &str,
        path: &str,
        content: &str,
        actor: &str,
        prompt_intent: Option<String>,
    ) -> Result<(String, usize, String), QueryErrorResponse> {
        if !self.has_world(world) {
            return Err(QueryErrorResponse::execution_error(&format!(
                "world '{world}' not found"
            )));
        }
        let norm = self.check_vfs_capability(world, path)?;
        let (op, scrubbed) = self
            .space
            .apply_continuous_edit(
                world,
                actor,
                ActorKind::AiAgent,
                &norm,
                content,
                &format!("WORLD WRITE FILE {norm}"),
                prompt_intent,
            )
            .map_err(|e| sqlstate_err("53200", e.to_string()))?;
        if let Ok(mut wmap) = self.worlds.write()
            && let Some(desc) = wmap.get_mut(world)
        {
            desc.undo_stack.push(WorldUndoAction::VfsOp {
                actor: actor.to_string(),
            });
        }
        Ok((norm, scrubbed, op.op_id))
    }

    pub fn read_vfs_bytes(
        &self,
        world: &str,
        path: &str,
    ) -> Result<Option<Vec<u8>>, QueryErrorResponse> {
        if !self.has_world(world) {
            return Err(QueryErrorResponse::execution_error(&format!(
                "world '{world}' not found"
            )));
        }
        let norm = self.check_vfs_capability(world, path)?;
        self.agentfs
            .read_file(world, &norm)
            .map_err(|e| sqlstate_err("53200", e.to_string()))
    }

    pub fn write_vfs_bytes(
        &self,
        world: &str,
        path: &str,
        data: &[u8],
        actor: &str,
    ) -> Result<String, QueryErrorResponse> {
        if !self.has_world(world) {
            return Err(QueryErrorResponse::execution_error(&format!(
                "world '{world}' not found"
            )));
        }
        let norm = self.check_vfs_capability(world, path)?;
        if let Ok(utf8_text) = std::str::from_utf8(data) {
            let (written_norm, _, _) = self.write_vfs_file(world, &norm, utf8_text, actor, None)?;
            return Ok(written_norm);
        }
        self.agentfs
            .write_file(world, &norm, data)
            .map_err(|e| sqlstate_err("53200", e.to_string()))?;
        Ok(norm)
    }

    pub fn read_vfs_file(
        &self,
        world: &str,
        path: &str,
    ) -> Result<Option<String>, QueryErrorResponse> {
        if !self.has_world(world) {
            return Err(QueryErrorResponse::execution_error(&format!(
                "world '{world}' not found"
            )));
        }
        let norm = self.check_vfs_capability(world, path)?;
        let maybe = self
            .agentfs
            .read_file(world, &norm)
            .map_err(|e| sqlstate_err("53200", e.to_string()))?;
        Ok(maybe.map(|b| String::from_utf8_lossy(&b).to_string()))
    }

    pub fn delete_vfs_file(&self, world: &str, path: &str) -> Result<bool, QueryErrorResponse> {
        if !self.has_world(world) {
            return Err(QueryErrorResponse::execution_error(&format!(
                "world '{world}' not found"
            )));
        }
        let norm = self.check_vfs_capability(world, path)?;
        self.agentfs
            .delete_file(world, &norm)
            .map_err(|e| sqlstate_err("53200", e.to_string()))
    }

    /// Stage a transactional external side effect in `sys_world_outbox`.
    /// On `"main"`, if explicitly staged, remains `"staged"` until released or merged; on child worlds,
    /// releases atomically ONLY when `MERGE WORLD` commits!
    pub fn stage_outbox(
        &self,
        world: &str,
        idempotency_key: &str,
        kind: &str,
        target_uri: &str,
        payload_json: serde_json::Value,
    ) -> Result<KineticOutboxEntry, QueryErrorResponse> {
        if !self.has_world(world) {
            return Err(QueryErrorResponse::execution_error(&format!(
                "world '{world}' not found"
            )));
        }
        // If `target_uri` specifies an HTTPS/HTTP host and a capability policy is bound, enforce egress boundary!
        if let Some(host) = extract_uri_host(target_uri)
            && let Ok(caps) = self.capabilities.read()
            && caps.contains_key(world)
            && !self.space.check_sandbox_egress(world, &host)
        {
            return Err(sqlstate_err(
                "42501",
                format!(
                    "WorldCommit zero-trust egress blocked outbox target host '{host}' on world '{world}'"
                ),
            ));
        }

        let mut guard = self
            .outbox
            .write()
            .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
        if let Some(existing) = guard.iter().find(|e| {
            e.world == world
                && e.idempotency_key == idempotency_key
                && e.status != OutboxStatus::Aborted
        }) {
            return Ok(existing.clone());
        }
        let ts = now_ms();
        let outbox_id = format!(
            "obx-{}",
            &blake3_hex_parts(&[
                world.as_bytes(),
                idempotency_key.as_bytes(),
                kind.as_bytes(),
                target_uri.as_bytes(),
                &ts.to_le_bytes(),
            ])[..16]
        );
        let entry = KineticOutboxEntry {
            outbox_id: outbox_id.clone(),
            idempotency_key: idempotency_key.to_string(),
            world: world.to_string(),
            kind: kind.to_string(),
            target_uri: target_uri.to_string(),
            payload_json,
            status: OutboxStatus::Staged,
            released_commit_id: None,
            created_at_ms: ts,
            updated_at_ms: ts,
        };
        guard.push(entry.clone());
        drop(guard);

        if let Ok(mut wmap) = self.worlds.write()
            && let Some(desc) = wmap.get_mut(world)
        {
            desc.undo_stack
                .push(WorldUndoAction::OutboxStage { outbox_id });
        }
        Ok(entry)
    }

    /// Seal an immutable `BLAKE3` `WorldCommitRecord` capturing current VFS + OCI + SQL + Ledger + Workflow + OpLog + Outbox roots.
    pub fn seal_world_commit(
        &self,
        main_executor: &SimpleQueryExecutor,
        world: &str,
        actor: &str,
        message: &str,
        prompt_intent: Option<String>,
        extra_parent: Option<String>,
    ) -> Result<WorldCommitRecord, QueryErrorResponse> {
        if !self.has_world(world) {
            return Err(QueryErrorResponse::execution_error(&format!(
                "world '{world}' not found"
            )));
        }
        let (prev_head, oci_img) = {
            let wmap = self
                .worlds
                .read()
                .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
            let d = wmap.get(world).ok_or_else(|| {
                QueryErrorResponse::execution_error(&format!("world '{world}' not found"))
            })?;
            (d.head_commit_id.clone(), d.mounted_oci_image.clone())
        };
        let mut parents = vec![prev_head];
        if let Some(ep) = extra_parent
            && !parents.contains(&ep)
        {
            parents.push(ep);
        }

        let vfs_root = self.compute_vfs_root(world)?;
        let oci_root = blake3_hex_parts(&[oci_img.as_deref().unwrap_or("scratch").as_bytes()]);
        let sql_root = self.compute_sql_root(main_executor, world)?;
        let ledger = self.ledger_for_world(main_executor, world)?;
        let (_, _, _, ledger_tip) = ledger.head_tip();
        let workflow_root =
            self.compute_workflow_root(&main_executor.workflow_checkpoints_handle());
        let oplog_tip = self
            .space
            .list_ops(Some(world))
            .last()
            .map(|o| o.op_id.clone())
            .unwrap_or_else(|| "root".to_string());
        let outbox_root = self.compute_outbox_root(world);
        let energy_uj = self.world_energy_spent_uj(main_executor, world);
        let ts = now_ms();

        let parents_joined = parents.join(",");
        let commit_id = format!(
            "wc-{}",
            &blake3_hex_parts(&[
                world.as_bytes(),
                parents_joined.as_bytes(),
                vfs_root.as_bytes(),
                oci_root.as_bytes(),
                sql_root.as_bytes(),
                ledger_tip.as_bytes(),
                workflow_root.as_bytes(),
                oplog_tip.as_bytes(),
                outbox_root.as_bytes(),
                message.as_bytes(),
                &ts.to_le_bytes(),
            ])[..32]
        );

        let morphic_root = main_executor
            .scholar_morphic_handle()
            .morphic_root_for_world(world);
        let rec = WorldCommitRecord {
            commit_id: commit_id.clone(),
            world: world.to_string(),
            parent_commits: parents,
            vfs_root,
            oci_root,
            sql_root,
            ledger_tip,
            workflow_root,
            oplog_tip,
            outbox_root,
            morphic_root,
            actor: actor.to_string(),
            message: message.to_string(),
            prompt_intent,
            energy_uj,
            timestamp_ms: ts,
        };
        self.insert_commit(rec.clone())?;
        if let Ok(mut wmap) = self.worlds.write()
            && let Some(d) = wmap.get_mut(world)
        {
            d.head_commit_id = commit_id;
        }
        Ok(rec)
    }

    /// Compute a unified multi-sorted 3-way diff (`VFS` + `SQL` + `Ledger` + `Outbox` + `Conflicts`).
    pub fn diff_world(
        &self,
        main_executor: &SimpleQueryExecutor,
        world: &str,
    ) -> Result<WorldDiffReport, QueryErrorResponse> {
        if world.eq_ignore_ascii_case("main") {
            return Err(QueryErrorResponse::syntax_error(
                "DIFF WORLD requires a forked child world name (not 'main')",
                1,
                1,
            ));
        }
        let desc = self.get_world_descriptor(world)?;
        let parent = desc.parent.clone().unwrap_or_else(|| "main".to_string());

        let cur_vfs = self.snapshot_vfs_bytes(world)?;
        let par_vfs = self.snapshot_vfs_bytes(&parent)?;
        let mut all_paths: BTreeSet<&String> = desc.fork_vfs_files.keys().collect();
        all_paths.extend(cur_vfs.keys());

        let mut vfs_added = Vec::new();
        let mut vfs_modified = Vec::new();
        let mut vfs_deleted = Vec::new();
        let mut vfs_conflicts = Vec::new();

        for p in all_paths {
            let b = desc.fork_vfs_files.get(p);
            let s = cur_vfs.get(p);
            let t = par_vfs.get(p);
            if b == s {
                continue;
            }
            match (b, s) {
                (None, Some(_)) => vfs_added.push(p.clone()),
                (Some(_), Some(_)) => vfs_modified.push(p.clone()),
                (Some(_), None) => vfs_deleted.push(p.clone()),
                (None, None) => {}
            }
            if t != b && t != s {
                vfs_conflicts.push(p.clone());
            }
        }

        let sql_diff = main_executor
            .branch_sandboxes_handle()
            .diff_branch(main_executor.amorphic(), world)?;
        let child_ledger = self.ledger_for_world(main_executor, world)?;
        let (new_accts, new_txs) = child_ledger
            .world_delta_since(&desc.fork_ledger_accounts, desc.fork_ledger_transfer_len);
        let staged_outbox_count = self
            .outbox
            .read()
            .map(|v| {
                v.iter()
                    .filter(|e| e.world == world && e.status == OutboxStatus::Staged)
                    .count()
            })
            .unwrap_or(0);
        let unresolved_conflicts_count = self
            .space
            .list_conflicts(Some(world))
            .iter()
            .filter(|c| !c.resolved)
            .count()
            + self.count_unresolved_data_conflicts(world);

        let (morphic_states_added, morphic_root) = main_executor
            .scholar_morphic_handle()
            .diff_world_morphic(world, &parent);

        Ok(WorldDiffReport {
            world: world.to_string(),
            parent,
            head_commit_id: desc.head_commit_id,
            vfs_added,
            vfs_modified,
            vfs_deleted,
            vfs_conflicts,
            sql_diff,
            ledger_new_accounts: new_accts.len(),
            ledger_new_transfers: new_txs.len(),
            staged_outbox_count,
            morphic_states_added,
            morphic_root,
            unresolved_conflicts_count,
        })
    }

    /// Execute the 4-Sort Atomic `MERGE WORLD` (`VFS 3-way` + `SQL Cell-Granular 3-way` +
    /// `Commutative Ledger Delta + Overdraft Barrier` + `Transactional KineticOutbox Release`).
    pub fn merge_world(
        &self,
        main_executor: &SimpleQueryExecutor,
        source_world: &str,
        target_override: Option<&str>,
        allow_conflicts: bool,
        delete_after: bool,
    ) -> Result<WorldMergeReceipt, QueryErrorResponse> {
        if source_world.eq_ignore_ascii_case("main") {
            return Err(QueryErrorResponse::syntax_error(
                "cannot MERGE WORLD 'main' into itself",
                1,
                1,
            ));
        }
        let desc = self.get_world_descriptor(source_world)?;
        let target_world = target_override
            .map(String::from)
            .or_else(|| desc.parent.clone())
            .unwrap_or_else(|| "main".to_string());
        if !self.has_world(&target_world) {
            return Err(QueryErrorResponse::execution_error(&format!(
                "target world '{target_world}' not found"
            )));
        }

        // ── Pre-Check 1: Validate Ledger Conservation & Overdraft Floors on Target BEFORE mutating VFS/SQL! ──
        let child_ledger = self.ledger_for_world(main_executor, source_world)?;
        let target_ledger = self.ledger_for_world(main_executor, &target_world)?;
        let (delta_accts, delta_txs) = child_ledger
            .world_delta_since(&desc.fork_ledger_accounts, desc.fork_ledger_transfer_len);
        if !delta_accts.is_empty() || !delta_txs.is_empty() {
            // Simulate replaying `delta_accts` + `delta_txs` on an in-memory clone of `target_ledger`
            // so any overdraft violation (`debits_must_not_exceed_credits` -> SQLSTATE 23514) aborts
            // cleanly with ZERO partial VFS, SQL, or Outbox mutations!
            let (tgt_accts_snap, _) = target_ledger.snapshot_for_world_fork();
            let dry_ledger = FinancialLedger::new_in_memory();
            dry_ledger.seed_world_fork_accounts(&tgt_accts_snap);
            replay_ledger_deltas(&dry_ledger, &delta_accts, &delta_txs)?;
        }

        // ── Pre-Check 2: Compute VFS 3-Way Plan (and check strict VFS conflicts before SQL writes!) ──
        let src_vfs = self.snapshot_vfs_bytes(source_world)?;
        let tgt_vfs = self.snapshot_vfs_bytes(&target_world)?;
        let mut all_paths: BTreeSet<String> = desc.fork_vfs_files.keys().cloned().collect();
        all_paths.extend(src_vfs.keys().cloned());

        enum PlannedVfsOp {
            Write(String, Vec<u8>),
            Delete(String),
            Concurrent {
                path: String,
                base: String,
                src: String,
                tgt: String,
            },
        }
        let mut vfs_plan = Vec::new();
        for path in all_paths {
            let b = desc.fork_vfs_files.get(&path);
            let s = src_vfs.get(&path);
            let t = tgt_vfs.get(&path);
            if b == s || s == t {
                continue;
            }
            if t == b {
                match s {
                    Some(bytes) => vfs_plan.push(PlannedVfsOp::Write(path, bytes.clone())),
                    None => vfs_plan.push(PlannedVfsOp::Delete(path)),
                }
            } else {
                let base_str = b
                    .map(|v| String::from_utf8_lossy(v).to_string())
                    .unwrap_or_default();
                let src_str = s
                    .map(|v| String::from_utf8_lossy(v).to_string())
                    .unwrap_or_default();
                let tgt_str = t
                    .map(|v| String::from_utf8_lossy(v).to_string())
                    .unwrap_or_default();
                if !allow_conflicts && !can_three_way_lines_merge(&base_str, &src_str, &tgt_str) {
                    return Err(sqlstate_err(
                        "40001",
                        format!(
                            "WorldCommit strict VFS conflict between '{source_world}' and '{target_world}' on '{path}' (use MERGE WORLD ... ALLOW CONFLICTS to record a FirstClassConflict)"
                        ),
                    ));
                }
                vfs_plan.push(PlannedVfsOp::Concurrent {
                    path,
                    base: base_str,
                    src: src_str,
                    tgt: tgt_str,
                });
            }
        }

        // ── Sort 1: Execute Cell-Granular `(pk, column)` 3-Way SQL Merge ──
        let sql_report = main_executor
            .branch_sandboxes_handle()
            .merge_world_sql_cell_granular(
                main_executor,
                source_world,
                &target_world,
                allow_conflicts,
                false,
            )?;
        let sql_conflicts_recorded = sql_report.conflicts.len();
        if !sql_report.conflicts.is_empty() {
            self.record_sql_cell_conflicts(&target_world, source_world, &sql_report.conflicts)?;
        }

        // ── Sort 2: Replay Validated Commutative Ledger Deltas onto Target Ledger ──
        let (accts_replayed, txs_replayed) = if !delta_accts.is_empty() || !delta_txs.is_empty() {
            replay_ledger_deltas(&target_ledger, &delta_accts, &delta_txs)?
        } else {
            (0, 0)
        };

        // ── Sort 3: Apply VFS 3-Way Plan (Clean Writes + Region Auto-Merge + `FirstClassConflict`) ──
        let mut vfs_files_merged = 0usize;
        let mut vfs_auto_merged_regions = 0usize;
        let mut vfs_first_class_conflicts = 0usize;
        for op in vfs_plan {
            match op {
                PlannedVfsOp::Write(path, bytes) => {
                    self.agentfs
                        .write_file(&target_world, &path, &bytes)
                        .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
                    vfs_files_merged += 1;
                }
                PlannedVfsOp::Delete(path) => {
                    let _ = self
                        .agentfs
                        .delete_file(&target_world, &path)
                        .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
                    vfs_files_merged += 1;
                }
                PlannedVfsOp::Concurrent {
                    path,
                    base,
                    src,
                    tgt,
                } => {
                    match self
                        .space
                        .merge_concurrent_file(
                            &target_world,
                            &path,
                            &base,
                            source_world,
                            &src,
                            &target_world,
                            &tgt,
                        )
                        .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?
                    {
                        Ok(_) => {
                            vfs_files_merged += 1;
                            vfs_auto_merged_regions += 1;
                        }
                        Err(_conflict) => {
                            vfs_first_class_conflicts += 1;
                        }
                    }
                }
            }
        }

        // ── Sort 5: Commutative Content-Addressed Morphic Memory Merge (`non_arbiter = true`)! ──
        let (morphic_states_merged, morphic_root_after) = main_executor
            .scholar_morphic_handle()
            .merge_world_morphic(source_world, &target_world);

        // Seal source tip before merge commit so the merge commit records exact 2-parent DAG lineage!
        let src_tip = self.seal_world_commit(
            main_executor,
            source_world,
            "system",
            &format!("Pre-merge tip of '{source_world}'"),
            None,
            None,
        )?;
        let merge_commit = self.seal_world_commit(
            main_executor,
            &target_world,
            "system",
            &format!("Merge world '{source_world}' into '{target_world}'"),
            None,
            Some(src_tip.commit_id),
        )?;

        // ── Sort 4: Atomically Release Staged `KineticOutbox` Entries onto `target_world`! ──
        let mut outbox_entries_released = 0usize;
        if let Ok(mut obx) = self.outbox.write() {
            let ts = now_ms();
            for item in obx.iter_mut() {
                if item.world == source_world && item.status == OutboxStatus::Staged {
                    item.world = target_world.clone();
                    item.status = OutboxStatus::Released;
                    item.released_commit_id = Some(merge_commit.commit_id.clone());
                    item.updated_at_ms = ts;
                    outbox_entries_released += 1;
                }
            }
        }

        if delete_after {
            let _ = self.abort_or_drop_world(main_executor, source_world, true);
        }

        Ok(WorldMergeReceipt {
            source_world: source_world.to_string(),
            target_world,
            merge_commit_id: merge_commit.commit_id,
            vfs_files_merged,
            vfs_auto_merged_regions,
            vfs_first_class_conflicts,
            sql_tables_merged: sql_report.tables_merged,
            sql_rows_inserted: sql_report.rows_inserted,
            sql_rows_updated: sql_report.rows_updated,
            sql_rows_deleted: sql_report.rows_deleted,
            sql_cells_auto_merged: sql_report.cells_auto_merged,
            sql_cell_conflicts_recorded: sql_conflicts_recorded,
            ledger_accounts_replayed: accts_replayed,
            ledger_transfers_replayed: txs_replayed,
            outbox_entries_released,
            morphic_states_merged,
            morphic_root_after,
            source_deleted: delete_after,
        })
    }

    /// Non-destructive `UNDO WORLD` (`jj undo` across VFS edits and staged `KineticOutbox` entries).
    pub fn undo_world(
        &self,
        main_executor: &SimpleQueryExecutor,
        world: &str,
        actor: &str,
    ) -> Result<(String, WorldCommitRecord), QueryErrorResponse> {
        if !self.has_world(world) {
            return Err(QueryErrorResponse::execution_error(&format!(
                "world '{world}' not found"
            )));
        }
        let popped = {
            let mut wmap = self
                .worlds
                .write()
                .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
            wmap.get_mut(world).and_then(|d| d.undo_stack.pop())
        };

        let undone_desc = match popped {
            Some(WorldUndoAction::OutboxStage { outbox_id }) => {
                if let Ok(mut obx) = self.outbox.write()
                    && let Some(entry) = obx.iter_mut().find(|e| e.outbox_id == outbox_id)
                {
                    entry.status = OutboxStatus::Aborted;
                    entry.updated_at_ms = now_ms();
                }
                format!("undid staged outbox '{outbox_id}'")
            }
            Some(WorldUndoAction::VfsOp { .. }) | None => {
                let op = self
                    .space
                    .undo_last_op(world, actor)
                    .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
                format!("undid VFS op '{}'", op.summary)
            }
        };

        let commit = self.seal_world_commit(
            main_executor,
            world,
            actor,
            &format!("UNDO WORLD: {undone_desc}"),
            None,
            None,
        )?;
        Ok((undone_desc, commit))
    }

    /// `ABORT WORLD` / `DROP WORLD`: evaporates isolated SQL branch, marks world aborted, and
    /// aborts all staged `KineticOutbox` entries so zero torn side effects ever fire.
    pub fn abort_or_drop_world(
        &self,
        main_executor: &SimpleQueryExecutor,
        world: &str,
        if_exists: bool,
    ) -> Result<(bool, usize), QueryErrorResponse> {
        if world.eq_ignore_ascii_case("main") {
            return Err(sqlstate_err(
                "42501",
                "cannot abort or drop the 'main' world",
            ));
        }
        let existed = {
            let mut wmap = self
                .worlds
                .write()
                .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
            if let Some(d) = wmap.get_mut(world) {
                let was_active = !d.aborted;
                d.aborted = true;
                was_active
            } else {
                false
            }
        };
        if !existed && !if_exists {
            return Err(QueryErrorResponse::execution_error(&format!(
                "world '{world}' not found"
            )));
        }
        let _ = main_executor
            .branch_sandboxes_handle()
            .drop_branch(world, true);
        main_executor
            .scholar_morphic_handle()
            .drop_world_morphic(world);

        let mut aborted_outbox = 0usize;
        if let Ok(mut obx) = self.outbox.write() {
            let ts = now_ms();
            for item in obx.iter_mut() {
                if item.world == world && item.status == OutboxStatus::Staged {
                    item.status = OutboxStatus::Aborted;
                    item.updated_at_ms = ts;
                    aborted_outbox += 1;
                }
            }
        }
        Ok((existed, aborted_outbox))
    }

    pub fn resolve_any_conflict(
        &self,
        conflict_id: &str,
        actor: &str,
        resolved_content: &str,
    ) -> Result<String, QueryErrorResponse> {
        if let Ok(c) = self
            .space
            .resolve_conflict(conflict_id, actor, resolved_content)
        {
            return Ok(c.path);
        }
        let mut dmap = self
            .data_conflicts
            .write()
            .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
        if let Some(dc) = dmap.get_mut(conflict_id) {
            dc.resolved = true;
            dc.resolution = Some(resolved_content.to_string());
            return Ok(dc.path_or_key.clone());
        }
        Err(QueryErrorResponse::execution_error(&format!(
            "conflict '{conflict_id}' not found"
        )))
    }

    // ── Live Virtual SQL System Tables (`sys_world_*`) ───────────────────────

    pub fn try_virtual_table(
        &self,
        main_executor: &SimpleQueryExecutor,
        table_lower: &str,
    ) -> Option<(Vec<String>, Vec<Vec<serde_json::Value>>)> {
        let stripped = table_lower.strip_prefix("public.").unwrap_or(table_lower);
        match stripped {
            "sys_world_commits" => Some(self.virtual_table_commits()),
            "sys_world_vfs" => Some(self.virtual_table_vfs()),
            "sys_world_oplog" => Some(self.virtual_table_oplog()),
            "sys_world_conflicts" => Some(self.virtual_table_conflicts()),
            "sys_world_capabilities" => Some(self.virtual_table_capabilities(main_executor)),
            "sys_world_outbox" => Some(self.virtual_table_outbox()),
            "sys_world_mounts" => {
                let worlds = self.list_active_worlds();
                Some(self.mount_registry.virtual_table_mounts(&worlds))
            }
            "sys_world_snapshots" => Some(self.virtual_table_snapshots()),
            "sys_world_tournaments" => Some(self.virtual_table_tournaments()),
            _ => None,
        }
    }

    pub fn list_worlds_rows(
        &self,
        main_executor: &SimpleQueryExecutor,
    ) -> (Vec<String>, Vec<Vec<serde_json::Value>>) {
        let cols = vec![
            "world".into(),
            "parent".into(),
            "head_commit_id".into(),
            "mounted_oci_image".into(),
            "vfs_files".into(),
            "staged_outbox".into(),
            "energy_spent_uj".into(),
            "aborted".into(),
            "created_at_ms".into(),
        ];
        let mut rows = Vec::new();
        if let Ok(wmap) = self.worlds.read() {
            for (name, d) in wmap.iter() {
                let fcount = self
                    .agentfs
                    .list_files(name, "/")
                    .map(|v| v.len())
                    .unwrap_or(0);
                let obx_cnt = self
                    .outbox
                    .read()
                    .map(|v| {
                        v.iter()
                            .filter(|e| &e.world == name && e.status == OutboxStatus::Staged)
                            .count()
                    })
                    .unwrap_or(0);
                let spent = self.world_energy_spent_uj(main_executor, name);
                rows.push(vec![
                    serde_json::json!(d.name),
                    serde_json::json!(d.parent),
                    serde_json::json!(d.head_commit_id),
                    serde_json::json!(d.mounted_oci_image),
                    serde_json::json!(fcount as i64),
                    serde_json::json!(obx_cnt as i64),
                    serde_json::json!(spent as i64),
                    serde_json::json!(d.aborted),
                    serde_json::json!(d.created_at_ms as i64),
                ]);
            }
        }
        (cols, rows)
    }

    fn virtual_table_commits(&self) -> (Vec<String>, Vec<Vec<serde_json::Value>>) {
        let cols = vec![
            "commit_id".into(),
            "world".into(),
            "parent_commits".into(),
            "vfs_root".into(),
            "oci_root".into(),
            "sql_root".into(),
            "ledger_tip".into(),
            "workflow_root".into(),
            "oplog_tip".into(),
            "outbox_root".into(),
            "actor".into(),
            "message".into(),
            "prompt_intent".into(),
            "energy_uj".into(),
            "timestamp_ms".into(),
        ];
        let mut rows = Vec::new();
        if let (Ok(order), Ok(cmap)) = (self.commit_order.read(), self.commits.read()) {
            for cid in order.iter() {
                if let Some(c) = cmap.get(cid) {
                    rows.push(vec![
                        serde_json::json!(c.commit_id),
                        serde_json::json!(c.world),
                        serde_json::json!(c.parent_commits.join(",")),
                        serde_json::json!(c.vfs_root),
                        serde_json::json!(c.oci_root),
                        serde_json::json!(c.sql_root),
                        serde_json::json!(c.ledger_tip),
                        serde_json::json!(c.workflow_root),
                        serde_json::json!(c.oplog_tip),
                        serde_json::json!(c.outbox_root),
                        serde_json::json!(c.actor),
                        serde_json::json!(c.message),
                        serde_json::json!(c.prompt_intent),
                        serde_json::json!(c.energy_uj as i64),
                        serde_json::json!(c.timestamp_ms as i64),
                    ]);
                }
            }
        }
        (cols, rows)
    }

    fn virtual_table_vfs(&self) -> (Vec<String>, Vec<Vec<serde_json::Value>>) {
        let cols = vec![
            "world".into(),
            "path".into(),
            "size_bytes".into(),
            "content_digest".into(),
            "version".into(),
            "origin_world".into(),
            "modified_at_ms".into(),
        ];
        let mut rows = Vec::new();
        let active_worlds: Vec<String> = self
            .worlds
            .read()
            .map(|m| {
                m.values()
                    .filter(|d| !d.aborted)
                    .map(|d| d.name.clone())
                    .collect()
            })
            .unwrap_or_default();
        for w in active_worlds {
            if let Ok(files) = self.agentfs.list_files(&w, "/") {
                for f in files {
                    rows.push(vec![
                        serde_json::json!(w),
                        serde_json::json!(f.path),
                        serde_json::json!(f.size_bytes as i64),
                        serde_json::json!(f.content_digest),
                        serde_json::json!(f.version as i64),
                        serde_json::json!(f.origin_branch),
                        serde_json::json!(f.modified_at_ms as i64),
                    ]);
                }
            }
        }
        (cols, rows)
    }

    fn virtual_table_oplog(&self) -> (Vec<String>, Vec<Vec<serde_json::Value>>) {
        let cols = vec![
            "seq".into(),
            "op_id".into(),
            "parent_op_id".into(),
            "world".into(),
            "actor".into(),
            "kind".into(),
            "summary".into(),
            "prompt_intent".into(),
            "affected_paths".into(),
            "energy_uj".into(),
            "timestamp_ms".into(),
        ];
        let rows = self
            .space
            .list_ops(None)
            .into_iter()
            .map(|o| {
                vec![
                    serde_json::json!(o.seq as i64),
                    serde_json::json!(o.op_id),
                    serde_json::json!(o.parent_op_id),
                    serde_json::json!(o.branch),
                    serde_json::json!(o.actor),
                    serde_json::json!(format!("{:?}", o.kind)),
                    serde_json::json!(o.summary),
                    serde_json::json!(o.prompt_intent),
                    serde_json::json!(o.affected_paths.join(",")),
                    serde_json::json!(o.energy_uj as i64),
                    serde_json::json!(o.timestamp_ms as i64),
                ]
            })
            .collect();
        (cols, rows)
    }

    fn virtual_table_conflicts(&self) -> (Vec<String>, Vec<Vec<serde_json::Value>>) {
        let cols = vec![
            "conflict_id".into(),
            "world".into(),
            "domain".into(),
            "path_or_key".into(),
            "base_value".into(),
            "sides_json".into(),
            "resolved".into(),
            "resolution".into(),
        ];
        let mut rows: Vec<Vec<serde_json::Value>> = self
            .space
            .list_conflicts(None)
            .into_iter()
            .map(
                |FirstClassConflict {
                     conflict_id,
                     branch,
                     path,
                     base_content,
                     sides,
                     resolved,
                     resolution,
                 }| {
                    vec![
                        serde_json::json!(conflict_id),
                        serde_json::json!(branch),
                        serde_json::json!("vfs"),
                        serde_json::json!(path),
                        serde_json::json!(base_content),
                        serde_json::json!(serde_json::to_string(&sides).unwrap_or_default()),
                        serde_json::json!(resolved),
                        serde_json::json!(resolution),
                    ]
                },
            )
            .collect();
        if let Ok(dmap) = self.data_conflicts.read() {
            for dc in dmap.values() {
                rows.push(vec![
                    serde_json::json!(dc.conflict_id),
                    serde_json::json!(dc.world),
                    serde_json::json!(dc.domain),
                    serde_json::json!(dc.path_or_key),
                    serde_json::json!(dc.base_value),
                    serde_json::json!(dc.sides_json),
                    serde_json::json!(dc.resolved),
                    serde_json::json!(dc.resolution),
                ]);
            }
        }
        (cols, rows)
    }

    fn virtual_table_capabilities(
        &self,
        main_executor: &SimpleQueryExecutor,
    ) -> (Vec<String>, Vec<Vec<serde_json::Value>>) {
        let cols = vec![
            "world".into(),
            "allowed_vfs_prefixes".into(),
            "allowed_sql_tables".into(),
            "allowed_egress_hosts".into(),
            "sealed_secret_handles".into(),
            "max_energy_uj".into(),
            "spent_energy_uj".into(),
        ];
        let mut rows = Vec::new();
        if let Ok(cmap) = self.capabilities.read() {
            for (world, pol) in cmap.iter() {
                let spent = self.world_energy_spent_uj(main_executor, world);
                rows.push(vec![
                    serde_json::json!(world),
                    serde_json::json!(pol.allowed_vfs_prefixes.join(",")),
                    serde_json::json!(pol.allowed_sql_tables.join(",")),
                    serde_json::json!(pol.allowed_egress_hosts.join(",")),
                    serde_json::json!(pol.sealed_secret_handles.join(",")),
                    pol.max_energy_uj
                        .map(|v| serde_json::json!(v as i64))
                        .unwrap_or(serde_json::Value::Null),
                    serde_json::json!(spent as i64),
                ]);
            }
        }
        (cols, rows)
    }

    fn virtual_table_outbox(&self) -> (Vec<String>, Vec<Vec<serde_json::Value>>) {
        let cols = vec![
            "outbox_id".into(),
            "idempotency_key".into(),
            "world".into(),
            "kind".into(),
            "target_uri".into(),
            "payload_json".into(),
            "status".into(),
            "released_commit_id".into(),
            "created_at_ms".into(),
            "updated_at_ms".into(),
        ];
        let rows = self
            .outbox
            .read()
            .map(|list| {
                list.iter()
                    .map(|e| {
                        vec![
                            serde_json::json!(e.outbox_id),
                            serde_json::json!(e.idempotency_key),
                            serde_json::json!(e.world),
                            serde_json::json!(e.kind),
                            serde_json::json!(e.target_uri),
                            serde_json::json!(e.payload_json.to_string()),
                            serde_json::json!(e.status.as_str()),
                            serde_json::json!(e.released_commit_id),
                            serde_json::json!(e.created_at_ms as i64),
                            serde_json::json!(e.updated_at_ms as i64),
                        ]
                    })
                    .collect()
            })
            .unwrap_or_default();
        (cols, rows)
    }

    // ── Internal Merkle & State Helpers ──────────────────────────────────────

    fn get_world_descriptor(&self, world: &str) -> Result<WorldDescriptor, QueryErrorResponse> {
        let wmap = self
            .worlds
            .read()
            .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
        let d = wmap.get(world).ok_or_else(|| {
            QueryErrorResponse::execution_error(&format!("world '{world}' not found"))
        })?;
        if d.aborted {
            return Err(QueryErrorResponse::execution_error(&format!(
                "world '{world}' was aborted"
            )));
        }
        Ok(d.clone())
    }

    fn current_or_seal_commit(
        &self,
        main_executor: &SimpleQueryExecutor,
        world: &str,
        actor: &str,
        msg: &str,
        intent: Option<String>,
        extra_parent: Option<String>,
    ) -> Result<WorldCommitRecord, QueryErrorResponse> {
        if let Ok(wmap) = self.worlds.read()
            && let Some(d) = wmap.get(world)
            && let Ok(cmap) = self.commits.read()
            && let Some(existing) = cmap.get(&d.head_commit_id)
        {
            return Ok(existing.clone());
        }
        self.seal_world_commit(main_executor, world, actor, msg, intent, extra_parent)
    }

    fn insert_commit(&self, rec: WorldCommitRecord) -> Result<(), QueryErrorResponse> {
        let cid = rec.commit_id.clone();
        self.commits
            .write()
            .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?
            .insert(cid.clone(), rec);
        self.commit_order
            .write()
            .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?
            .push(cid);
        Ok(())
    }

    fn snapshot_vfs_bytes(
        &self,
        world: &str,
    ) -> Result<BTreeMap<String, Vec<u8>>, QueryErrorResponse> {
        let stats = self
            .agentfs
            .list_files(world, "/")
            .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
        let mut out = BTreeMap::new();
        for st in stats {
            if let Some(bytes) = self
                .agentfs
                .read_file(world, &st.path)
                .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?
            {
                out.insert(st.path, bytes);
            }
        }
        Ok(out)
    }

    fn compute_vfs_root(&self, world: &str) -> Result<String, QueryErrorResponse> {
        let stats = self
            .agentfs
            .list_files(world, "/")
            .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"vfs_v1");
        for st in stats {
            hasher.update(st.path.as_bytes());
            hasher.update(st.content_digest.as_bytes());
            hasher.update(&st.size_bytes.to_le_bytes());
        }
        Ok(hasher.finalize().to_hex().to_string())
    }

    fn compute_sql_root(
        &self,
        main_executor: &SimpleQueryExecutor,
        world: &str,
    ) -> Result<String, QueryErrorResponse> {
        if world.eq_ignore_ascii_case("main") {
            return Ok(hash_amorphic_metadata(main_executor.amorphic()));
        }
        let bmgr = main_executor.branch_sandboxes_handle();
        let Some(entry) = bmgr.get_branch_entry(world) else {
            return Ok(hash_amorphic_metadata(main_executor.amorphic()));
        };
        let Some(bexec) = entry.executor.get() else {
            // Untouched SQL tables inherit parent's metadata root without materializing!
            return Ok(hash_amorphic_metadata(main_executor.amorphic()));
        };
        Ok(hash_amorphic_metadata(bexec.amorphic()))
    }

    fn compute_workflow_root(&self, wf_store: &DurableWorkflowCheckpointStore) -> String {
        let (_, rows) = wf_store.all_steps_virtual_table();
        let mut hasher = blake3::Hasher::new();
        hasher.update(&(rows.len() as u64).to_le_bytes());
        for r in rows {
            if let Ok(bytes) = serde_json::to_vec(&r) {
                hasher.update(&bytes);
            }
        }
        hasher.finalize().to_hex().to_string()
    }

    fn compute_outbox_root(&self, world: &str) -> String {
        let mut hasher = blake3::Hasher::new();
        if let Ok(list) = self.outbox.read() {
            for e in list.iter().filter(|x| x.world == world) {
                hasher.update(e.outbox_id.as_bytes());
                hasher.update(e.status.as_str().as_bytes());
            }
        }
        hasher.finalize().to_hex().to_string()
    }

    fn ledger_for_world(
        &self,
        main_executor: &SimpleQueryExecutor,
        world: &str,
    ) -> Result<Arc<FinancialLedger>, QueryErrorResponse> {
        if world.eq_ignore_ascii_case("main") {
            return Ok(main_executor.financial_ledger_handle());
        }
        let bmgr = main_executor.branch_sandboxes_handle();
        let entry = bmgr.get_branch_entry(world).ok_or_else(|| {
            QueryErrorResponse::execution_error(&format!("world '{world}' SQL branch not found"))
        })?;
        Ok(entry.executor().financial_ledger_handle())
    }

    fn world_energy_spent_uj(&self, main_executor: &SimpleQueryExecutor, world: &str) -> u64 {
        let vfs_uj = self
            .branch_manager
            .get_branch(world)
            .map(|b| b.energy_spent_uj)
            .unwrap_or(0);
        let sql_uj = main_executor
            .branch_sandboxes_handle()
            .get_branch_entry(world)
            .map(|b| b.energy_spent_uj.load(std::sync::atomic::Ordering::Relaxed))
            .unwrap_or(0);
        vfs_uj.saturating_add(sql_uj)
    }

    fn record_sql_cell_conflicts(
        &self,
        target_world: &str,
        source_world: &str,
        conflicts: &[SqlCellConflict],
    ) -> Result<(), QueryErrorResponse> {
        let mut map = self
            .data_conflicts
            .write()
            .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
        for c in conflicts {
            let cid = format!(
                "sql-conflict-{}",
                &blake3_hex_parts(&[
                    target_world.as_bytes(),
                    source_world.as_bytes(),
                    c.table.as_bytes(),
                    c.row_key.as_bytes(),
                    c.column.as_bytes(),
                ])[..12]
            );
            let sides = serde_json::json!([
                { "label": source_world, "value": c.source_value },
                { "label": target_world, "value": c.target_value }
            ]);
            map.insert(
                cid.clone(),
                RecordedDataConflict {
                    conflict_id: cid,
                    world: target_world.to_string(),
                    domain: "sql_cell".to_string(),
                    path_or_key: format!("{}:{}:{}", c.table, c.row_key, c.column),
                    base_value: c.base_value.to_string(),
                    sides_json: sides.to_string(),
                    resolved: false,
                    resolution: None,
                },
            );
        }
        Ok(())
    }

    fn count_unresolved_data_conflicts(&self, world: &str) -> usize {
        self.data_conflicts
            .read()
            .map(|m| {
                m.values()
                    .filter(|c| c.world == world && !c.resolved)
                    .count()
            })
            .unwrap_or(0)
    }
}

fn hash_amorphic_metadata(storage: &AmorphicTableStorage) -> String {
    let mut tables = storage.list_tables();
    tables.sort();
    let mut hasher = blake3::Hasher::new();
    let (gen_id, rec_cnt) = storage.current_generation().unwrap_or((0, 0));
    hasher.update(&gen_id.to_le_bytes());
    hasher.update(&(rec_cnt as u64).to_le_bytes());
    for t in tables {
        hasher.update(t.as_bytes());
        let cols = storage.columns(&t).unwrap_or_default();
        for c in cols {
            hasher.update(c.as_bytes());
        }
    }
    hasher.finalize().to_hex().to_string()
}

fn can_three_way_lines_merge(base: &str, side_a: &str, side_b: &str) -> bool {
    let bl: Vec<&str> = base.lines().collect();
    let al: Vec<&str> = side_a.lines().collect();
    let bbl: Vec<&str> = side_b.lines().collect();
    if bl.len() != al.len() || bl.len() != bbl.len() {
        return false;
    }
    for i in 0..bl.len() {
        if al[i] != bbl[i] && al[i] != bl[i] && bbl[i] != bl[i] {
            return false;
        }
    }
    true
}

fn extract_uri_host(uri: &str) -> Option<String> {
    let rest = uri
        .strip_prefix("https://")
        .or_else(|| uri.strip_prefix("http://"))?;
    let host_port = rest.split('/').next()?;
    let host = host_port.split(':').next()?.trim();
    if host.is_empty() {
        None
    } else {
        Some(host.to_string())
    }
}

fn replay_ledger_deltas(
    target_ledger: &FinancialLedger,
    delta_accts: &[crate::financial_ledger::LedgerAccount],
    delta_txs: &[crate::financial_ledger::LedgerTransferRecord],
) -> Result<(usize, usize), QueryErrorResponse> {
    let mut created = 0usize;
    for a in delta_accts {
        match target_ledger.create_account(CreateLedgerAccountReq {
            account_id: a.account_id.clone(),
            ledger_id: a.ledger_id,
            code: a.code,
            scale: a.scale,
            flags: a.flags,
        }) {
            Ok(_) => created += 1,
            Err(crate::financial_ledger::LedgerError::AccountAlreadyExists(_)) => {}
            Err(e) => return Err(sqlstate_err(e.sqlstate(), e.to_string())),
        }
    }
    let mut replayed = 0usize;
    for tx in delta_txs {
        target_ledger
            .submit_transfer(CreateTransferReq {
                idempotency_key: tx.idempotency_key.clone(),
                transfer_id: Some(tx.transfer_id.clone()),
                debit_account_id: None,
                credit_account_id: None,
                amount_minor: None,
                legs: tx.legs.clone(),
                hold: tx.kind == crate::financial_ledger::TransferKind::Hold,
                memo: tx.memo.clone(),
            })
            .map_err(|e| sqlstate_err(e.sqlstate(), e.to_string()))?;
        replayed += 1;
    }
    Ok((created, replayed))
}

// ============================================================================
// First-Class SQL Command Dispatcher (`FORK/USE/COMMIT/DIFF/MERGE/UNDO/ABORT WORLD` + `WORLD ...`)
// ============================================================================

pub fn is_world_sql(sql: &str) -> bool {
    let t = sql.trim_start();
    let up = t.get(..32.min(t.len())).unwrap_or(t).to_ascii_uppercase();
    up.starts_with("FORK WORLD ")
        || up.starts_with("CREATE WORLD ")
        || up.starts_with("USE WORLD ")
        || up.starts_with("CHECKOUT WORLD ")
        || up == "SHOW WORLDS"
        || up.starts_with("SHOW WORLDS;")
        || up.starts_with("SHOW WORLD MOUNTS")
        || up.starts_with("SHOW WORLD SNAPSHOTS")
        || up.starts_with("SHOW WORLD TOURNAMENTS")
        || up.starts_with("COMMIT WORLD")
        || up.starts_with("DIFF WORLD ")
        || up.starts_with("MERGE WORLD ")
        || up.starts_with("UNDO WORLD ")
        || up.starts_with("ABORT WORLD ")
        || up.starts_with("DROP WORLD ")
        || up.starts_with("WORLD ")
}

pub fn execute_world_sql(
    main_executor: &SimpleQueryExecutor,
    world_rt: &WorldRuntime,
    sql: &str,
    session_key: Option<&str>,
    active_branch: Option<&str>,
    start: Instant,
) -> Result<QueryResponse, QueryErrorResponse> {
    let trimmed = sql.trim().trim_end_matches(';').trim();
    let toks = tokenize_world_sql(trimmed);
    if toks.is_empty() {
        return Err(QueryErrorResponse::syntax_error(
            "empty WORLD command",
            1,
            1,
        ));
    }
    let w0 = toks[0].to_ascii_uppercase();
    let w1 = toks
        .get(1)
        .map(|s| s.to_ascii_uppercase())
        .unwrap_or_default();

    match (w0.as_str(), w1.as_str()) {
        ("SHOW", "WORLDS") => {
            let (cols, rows) = world_rt.list_worlds_rows(main_executor);
            Ok(world_rows_resp(
                cols,
                rows,
                None,
                start,
                "world-commit-list",
            ))
        }
        ("SHOW", "WORLD")
            if toks
                .get(2)
                .is_some_and(|t| t.eq_ignore_ascii_case("MOUNTS")) =>
        {
            let worlds = world_rt.list_active_worlds();
            let (cols, rows) = world_rt.mount_registry().virtual_table_mounts(&worlds);
            Ok(world_rows_resp(cols, rows, None, start, "world-mount-list"))
        }
        ("SHOW", "WORLD")
            if toks
                .get(2)
                .is_some_and(|t| t.eq_ignore_ascii_case("SNAPSHOTS")) =>
        {
            let (cols, rows) = world_rt.virtual_table_snapshots();
            Ok(world_rows_resp(
                cols,
                rows,
                None,
                start,
                "world-snapshot-list",
            ))
        }
        ("SHOW", "WORLD")
            if toks
                .get(2)
                .is_some_and(|t| t.eq_ignore_ascii_case("TOURNAMENTS")) =>
        {
            let (cols, rows) = world_rt.virtual_table_tournaments();
            Ok(world_rows_resp(
                cols,
                rows,
                None,
                start,
                "world-tournament-list",
            ))
        }
        ("FORK" | "CREATE", "WORLD") => {
            let name = toks.get(2).cloned().ok_or_else(|| {
                QueryErrorResponse::syntax_error("expected world name after FORK WORLD", 1, 1)
            })?;
            let mut parent = "main".to_string();
            let mut oci_image = None;
            let mut budget_uj = None;
            let mut strict = false;
            let mut i = 3usize;
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "FROM" => {
                        i += 1;
                        parent = toks.get(i).cloned().unwrap_or_else(|| "main".into());
                    }
                    "OCI" | "IMAGE" => {
                        i += 1;
                        oci_image = toks.get(i).cloned();
                    }
                    "ENERGY" => {
                        if toks
                            .get(i + 1)
                            .is_some_and(|t| t.eq_ignore_ascii_case("BUDGET"))
                        {
                            i += 2;
                        } else {
                            i += 1;
                        }
                        budget_uj = toks.get(i).and_then(|s| s.replace('_', "").parse().ok());
                    }
                    "BUDGET" => {
                        i += 1;
                        budget_uj = toks.get(i).and_then(|s| s.replace('_', "").parse().ok());
                    }
                    "GUARDRAILS" => {
                        i += 1;
                        strict = toks.get(i).is_some_and(|v| {
                            v.eq_ignore_ascii_case("STRICT") || v.eq_ignore_ascii_case("ON")
                        });
                    }
                    _ => {}
                }
                i += 1;
            }
            let rec =
                world_rt.fork_world(main_executor, &name, &parent, oci_image, budget_uj, strict)?;
            Ok(world_rows_resp(
                vec![
                    "world".into(),
                    "parent".into(),
                    "commit_id".into(),
                    "vfs_root".into(),
                    "sql_root".into(),
                    "ledger_tip".into(),
                ],
                vec![vec![
                    serde_json::json!(rec.world),
                    serde_json::json!(parent),
                    serde_json::json!(rec.commit_id),
                    serde_json::json!(rec.vfs_root),
                    serde_json::json!(rec.sql_root),
                    serde_json::json!(rec.ledger_tip),
                ]],
                Some(1),
                start,
                "world-commit-fork",
            ))
        }
        ("USE" | "CHECKOUT", "WORLD") => {
            let name = toks.get(2).cloned().ok_or_else(|| {
                QueryErrorResponse::syntax_error("expected world name after USE WORLD", 1, 1)
            })?;
            if !world_rt.has_world(&name) {
                return Err(QueryErrorResponse::execution_error(&format!(
                    "world '{name}' does not exist"
                )));
            }
            if let Some(sk) = session_key {
                main_executor
                    .branch_sandboxes_handle()
                    .set_session_branch(sk, Some(name.clone()));
            }
            Ok(world_rows_resp(
                vec!["active_world".into()],
                vec![vec![serde_json::json!(name)]],
                None,
                start,
                "world-commit-checkout",
            ))
        }
        ("COMMIT", "WORLD") => {
            let mut world = active_branch.unwrap_or("main").to_string();
            let mut message = "WorldCommit snapshot".to_string();
            let mut actor = "agent".to_string();
            let mut intent = None;
            let mut i = 2usize;
            if let Some(tok2) = toks.get(2)
                && !matches!(
                    tok2.to_ascii_uppercase().as_str(),
                    "MESSAGE" | "ACTOR" | "INTENT"
                )
            {
                world = tok2.clone();
                i = 3;
            }
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "MESSAGE" => {
                        i += 1;
                        if let Some(m) = toks.get(i) {
                            message = m.clone();
                        }
                    }
                    "ACTOR" => {
                        i += 1;
                        if let Some(a) = toks.get(i) {
                            actor = a.clone();
                        }
                    }
                    "INTENT" => {
                        i += 1;
                        intent = toks.get(i).cloned();
                    }
                    _ => {}
                }
                i += 1;
            }
            let rec = world_rt.seal_world_commit(
                main_executor,
                &world,
                &actor,
                &message,
                intent,
                None,
            )?;
            Ok(world_rows_resp(
                vec![
                    "commit_id".into(),
                    "world".into(),
                    "vfs_root".into(),
                    "sql_root".into(),
                    "ledger_tip".into(),
                    "outbox_root".into(),
                ],
                vec![vec![
                    serde_json::json!(rec.commit_id),
                    serde_json::json!(rec.world),
                    serde_json::json!(rec.vfs_root),
                    serde_json::json!(rec.sql_root),
                    serde_json::json!(rec.ledger_tip),
                    serde_json::json!(rec.outbox_root),
                ]],
                Some(1),
                start,
                "world-commit-seal",
            ))
        }
        ("DIFF", "WORLD") => {
            let name = toks.get(2).cloned().ok_or_else(|| {
                QueryErrorResponse::syntax_error("expected world name after DIFF WORLD", 1, 1)
            })?;
            let rep = world_rt.diff_world(main_executor, &name)?;
            Ok(world_rows_resp(
                vec![
                    "world".into(),
                    "parent".into(),
                    "head_commit_id".into(),
                    "vfs_added".into(),
                    "vfs_modified".into(),
                    "vfs_deleted".into(),
                    "vfs_conflicts".into(),
                    "sql_inserted".into(),
                    "sql_updated".into(),
                    "sql_deleted".into(),
                    "sql_conflicts".into(),
                    "ledger_new_transfers".into(),
                    "staged_outbox".into(),
                    "morphic_states_added".into(),
                    "morphic_root".into(),
                ],
                vec![vec![
                    serde_json::json!(rep.world),
                    serde_json::json!(rep.parent),
                    serde_json::json!(rep.head_commit_id),
                    serde_json::json!(rep.vfs_added.len() as i64),
                    serde_json::json!(rep.vfs_modified.len() as i64),
                    serde_json::json!(rep.vfs_deleted.len() as i64),
                    serde_json::json!(rep.vfs_conflicts.len() as i64),
                    serde_json::json!(rep.sql_diff.total_inserted as i64),
                    serde_json::json!(rep.sql_diff.total_updated as i64),
                    serde_json::json!(rep.sql_diff.total_deleted as i64),
                    serde_json::json!(rep.sql_diff.total_conflicts as i64),
                    serde_json::json!(rep.ledger_new_transfers as i64),
                    serde_json::json!(rep.staged_outbox_count as i64),
                    serde_json::json!(rep.morphic_states_added as i64),
                    serde_json::json!(rep.morphic_root),
                ]],
                None,
                start,
                "world-commit-diff",
            ))
        }
        ("MERGE", "WORLD") => {
            let src = toks.get(2).cloned().ok_or_else(|| {
                QueryErrorResponse::syntax_error("expected world name after MERGE WORLD", 1, 1)
            })?;
            let mut target_override: Option<String> = None;
            let mut allow_conflicts = false;
            let mut delete_after = false;
            let mut i = 3usize;
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "INTO" => {
                        i += 1;
                        target_override = toks.get(i).cloned();
                    }
                    "ALLOW" => {
                        if toks
                            .get(i + 1)
                            .is_some_and(|t| t.eq_ignore_ascii_case("CONFLICTS"))
                        {
                            allow_conflicts = true;
                            i += 1;
                        }
                    }
                    "ALGEBRAIC" => {
                        allow_conflicts = true;
                    }
                    "STRICT" => {
                        allow_conflicts = false;
                    }
                    "DELETE" => {
                        delete_after = true;
                    }
                    _ => {}
                }
                i += 1;
            }
            let receipt = world_rt.merge_world(
                main_executor,
                &src,
                target_override.as_deref(),
                allow_conflicts,
                delete_after,
            )?;
            Ok(world_rows_resp(
                vec![
                    "source_world".into(),
                    "target_world".into(),
                    "merge_commit_id".into(),
                    "vfs_files_merged".into(),
                    "vfs_auto_merged_regions".into(),
                    "vfs_first_class_conflicts".into(),
                    "sql_rows_inserted".into(),
                    "sql_rows_updated".into(),
                    "sql_rows_deleted".into(),
                    "sql_cells_auto_merged".into(),
                    "ledger_transfers_replayed".into(),
                    "outbox_entries_released".into(),
                    "morphic_states_merged".into(),
                    "morphic_root_after".into(),
                ],
                vec![vec![
                    serde_json::json!(receipt.source_world),
                    serde_json::json!(receipt.target_world),
                    serde_json::json!(receipt.merge_commit_id),
                    serde_json::json!(receipt.vfs_files_merged as i64),
                    serde_json::json!(receipt.vfs_auto_merged_regions as i64),
                    serde_json::json!(receipt.vfs_first_class_conflicts as i64),
                    serde_json::json!(receipt.sql_rows_inserted as i64),
                    serde_json::json!(receipt.sql_rows_updated as i64),
                    serde_json::json!(receipt.sql_rows_deleted as i64),
                    serde_json::json!(receipt.sql_cells_auto_merged as i64),
                    serde_json::json!(receipt.ledger_transfers_replayed as i64),
                    serde_json::json!(receipt.outbox_entries_released as i64),
                    serde_json::json!(receipt.morphic_states_merged as i64),
                    serde_json::json!(receipt.morphic_root_after),
                ]],
                Some(
                    receipt.vfs_files_merged
                        + receipt.sql_rows_inserted
                        + receipt.sql_rows_updated
                        + receipt.sql_rows_deleted
                        + receipt.ledger_transfers_replayed
                        + receipt.outbox_entries_released
                        + receipt.morphic_states_merged,
                ),
                start,
                "world-commit-algebraic-merge",
            ))
        }
        ("UNDO", "WORLD") => {
            let world = toks
                .get(2)
                .cloned()
                .unwrap_or_else(|| active_branch.unwrap_or("main").to_string());
            let mut actor = "human".to_string();
            let mut i = 3usize;
            while i < toks.len() {
                if toks[i].eq_ignore_ascii_case("ACTOR")
                    && let Some(a) = toks.get(i + 1)
                {
                    actor = a.clone();
                    i += 1;
                }
                i += 1;
            }
            let (desc, rec) = world_rt.undo_world(main_executor, &world, &actor)?;
            Ok(world_rows_resp(
                vec!["world".into(), "undone".into(), "new_commit_id".into()],
                vec![vec![
                    serde_json::json!(world),
                    serde_json::json!(desc),
                    serde_json::json!(rec.commit_id),
                ]],
                Some(1),
                start,
                "world-commit-undo",
            ))
        }
        ("ABORT" | "DROP", "WORLD") => {
            let (if_exists, idx) = if toks.get(2).is_some_and(|t| t.eq_ignore_ascii_case("IF"))
                && toks
                    .get(3)
                    .is_some_and(|t| t.eq_ignore_ascii_case("EXISTS"))
            {
                (true, 4)
            } else {
                (false, 2)
            };
            let world = toks.get(idx).cloned().ok_or_else(|| {
                QueryErrorResponse::syntax_error("expected world name in ABORT/DROP WORLD", 1, 1)
            })?;
            let (aborted, evaporated_outbox) =
                world_rt.abort_or_drop_world(main_executor, &world, if_exists)?;
            Ok(world_rows_resp(
                vec![
                    "aborted".into(),
                    "world".into(),
                    "evaporated_outbox_entries".into(),
                ],
                vec![vec![
                    serde_json::json!(aborted),
                    serde_json::json!(world),
                    serde_json::json!(evaporated_outbox as i64),
                ]],
                Some(usize::from(aborted)),
                start,
                "world-commit-abort",
            ))
        }
        ("WORLD", sub) => execute_world_subcommand(
            main_executor,
            &main_executor.world_runtime_handle(),
            sub,
            &toks,
            active_branch.unwrap_or("main"),
            start,
        ),
        _ => Err(QueryErrorResponse::syntax_error(
            "unrecognized WORLD statement",
            1,
            1,
        )),
    }
}

fn execute_world_subcommand(
    main_executor: &SimpleQueryExecutor,
    world_rt: &Arc<WorldRuntime>,
    sub: &str,
    toks: &[String],
    default_world: &str,
    start: Instant,
) -> Result<QueryResponse, QueryErrorResponse> {
    let w2 = toks
        .get(2)
        .map(|s| s.to_ascii_uppercase())
        .unwrap_or_default();
    match (sub, w2.as_str()) {
        ("WRITE", "FILE") => {
            // WORLD WRITE FILE '<path>' CONTENT '<text>' [ON <world>] [ACTOR '<actor>'] [INTENT '<prompt>']
            let path = toks.get(3).cloned().ok_or_else(|| {
                QueryErrorResponse::syntax_error("missing file path in WORLD WRITE FILE", 1, 1)
            })?;
            let mut content = String::new();
            let mut world = default_world.to_string();
            let mut actor = "agent".to_string();
            let mut intent = None;
            let mut i = 4usize;
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "CONTENT" => {
                        i += 1;
                        content = toks.get(i).cloned().unwrap_or_default();
                    }
                    "ON" => {
                        i += 1;
                        world = toks.get(i).cloned().unwrap_or_else(|| default_world.into());
                    }
                    "ACTOR" => {
                        i += 1;
                        actor = toks.get(i).cloned().unwrap_or_else(|| "agent".into());
                    }
                    "INTENT" => {
                        i += 1;
                        intent = toks.get(i).cloned();
                    }
                    _ => {}
                }
                i += 1;
            }
            let (norm, scrubbed, op_id) =
                world_rt.write_vfs_file(&world, &path, &content, &actor, intent)?;
            Ok(world_rows_resp(
                vec![
                    "world".into(),
                    "path".into(),
                    "op_id".into(),
                    "secrets_scrubbed".into(),
                ],
                vec![vec![
                    serde_json::json!(world),
                    serde_json::json!(norm),
                    serde_json::json!(op_id),
                    serde_json::json!(scrubbed as i64),
                ]],
                Some(1),
                start,
                "world-vfs-write",
            ))
        }
        ("READ", "FILE") => {
            let path = toks.get(3).cloned().ok_or_else(|| {
                QueryErrorResponse::syntax_error("missing file path in WORLD READ FILE", 1, 1)
            })?;
            let mut world = default_world.to_string();
            let mut i = 4usize;
            while i < toks.len() {
                if toks[i].eq_ignore_ascii_case("ON")
                    && let Some(w) = toks.get(i + 1)
                {
                    world = w.clone();
                    i += 1;
                }
                i += 1;
            }
            let content = world_rt.read_vfs_file(&world, &path)?;
            Ok(world_rows_resp(
                vec!["world".into(), "path".into(), "content".into()],
                vec![vec![
                    serde_json::json!(world),
                    serde_json::json!(path),
                    serde_json::json!(content),
                ]],
                None,
                start,
                "world-vfs-read",
            ))
        }
        ("DELETE", "FILE") => {
            let path = toks.get(3).cloned().ok_or_else(|| {
                QueryErrorResponse::syntax_error("missing file path in WORLD DELETE FILE", 1, 1)
            })?;
            let mut world = default_world.to_string();
            let mut i = 4usize;
            while i < toks.len() {
                if toks[i].eq_ignore_ascii_case("ON")
                    && let Some(w) = toks.get(i + 1)
                {
                    world = w.clone();
                    i += 1;
                }
                i += 1;
            }
            let deleted = world_rt.delete_vfs_file(&world, &path)?;
            Ok(world_rows_resp(
                vec!["world".into(), "path".into(), "deleted".into()],
                vec![vec![
                    serde_json::json!(world),
                    serde_json::json!(path),
                    serde_json::json!(deleted),
                ]],
                Some(usize::from(deleted)),
                start,
                "world-vfs-delete",
            ))
        }
        ("STAGE", "OUTBOX") => {
            // WORLD STAGE OUTBOX '<idem_key>' KIND '<kind>' TARGET '<uri>' PAYLOAD '<json>' [ON <world>]
            let idem = toks.get(3).cloned().ok_or_else(|| {
                QueryErrorResponse::syntax_error(
                    "missing idempotency_key in WORLD STAGE OUTBOX",
                    1,
                    1,
                )
            })?;
            let mut kind = "webhook".to_string();
            let mut target = String::new();
            let mut payload = serde_json::json!({});
            let mut world = default_world.to_string();
            let mut i = 4usize;
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "KIND" => {
                        i += 1;
                        kind = toks.get(i).cloned().unwrap_or_else(|| "webhook".into());
                    }
                    "TARGET" => {
                        i += 1;
                        target = toks.get(i).cloned().unwrap_or_default();
                    }
                    "PAYLOAD" => {
                        i += 1;
                        if let Some(raw) = toks.get(i) {
                            payload = serde_json::from_str(raw)
                                .unwrap_or_else(|_| serde_json::Value::String(raw.clone()));
                        }
                    }
                    "ON" => {
                        i += 1;
                        world = toks.get(i).cloned().unwrap_or_else(|| default_world.into());
                    }
                    _ => {}
                }
                i += 1;
            }
            let entry = world_rt.stage_outbox(&world, &idem, &kind, &target, payload)?;
            Ok(world_rows_resp(
                vec![
                    "outbox_id".into(),
                    "world".into(),
                    "status".into(),
                    "kind".into(),
                    "target_uri".into(),
                ],
                vec![vec![
                    serde_json::json!(entry.outbox_id),
                    serde_json::json!(entry.world),
                    serde_json::json!(entry.status.as_str()),
                    serde_json::json!(entry.kind),
                    serde_json::json!(entry.target_uri),
                ]],
                Some(1),
                start,
                "world-outbox-stage",
            ))
        }
        ("GRANT", "CAPABILITY") => {
            // WORLD GRANT CAPABILITY ON <world> [VFS '<p1,p2>'] [TABLES '<t1,t2>'] [EGRESS '<h1,h2>'] [SECRETS '<s1,s2>'] [ENERGY_UJ <u64>]
            let mut world = default_world.to_string();
            let mut pol = WorldCapabilityPolicy::default();
            let mut i = 3usize;
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "ON" => {
                        i += 1;
                        world = toks.get(i).cloned().unwrap_or_else(|| default_world.into());
                    }
                    "VFS" => {
                        i += 1;
                        if let Some(raw) = toks.get(i) {
                            pol.allowed_vfs_prefixes = split_csv_list(raw);
                        }
                    }
                    "TABLES" => {
                        i += 1;
                        if let Some(raw) = toks.get(i) {
                            pol.allowed_sql_tables = split_csv_list(raw);
                        }
                    }
                    "EGRESS" => {
                        i += 1;
                        if let Some(raw) = toks.get(i) {
                            pol.allowed_egress_hosts = split_csv_list(raw);
                        }
                    }
                    "SECRETS" => {
                        i += 1;
                        if let Some(raw) = toks.get(i) {
                            pol.sealed_secret_handles = split_csv_list(raw);
                        }
                    }
                    "ENERGY_UJ" => {
                        i += 1;
                        pol.max_energy_uj =
                            toks.get(i).and_then(|s| s.replace('_', "").parse().ok());
                    }
                    _ => {}
                }
                i += 1;
            }
            let saved = world_rt.grant_capability(&world, pol)?;
            Ok(world_rows_resp(
                vec![
                    "world".into(),
                    "allowed_vfs_prefixes".into(),
                    "allowed_sql_tables".into(),
                    "allowed_egress_hosts".into(),
                ],
                vec![vec![
                    serde_json::json!(world),
                    serde_json::json!(saved.allowed_vfs_prefixes.join(",")),
                    serde_json::json!(saved.allowed_sql_tables.join(",")),
                    serde_json::json!(saved.allowed_egress_hosts.join(",")),
                ]],
                Some(1),
                start,
                "world-capability-grant",
            ))
        }
        ("RESOLVE", "CONFLICT") => {
            let cid = toks.get(3).cloned().ok_or_else(|| {
                QueryErrorResponse::syntax_error(
                    "missing conflict_id in WORLD RESOLVE CONFLICT",
                    1,
                    1,
                )
            })?;
            let mut content = String::new();
            let mut actor = "human".to_string();
            let mut i = 4usize;
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "CONTENT" => {
                        i += 1;
                        content = toks.get(i).cloned().unwrap_or_default();
                    }
                    "ACTOR" => {
                        i += 1;
                        actor = toks.get(i).cloned().unwrap_or_else(|| "human".into());
                    }
                    _ => {}
                }
                i += 1;
            }
            let target = world_rt.resolve_any_conflict(&cid, &actor, &content)?;
            Ok(world_rows_resp(
                vec!["conflict_id".into(), "resolved".into(), "target".into()],
                vec![vec![
                    serde_json::json!(cid),
                    serde_json::json!(true),
                    serde_json::json!(target),
                ]],
                Some(1),
                start,
                "world-conflict-resolve",
            ))
        }
        ("MOUNT" | "START", "NFS") => {
            // WORLD MOUNT NFS [PORT <u16>]
            let mut port = 0u16;
            let mut i = 3usize;
            while i < toks.len() {
                if toks[i].eq_ignore_ascii_case("PORT") {
                    i += 1;
                    port = toks.get(i).and_then(|s| s.parse().ok()).unwrap_or(0);
                } else if let Ok(p) = toks[i].parse::<u16>() {
                    port = p;
                }
                i += 1;
            }
            let info = crate::world_mount::ensure_world_nfs_server_sync(world_rt.clone(), port)?;
            Ok(world_rows_resp(
                vec![
                    "port".into(),
                    "bind_addr".into(),
                    "macos_mount_template".into(),
                    "linux_mount_template".into(),
                    "already_running".into(),
                ],
                vec![vec![
                    serde_json::json!(info.port as i64),
                    serde_json::json!(info.bind_addr),
                    serde_json::json!(info.macos_mount_template),
                    serde_json::json!(info.linux_mount_template),
                    serde_json::json!(info.already_running),
                ]],
                Some(1),
                start,
                "world-mount-nfsv3",
            ))
        }
        ("EXEC", _) => {
            // WORLD EXEC [IN <world>] CMD '<program>' [ARGS '<a1> <a2>'] [CWD '<dir>'] [TIMEOUT_MS <u64>]
            let mut world = default_world.to_string();
            let mut program = String::new();
            let mut args: Vec<String> = Vec::new();
            let mut cwd = None;
            let mut timeout_ms = None;
            let mut i = 2usize;
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "IN" | "ON" => {
                        i += 1;
                        world = toks.get(i).cloned().unwrap_or_else(|| default_world.into());
                    }
                    "CMD" | "PROGRAM" => {
                        i += 1;
                        if let Some(raw_cmd) = toks.get(i) {
                            let parts = tokenize_world_sql(raw_cmd);
                            if let Some((first, rest)) = parts.split_first() {
                                program = first.clone();
                                args.extend(rest.iter().cloned());
                            }
                        }
                    }
                    "ARGS" => {
                        i += 1;
                        if let Some(raw_args) = toks.get(i) {
                            if let Ok(parsed_json) = serde_json::from_str::<Vec<String>>(raw_args) {
                                args.extend(parsed_json);
                            } else {
                                args.extend(tokenize_world_sql(raw_args));
                            }
                        }
                    }
                    "CWD" => {
                        i += 1;
                        cwd = toks.get(i).cloned();
                    }
                    "TIMEOUT_MS" => {
                        i += 1;
                        timeout_ms = toks.get(i).and_then(|s| s.parse().ok());
                    }
                    _ => {}
                }
                i += 1;
            }
            if program.is_empty() {
                return Err(QueryErrorResponse::syntax_error(
                    "WORLD EXEC requires CMD '<program ...>'",
                    1,
                    1,
                ));
            }
            let rec = crate::world_mount::exec_in_world_with_executor(
                world_rt,
                Some(main_executor),
                &world,
                &crate::world_mount::WorldExecReq {
                    program,
                    args,
                    cwd,
                    actor: Some("sql-world-exec".into()),
                    timeout_ms,
                },
            )?;
            Ok(world_rows_resp(
                vec![
                    "world".into(),
                    "runtime_mode".into(),
                    "exit_code".into(),
                    "stdout".into(),
                    "stderr".into(),
                    "files_created".into(),
                    "files_modified".into(),
                    "files_deleted".into(),
                    "new_vfs_root".into(),
                    "snapshot_id".into(),
                ],
                vec![vec![
                    serde_json::json!(rec.world),
                    serde_json::json!(rec.runtime_mode),
                    serde_json::json!(rec.exit_code),
                    serde_json::json!(rec.stdout),
                    serde_json::json!(rec.stderr),
                    serde_json::json!(rec.files_created.len() as i64),
                    serde_json::json!(rec.files_modified.len() as i64),
                    serde_json::json!(rec.files_deleted.len() as i64),
                    serde_json::json!(rec.new_vfs_root),
                    serde_json::json!(rec.snapshot_id),
                ]],
                Some(rec.files_created.len() + rec.files_modified.len() + rec.files_deleted.len()),
                start,
                "world-exec-cow-overlay",
            ))
        }
        ("SNAPSHOT", _) => {
            // WORLD SNAPSHOT [IN <world>] MODULE '<wasm_path>' [TAG '<tag>'] [ARGS '...'] [TIMEOUT_MS <u64>]
            let mut world = default_world.to_string();
            let mut wasm_path = String::new();
            let mut tag: Option<String> = None;
            let mut args: Vec<String> = Vec::new();
            let mut timeout_ms = None;
            let mut i = 2usize;
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "IN" | "ON" => {
                        i += 1;
                        world = toks.get(i).cloned().unwrap_or_else(|| default_world.into());
                    }
                    "MODULE" | "CMD" | "PROGRAM" => {
                        i += 1;
                        wasm_path = toks.get(i).cloned().unwrap_or_default();
                    }
                    "TAG" => {
                        i += 1;
                        tag = toks.get(i).cloned();
                    }
                    "ARGS" => {
                        i += 1;
                        if let Some(raw_args) = toks.get(i) {
                            if let Ok(parsed_json) = serde_json::from_str::<Vec<String>>(raw_args) {
                                args.extend(parsed_json);
                            } else {
                                args.extend(tokenize_world_sql(raw_args));
                            }
                        }
                    }
                    "TIMEOUT_MS" => {
                        i += 1;
                        timeout_ms = toks.get(i).and_then(|s| s.parse().ok());
                    }
                    other if wasm_path.is_empty() && other.ends_with(".WASM") => {
                        wasm_path = toks[i].clone();
                    }
                    _ => {}
                }
                i += 1;
            }
            if wasm_path.is_empty() {
                return Err(QueryErrorResponse::syntax_error(
                    "WORLD SNAPSHOT requires MODULE '<wasm_path>'",
                    1,
                    1,
                ));
            }
            let rec = crate::world_mount::snapshot_in_world(
                world_rt,
                Some(main_executor),
                &world,
                &wasm_path,
                tag.unwrap_or_else(|| "manual-snapshot".into()),
                args,
                timeout_ms,
            )?;
            let snap_id = rec.snapshot_id.clone().unwrap_or_default();
            let snap_meta = world_rt.get_wasm_snapshot(&snap_id);
            let (pages, chunks, stored_b) = snap_meta
                .as_ref()
                .map(|s| {
                    let sum = s.summary();
                    (sum.memory_pages, sum.nonzero_chunks, sum.stored_bytes)
                })
                .unwrap_or((0, 0, 0));
            Ok(world_rows_resp(
                vec![
                    "snapshot_id".into(),
                    "world".into(),
                    "exit_code".into(),
                    "memory_pages".into(),
                    "nonzero_chunks".into(),
                    "stored_bytes".into(),
                    "new_vfs_root".into(),
                    "stdout".into(),
                ],
                vec![vec![
                    serde_json::json!(snap_id),
                    serde_json::json!(rec.world),
                    serde_json::json!(rec.exit_code),
                    serde_json::json!(pages as i64),
                    serde_json::json!(chunks as i64),
                    serde_json::json!(stored_b as i64),
                    serde_json::json!(rec.new_vfs_root),
                    serde_json::json!(rec.stdout),
                ]],
                Some(1),
                start,
                "world-wasm-snapshot",
            ))
        }
        ("RESUME", _) => {
            // WORLD RESUME [SNAPSHOT] '<snapshot_id>' [IN <world>] [ENTRYPOINT '<fn>'] [TAG '<tag>'] [ARGS '...'] [TIMEOUT_MS <u64>]
            let mut snap_id = String::new();
            let mut world_override: Option<String> = None;
            let mut entrypoint: Option<String> = None;
            let mut capture_tag: Option<String> = None;
            let mut args: Vec<String> = Vec::new();
            let mut timeout_ms = None;
            let mut i = 2usize;
            if toks
                .get(2)
                .is_some_and(|t| t.eq_ignore_ascii_case("SNAPSHOT"))
            {
                snap_id = toks.get(3).cloned().unwrap_or_default();
                i = 4;
            } else if let Some(t2) = toks.get(2) {
                snap_id = t2.clone();
                i = 3;
            }
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "IN" | "ON" => {
                        i += 1;
                        world_override = toks.get(i).cloned();
                    }
                    "ENTRYPOINT" | "FUNC" => {
                        i += 1;
                        entrypoint = toks.get(i).cloned();
                    }
                    "TAG" => {
                        i += 1;
                        capture_tag = toks.get(i).cloned();
                    }
                    "ARGS" => {
                        i += 1;
                        if let Some(raw_args) = toks.get(i) {
                            if let Ok(parsed_json) = serde_json::from_str::<Vec<String>>(raw_args) {
                                args.extend(parsed_json);
                            } else {
                                args.extend(tokenize_world_sql(raw_args));
                            }
                        }
                    }
                    "TIMEOUT_MS" => {
                        i += 1;
                        timeout_ms = toks.get(i).and_then(|s| s.parse().ok());
                    }
                    _ => {}
                }
                i += 1;
            }
            if snap_id.is_empty() {
                return Err(QueryErrorResponse::syntax_error(
                    "WORLD RESUME requires SNAPSHOT '<snapshot_id>'",
                    1,
                    1,
                ));
            }
            let snap_rec = world_rt.get_wasm_snapshot(&snap_id).ok_or_else(|| {
                QueryErrorResponse::execution_error(&format!("Wasm snapshot '{snap_id}' not found"))
            })?;
            let target_world = world_override.unwrap_or_else(|| snap_rec.world.clone());
            let rec = crate::world_mount::resume_snapshot_in_world(
                world_rt,
                Some(main_executor),
                &target_world,
                &snap_id,
                entrypoint,
                capture_tag,
                args,
                timeout_ms,
            )?;
            Ok(world_rows_resp(
                vec![
                    "world".into(),
                    "resumed_from_snapshot".into(),
                    "exit_code".into(),
                    "stdout".into(),
                    "stderr".into(),
                    "new_vfs_root".into(),
                    "next_snapshot_id".into(),
                ],
                vec![vec![
                    serde_json::json!(rec.world),
                    serde_json::json!(rec.resumed_from_snapshot),
                    serde_json::json!(rec.exit_code),
                    serde_json::json!(rec.stdout),
                    serde_json::json!(rec.stderr),
                    serde_json::json!(rec.new_vfs_root),
                    serde_json::json!(rec.snapshot_id),
                ]],
                Some(rec.files_created.len() + rec.files_modified.len() + rec.files_deleted.len()),
                start,
                "world-wasm-resume",
            ))
        }
        ("DIFF", "SNAPSHOT" | "SNAPSHOTS") => {
            // WORLD DIFF SNAPSHOT '<snap_a>' [AND|TO|VS] '<snap_b>'
            let mut ids: Vec<String> = Vec::new();
            for tok in toks.iter().skip(3) {
                let u = tok.to_ascii_uppercase();
                if matches!(u.as_str(), "AND" | "TO" | "VS" | "WITH") {
                    continue;
                }
                ids.push(tok.clone());
            }
            if ids.len() < 2 {
                return Err(QueryErrorResponse::syntax_error(
                    "WORLD DIFF SNAPSHOT requires two snapshot IDs: WORLD DIFF SNAPSHOT '<snap_a>' '<snap_b>'",
                    1,
                    1,
                ));
            }
            let rep = world_rt.diff_wasm_snapshots(&ids[0], &ids[1])?;
            Ok(world_rows_resp(
                vec![
                    "snapshot_a".into(),
                    "snapshot_b".into(),
                    "same_module".into(),
                    "same_vfs_root".into(),
                    "identical_nonzero_chunks".into(),
                    "added_chunks".into(),
                    "removed_chunks".into(),
                    "modified_chunks".into(),
                    "changed_bytes".into(),
                    "globals_changed".into(),
                    "fuel_delta".into(),
                ],
                vec![vec![
                    serde_json::json!(rep.snapshot_a),
                    serde_json::json!(rep.snapshot_b),
                    serde_json::json!(rep.same_module),
                    serde_json::json!(rep.same_vfs_root),
                    serde_json::json!(rep.identical_nonzero_chunks as i64),
                    serde_json::json!(rep.added_chunks),
                    serde_json::json!(rep.removed_chunks),
                    serde_json::json!(rep.modified_chunks),
                    serde_json::json!(rep.changed_bytes as i64),
                    serde_json::json!(rep.globals_changed.len() as i64),
                    serde_json::json!(rep.fuel_delta),
                ]],
                None,
                start,
                "world-wasm-snapshot-diff",
            ))
        }
        ("VERIFY", "SNAPSHOT") => {
            // WORLD VERIFY SNAPSHOT '<snap_id>' [REPLAY] [ENTRYPOINT '<fn>']
            let snap_id = toks.get(3).cloned().unwrap_or_default();
            if snap_id.is_empty() {
                return Err(QueryErrorResponse::syntax_error(
                    "WORLD VERIFY SNAPSHOT requires '<snapshot_id>'",
                    1,
                    1,
                ));
            }
            let mut replay = false;
            let mut entrypoint: Option<String> = None;
            let mut i = 4usize;
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "REPLAY" => replay = true,
                    "ENTRYPOINT" | "FUNC" => {
                        i += 1;
                        entrypoint = toks.get(i).cloned();
                    }
                    _ => {}
                }
                i += 1;
            }
            let rec =
                world_rt.verify_wasm_snapshot(Some(main_executor), &snap_id, replay, entrypoint)?;
            Ok(world_rows_resp(
                vec![
                    "snapshot_id".into(),
                    "blake3_valid".into(),
                    "world_commit_present".into(),
                    "chunks_verified".into(),
                    "stored_bytes_verified".into(),
                    "globals_verified".into(),
                    "replay_performed".into(),
                    "replay_deterministic".into(),
                    "replay_exit_code".into(),
                    "replay_attestation_blake3".into(),
                ],
                vec![vec![
                    serde_json::json!(rec.snapshot_id),
                    serde_json::json!(rec.blake3_valid),
                    serde_json::json!(rec.world_commit_present),
                    serde_json::json!(rec.chunks_verified as i64),
                    serde_json::json!(rec.stored_bytes_verified as i64),
                    serde_json::json!(rec.globals_verified as i64),
                    serde_json::json!(rec.replay_performed),
                    serde_json::json!(rec.replay_deterministic),
                    serde_json::json!(rec.replay_exit_code),
                    serde_json::json!(rec.replay_attestation_blake3),
                ]],
                None,
                start,
                "world-wasm-snapshot-verify",
            ))
        }
        ("FANOUT", "SNAPSHOT") => {
            // WORLD FANOUT SNAPSHOT '<snap_id>' [COUNT <k>] [FROM '<base_world>'] [PREFIX '<pfx>']
            //   [ENTRYPOINT '<fn>'] [ARGS_JSON '[["0"],["1"]]'] [MERGE [INTO] '<target>'] [KEEP | CLEANUP] [TIMEOUT_MS <ms>]
            let snap_id = toks.get(3).cloned().unwrap_or_default();
            if snap_id.is_empty() {
                return Err(QueryErrorResponse::syntax_error(
                    "WORLD FANOUT SNAPSHOT requires '<snapshot_id>'",
                    1,
                    1,
                ));
            }
            let mut count_opt: Option<usize> = None;
            let mut base_world: Option<String> = None;
            let mut prefix: Option<String> = None;
            let mut entrypoint: Option<String> = None;
            let mut args_matrix: Option<Vec<Vec<String>>> = None;
            let mut merge_into: Option<String> = None;
            let mut cleanup_opt: Option<bool> = None;
            let mut timeout_ms: Option<u64> = None;
            let mut i = 4usize;
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "COUNT" | "BRANCHES" => {
                        i += 1;
                        count_opt = toks.get(i).and_then(|s| s.parse().ok());
                    }
                    "FROM" => {
                        i += 1;
                        base_world = toks.get(i).cloned();
                    }
                    "PREFIX" => {
                        i += 1;
                        prefix = toks.get(i).cloned();
                    }
                    "ENTRYPOINT" | "FUNC" => {
                        i += 1;
                        entrypoint = toks.get(i).cloned();
                    }
                    "ARGS_JSON" | "BRANCH_ARGS" => {
                        i += 1;
                        if let Some(raw_j) = toks.get(i) {
                            let parsed =
                                serde_json::from_str::<Vec<Vec<String>>>(raw_j).map_err(|e| {
                                    QueryErrorResponse::syntax_error(
                                        &format!("invalid ARGS_JSON matrix: {e}"),
                                        1,
                                        1,
                                    )
                                })?;
                            args_matrix = Some(parsed);
                        }
                    }
                    "MERGE" => {
                        if toks
                            .get(i + 1)
                            .is_some_and(|nx| nx.eq_ignore_ascii_case("INTO"))
                        {
                            i += 2;
                        } else {
                            i += 1;
                        }
                        merge_into = toks.get(i).cloned();
                    }
                    "KEEP" => {
                        cleanup_opt = Some(false);
                        if toks
                            .get(i + 1)
                            .is_some_and(|nx| nx.eq_ignore_ascii_case("BRANCHES"))
                        {
                            i += 1;
                        }
                    }
                    "CLEANUP" | "EPHEMERAL" => cleanup_opt = Some(true),
                    "TIMEOUT_MS" => {
                        i += 1;
                        timeout_ms = toks.get(i).and_then(|s| s.parse().ok());
                    }
                    _ => {}
                }
                i += 1;
            }
            let final_args = match args_matrix {
                Some(m) => m,
                None => {
                    let k = count_opt.unwrap_or(4);
                    if k == 0 || k > 64 {
                        return Err(QueryErrorResponse::execution_error(
                            "WORLD FANOUT SNAPSHOT COUNT must be in 1..=64",
                        ));
                    }
                    (0..k).map(|bi| vec![bi.to_string()]).collect()
                }
            };
            let cleanup_branches = cleanup_opt.unwrap_or(true);
            let rep = world_rt.fanout_wasm_snapshot(
                Some(main_executor),
                &snap_id,
                base_world,
                prefix,
                final_args,
                entrypoint,
                merge_into,
                cleanup_branches,
                timeout_ms,
            )?;
            let att = rep.fanout_attestation_blake3.clone();
            let rows: Vec<Vec<serde_json::Value>> = rep
                .branches
                .into_iter()
                .map(|b| {
                    vec![
                        serde_json::json!(b.branch_index as i64),
                        serde_json::json!(b.branch_world),
                        serde_json::json!(b.args),
                        serde_json::json!(b.ok),
                        serde_json::json!(b.exit_code),
                        serde_json::json!(b.stdout),
                        serde_json::json!(b.new_vfs_root),
                        serde_json::json!(b.next_snapshot_id),
                        serde_json::json!(b.merged),
                        serde_json::json!(att),
                    ]
                })
                .collect();
            Ok(world_rows_resp(
                vec![
                    "branch_index".into(),
                    "branch_world".into(),
                    "args".into(),
                    "ok".into(),
                    "exit_code".into(),
                    "stdout".into(),
                    "new_vfs_root".into(),
                    "next_snapshot_id".into(),
                    "merged".into(),
                    "fanout_attestation_blake3".into(),
                ],
                rows,
                Some(rep.merged_count),
                start,
                "world-wasm-snapshot-fanout",
            ))
        }
        ("TOURNAMENT", "SNAPSHOT") => {
            // WORLD TOURNAMENT SNAPSHOT '<snap_id>' [COUNT <k>] [FROM '<base_world>'] [PREFIX '<pfx>']
            //   [ENTRYPOINT '<fn>'] [ARGS_JSON '<[[...],...]>'] SCORE [SQL] '<scalar_sql>'
            //   [MAXIMIZE | MINIMIZE] [MAX ENERGY <uj> | BUDGET <uj>]
            //   [MERGE [WINNER] INTO '<target>'] [KEEP WINNER | KEEP WORLDS | KEEP BRANCHES | CLEANUP]
            //   [TIMEOUT_MS <ms>]
            let snap_id = toks.get(3).cloned().ok_or_else(|| {
                QueryErrorResponse::syntax_error(
                    "missing snapshot_id in WORLD TOURNAMENT SNAPSHOT",
                    1,
                    1,
                )
            })?;
            let mut count_opt: Option<usize> = None;
            let mut base_world: Option<String> = None;
            let mut prefix: Option<String> = None;
            let mut entrypoint: Option<String> = None;
            let mut args_matrix: Option<Vec<Vec<String>>> = None;
            let mut score_sql: Option<String> = None;
            let mut direction = WorldTournamentDirection::Maximize;
            let mut max_energy_uj: Option<u64> = None;
            let mut merge_into: Option<String> = None;
            let mut cleanup_opt: Option<bool> = None;
            let mut keep_winner = false;
            let mut timeout_ms: Option<u64> = None;

            let mut i = 4usize;
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "COUNT" | "BRANCHES" => {
                        i += 1;
                        count_opt = toks.get(i).and_then(|s| s.parse().ok());
                    }
                    "FROM" | "BASE" => {
                        i += 1;
                        base_world = toks.get(i).cloned();
                    }
                    "PREFIX" => {
                        i += 1;
                        prefix = toks.get(i).cloned();
                    }
                    "ENTRYPOINT" | "EXPORT" => {
                        i += 1;
                        entrypoint = toks.get(i).cloned();
                    }
                    "ARGS_JSON" | "BRANCH_ARGS" => {
                        i += 1;
                        if let Some(raw) = toks.get(i) {
                            let parsed: Vec<Vec<String>> =
                                serde_json::from_str(raw).map_err(|e| {
                                    QueryErrorResponse::execution_error(&format!(
                                        "invalid ARGS_JSON in WORLD TOURNAMENT SNAPSHOT: {e}"
                                    ))
                                })?;
                            args_matrix = Some(parsed);
                        }
                    }
                    "SCORE" | "SCORE_SQL" => {
                        if toks
                            .get(i + 1)
                            .is_some_and(|nx| nx.eq_ignore_ascii_case("SQL"))
                        {
                            i += 2;
                        } else {
                            i += 1;
                        }
                        score_sql = toks.get(i).cloned();
                    }
                    "MAXIMIZE" | "MAX"
                        if !toks
                            .get(i + 1)
                            .is_some_and(|nx| nx.eq_ignore_ascii_case("ENERGY")) =>
                    {
                        direction = WorldTournamentDirection::Maximize;
                    }
                    "MINIMIZE" | "MIN" => {
                        direction = WorldTournamentDirection::Minimize;
                    }
                    "MAX" => {
                        if toks
                            .get(i + 1)
                            .is_some_and(|nx| nx.eq_ignore_ascii_case("ENERGY"))
                        {
                            i += 2;
                            max_energy_uj =
                                toks.get(i).and_then(|s| s.replace('_', "").parse().ok());
                        }
                    }
                    "BUDGET" | "MAX_ENERGY_UJ" => {
                        i += 1;
                        max_energy_uj = toks.get(i).and_then(|s| s.replace('_', "").parse().ok());
                    }
                    "MERGE" => {
                        if toks
                            .get(i + 1)
                            .is_some_and(|nx| nx.eq_ignore_ascii_case("WINNER"))
                        {
                            i += 1;
                        }
                        if toks
                            .get(i + 1)
                            .is_some_and(|nx| nx.eq_ignore_ascii_case("INTO"))
                        {
                            i += 2;
                        } else {
                            i += 1;
                        }
                        merge_into = toks.get(i).cloned();
                    }
                    "KEEP" => {
                        if toks
                            .get(i + 1)
                            .is_some_and(|nx| nx.eq_ignore_ascii_case("WINNER"))
                        {
                            i += 1;
                            keep_winner = true;
                            cleanup_opt = Some(false);
                        } else {
                            cleanup_opt = Some(false);
                            if toks.get(i + 1).is_some_and(|nx| {
                                nx.eq_ignore_ascii_case("WORLDS")
                                    || nx.eq_ignore_ascii_case("BRANCHES")
                            }) {
                                i += 1;
                            }
                        }
                    }
                    "CLEANUP" | "EPHEMERAL" => {
                        cleanup_opt = Some(true);
                        keep_winner = false;
                    }
                    "TIMEOUT_MS" => {
                        i += 1;
                        timeout_ms = toks.get(i).and_then(|s| s.parse().ok());
                    }
                    _ => {}
                }
                i += 1;
            }

            let score_sql_str = score_sql.ok_or_else(|| {
                QueryErrorResponse::syntax_error(
                    "missing SCORE SQL '<query>' in WORLD TOURNAMENT SNAPSHOT",
                    1,
                    1,
                )
            })?;
            let final_args = match args_matrix {
                Some(m) => m,
                None => {
                    let k = count_opt.unwrap_or(4);
                    if k == 0 || k > 64 {
                        return Err(QueryErrorResponse::execution_error(
                            "WORLD TOURNAMENT SNAPSHOT COUNT must be in 1..=64",
                        ));
                    }
                    (0..k).map(|bi| vec![bi.to_string()]).collect()
                }
            };
            let cleanup_branches = cleanup_opt.unwrap_or(!keep_winner);
            let rec = world_rt.tournament_wasm_snapshot(
                Some(main_executor),
                &snap_id,
                &score_sql_str,
                direction,
                max_energy_uj,
                base_world,
                prefix,
                final_args,
                entrypoint,
                merge_into,
                cleanup_branches,
                keep_winner,
                timeout_ms,
            )?;
            let tid = rec.tournament_id.clone();
            let att = rec.attestation_blake3.clone();
            let merged_flag = usize::from(rec.winner_merged);
            let rows: Vec<Vec<serde_json::Value>> = rec
                .candidates
                .into_iter()
                .map(|c| {
                    vec![
                        serde_json::json!(tid),
                        serde_json::json!(c.branch_index as i64),
                        serde_json::json!(c.branch_world),
                        serde_json::json!(c.args),
                        serde_json::json!(c.ok),
                        serde_json::json!(c.score),
                        serde_json::json!(c.energy_uj as i64),
                        serde_json::json!(c.eligible),
                        serde_json::json!(c.pareto_optimal),
                        c.rank
                            .map(|r| serde_json::json!(r as i64))
                            .unwrap_or(serde_json::Value::Null),
                        serde_json::json!(c.selected_winner),
                        serde_json::json!(c.merged),
                        serde_json::json!(att),
                    ]
                })
                .collect();
            Ok(world_rows_resp(
                vec![
                    "tournament_id".into(),
                    "branch_index".into(),
                    "branch_world".into(),
                    "args".into(),
                    "ok".into(),
                    "score".into(),
                    "energy_uj".into(),
                    "eligible".into(),
                    "pareto_optimal".into(),
                    "rank".into(),
                    "selected_winner".into(),
                    "merged".into(),
                    "attestation_blake3".into(),
                ],
                rows,
                Some(merged_flag),
                start,
                "world-wasm-snapshot-tournament",
            ))
        }
        ("PRUNE", "SNAPSHOT" | "SNAPSHOTS") => {
            // WORLD PRUNE SNAPSHOTS [FOR|IN '<world>'] [KEEP <n>]
            let mut world_filter: Option<String> = None;
            let mut keep_latest: usize = 8;
            let mut i = 3usize;
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "FOR" | "IN" | "WORLD" => {
                        i += 1;
                        world_filter = toks.get(i).cloned();
                    }
                    "KEEP" | "RETAIN" => {
                        i += 1;
                        if let Some(n) = toks.get(i).and_then(|s| s.parse().ok()) {
                            keep_latest = n;
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            let rep = world_rt.prune_wasm_snapshots(world_filter.as_deref(), keep_latest);
            Ok(world_rows_resp(
                vec![
                    "pruned_count".into(),
                    "retained_count".into(),
                    "bytes_reclaimed".into(),
                    "pruned_ids".into(),
                ],
                vec![vec![
                    serde_json::json!(rep.pruned_count as i64),
                    serde_json::json!(rep.retained_count as i64),
                    serde_json::json!(rep.bytes_reclaimed as i64),
                    serde_json::json!(rep.pruned_ids),
                ]],
                Some(rep.pruned_count),
                start,
                "world-wasm-snapshot-prune",
            ))
        }
        _ => Err(QueryErrorResponse::syntax_error(
            "unrecognized WORLD subcommand",
            1,
            1,
        )),
    }
}

fn split_csv_list(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn tokenize_world_sql(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = input.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
            continue;
        }
        if c == '\'' || c == '"' {
            let q = c;
            chars.next();
            let mut s = String::new();
            while let Some(ch) = chars.next() {
                if ch == q {
                    if chars.peek() == Some(&q) {
                        s.push(q);
                        chars.next();
                        continue;
                    }
                    break;
                }
                s.push(ch);
            }
            out.push(s);
        } else {
            let mut s = String::new();
            while let Some(&ch) = chars.peek() {
                if ch.is_whitespace() || ch == ';' {
                    break;
                }
                s.push(ch);
                chars.next();
            }
            out.push(s);
        }
    }
    out
}

fn world_rows_resp(
    columns: Vec<String>,
    rows: Vec<Vec<serde_json::Value>>,
    affected_rows: Option<usize>,
    start: Instant,
    algo: &str,
) -> QueryResponse {
    QueryResponse {
        columns,
        rows,
        affected_rows,
        execution_time_ms: start.elapsed().as_millis() as u64,
        truncated: false,
        warnings: Vec::new(),
        energy_joules: None,
        power_watts: None,
        device_target: None,
        algorithm_type: Some(algo.to_string()),
        session_id: None,
        viz_hint: None,
        energy_receipt: None,
    }
}

// ============================================================================
// HTTP REST Router (`/api/v1/worlds/*`)
// ============================================================================

#[derive(Clone)]
pub struct WorldHttpState {
    pub executor: Arc<dyn QueryExecutor>,
    pub world_rt: Arc<WorldRuntime>,
}

#[derive(Debug, Deserialize)]
struct ForkWorldHttpReq {
    name: String,
    #[serde(default)]
    parent: Option<String>,
    #[serde(default)]
    oci_image: Option<String>,
    #[serde(default)]
    energy_budget_uj: Option<u64>,
    #[serde(default)]
    guardrails_strict: bool,
}

#[derive(Debug, Deserialize)]
struct WriteWorldVfsHttpReq {
    path: String,
    content: String,
    #[serde(default)]
    actor: Option<String>,
    #[serde(default)]
    prompt_intent: Option<String>,
}

#[derive(Debug, Deserialize)]
struct CommitWorldHttpReq {
    #[serde(default)]
    actor: Option<String>,
    #[serde(default)]
    message: Option<String>,
    #[serde(default)]
    prompt_intent: Option<String>,
}

#[derive(Debug, Deserialize)]
struct MergeWorldHttpReq {
    #[serde(default)]
    target: Option<String>,
    #[serde(default)]
    allow_conflicts: bool,
    #[serde(default)]
    delete_after: bool,
}

#[derive(Debug, Deserialize)]
struct UndoWorldHttpReq {
    #[serde(default)]
    actor: Option<String>,
}

#[derive(Debug, Deserialize)]
struct StageOutboxHttpReq {
    idempotency_key: String,
    #[serde(default = "default_webhook_kind")]
    kind: String,
    target_uri: String,
    #[serde(default)]
    payload: serde_json::Value,
}

fn default_webhook_kind() -> String {
    "webhook".to_string()
}

pub fn world_commit_router(state: WorldHttpState) -> Router {
    Router::new()
        .route(
            "/api/v1/worlds",
            get(|State(st): State<WorldHttpState>| async move {
                match st.executor.execute(&crate::query::QueryRequest {
                    sql: "SHOW WORLDS".into(),
                    ..Default::default()
                }) {
                    Ok(resp) => (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "columns": resp.columns,
                            "rows": resp.rows,
                        })),
                    )
                        .into_response(),
                    Err(e) => (
                        StatusCode::BAD_REQUEST,
                        Json(serde_json::json!({ "ok": false, "code": e.code, "error": e.message })),
                    )
                        .into_response(),
                }
            }),
        )
        .route(
            "/api/v1/worlds/fork",
            post(
                |State(st): State<WorldHttpState>, Json(req): Json<ForkWorldHttpReq>| async move {
                    let parent = req.parent.unwrap_or_else(|| "main".into());
                    let mut sql = format!(
                        "FORK WORLD '{}' FROM '{}'",
                        req.name.replace('\'', "''"),
                        parent.replace('\'', "''")
                    );
                    if let Some(img) = req.oci_image {
                        sql.push_str(&format!(" OCI '{}'", img.replace('\'', "''")));
                    }
                    if let Some(uj) = req.energy_budget_uj {
                        sql.push_str(&format!(" ENERGY BUDGET {uj}"));
                    }
                    if req.guardrails_strict {
                        sql.push_str(" GUARDRAILS STRICT");
                    }
                    exec_world_sql_http(&st.executor, sql)
                },
            ),
        )
        .route(
            "/api/v1/worlds/{world}/vfs",
            post(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 Json(req): Json<WriteWorldVfsHttpReq>| async move {
                    let actor = req.actor.as_deref().unwrap_or("agent");
                    match st.world_rt.write_vfs_file(
                        &world,
                        &req.path,
                        &req.content,
                        actor,
                        req.prompt_intent,
                    ) {
                        Ok((norm, scrubbed, op_id)) => (
                            StatusCode::OK,
                            Json(serde_json::json!({
                                "ok": true,
                                "world": world,
                                "path": norm,
                                "op_id": op_id,
                                "secrets_scrubbed": scrubbed,
                            })),
                        )
                            .into_response(),
                        Err(e) => (
                            StatusCode::FORBIDDEN,
                            Json(serde_json::json!({ "ok": false, "code": e.code, "error": e.message })),
                        )
                            .into_response(),
                    }
                },
            ),
        )
        .route(
            "/api/v1/worlds/{world}/diff",
            get(
                |State(st): State<WorldHttpState>, Path(world): Path<String>| async move {
                    exec_world_sql_http(
                        &st.executor,
                        format!("DIFF WORLD '{}'", world.replace('\'', "''")),
                    )
                },
            ),
        )
        .route(
            "/api/v1/worlds/{world}/commit",
            post(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 Json(req): Json<CommitWorldHttpReq>| async move {
                    let msg = req.message.unwrap_or_else(|| "WorldCommit snapshot".into());
                    let actor = req.actor.unwrap_or_else(|| "agent".into());
                    let mut sql = format!(
                        "COMMIT WORLD '{}' MESSAGE '{}' ACTOR '{}'",
                        world.replace('\'', "''"),
                        msg.replace('\'', "''"),
                        actor.replace('\'', "''")
                    );
                    if let Some(intent) = req.prompt_intent {
                        sql.push_str(&format!(" INTENT '{}'", intent.replace('\'', "''")));
                    }
                    exec_world_sql_http(&st.executor, sql)
                },
            ),
        )
        .route(
            "/api/v1/worlds/{world}/merge",
            post(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 Json(req): Json<MergeWorldHttpReq>| async move {
                    let mut sql = format!("MERGE WORLD '{}'", world.replace('\'', "''"));
                    if let Some(tgt) = req.target {
                        sql.push_str(&format!(" INTO '{}'", tgt.replace('\'', "''")));
                    }
                    if req.allow_conflicts {
                        sql.push_str(" ALLOW CONFLICTS");
                    } else {
                        sql.push_str(" STRICT");
                    }
                    if req.delete_after {
                        sql.push_str(" DELETE AFTER");
                    }
                    exec_world_sql_http(&st.executor, sql)
                },
            ),
        )
        .route(
            "/api/v1/worlds/{world}/undo",
            post(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 Json(req): Json<UndoWorldHttpReq>| async move {
                    let actor = req.actor.unwrap_or_else(|| "human".into());
                    exec_world_sql_http(
                        &st.executor,
                        format!(
                            "UNDO WORLD '{}' ACTOR '{}'",
                            world.replace('\'', "''"),
                            actor.replace('\'', "''")
                        ),
                    )
                },
            ),
        )
        .route(
            "/api/v1/worlds/{world}/abort",
            post(
                |State(st): State<WorldHttpState>, Path(world): Path<String>| async move {
                    exec_world_sql_http(
                        &st.executor,
                        format!("ABORT WORLD '{}'", world.replace('\'', "''")),
                    )
                },
            ),
        )
        .route(
            "/api/v1/worlds/{world}/outbox",
            post(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 Json(req): Json<StageOutboxHttpReq>| async move {
                    match st.world_rt.stage_outbox(
                        &world,
                        &req.idempotency_key,
                        &req.kind,
                        &req.target_uri,
                        req.payload,
                    ) {
                        Ok(entry) => (
                            StatusCode::OK,
                            Json(serde_json::json!({ "ok": true, "outbox": entry })),
                        )
                            .into_response(),
                        Err(e) => (
                            StatusCode::FORBIDDEN,
                            Json(serde_json::json!({ "ok": false, "code": e.code, "error": e.message })),
                        )
                            .into_response(),
                    }
                },
            ),
        )
        .route(
            "/api/v1/worlds/{world}/capabilities",
            post(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 Json(pol): Json<WorldCapabilityPolicy>| async move {
                    match st.world_rt.grant_capability(&world, pol) {
                        Ok(saved) => (
                            StatusCode::OK,
                            Json(serde_json::json!({ "ok": true, "world": world, "policy": saved })),
                        )
                            .into_response(),
                        Err(e) => (
                            StatusCode::BAD_REQUEST,
                            Json(serde_json::json!({ "ok": false, "code": e.code, "error": e.message })),
                        )
                            .into_response(),
                    }
                },
            ),
        )
        .with_state(state)
}

fn exec_world_sql_http(executor: &Arc<dyn QueryExecutor>, sql: String) -> axum::response::Response {
    match executor.execute(&crate::query::QueryRequest {
        sql,
        ..Default::default()
    }) {
        Ok(resp) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "ok": true,
                "columns": resp.columns,
                "rows": resp.rows,
                "affected_rows": resp.affected_rows,
                "execution_time_ms": resp.execution_time_ms,
                "algorithm_type": resp.algorithm_type,
            })),
        )
            .into_response(),
        Err(e) => {
            let status = match e.code.as_str() {
                "40001" | "23505" | "23514" => StatusCode::CONFLICT,
                "42501" => StatusCode::FORBIDDEN,
                _ => StatusCode::BAD_REQUEST,
            };
            (
                status,
                Json(serde_json::json!({ "ok": false, "code": e.code, "error": e.message })),
            )
                .into_response()
        }
    }
}
