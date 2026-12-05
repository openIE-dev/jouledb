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
    extract::{DefaultBodyLimit, Path, Query, State},
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post, put},
};
use base64::Engine as _;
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
    pub fork_lore_manifests: Arc<BTreeMap<String, crate::lore_world::FragmentedFileManifest>>,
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
    lore_engine: Arc<crate::lore_world::LoreWorldEngine>,
    world_file_lineage: RwLock<HashMap<(String, String), HashSet<String>>>,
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
                fork_lore_manifests: Arc::new(BTreeMap::new()),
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
            lore_engine: Arc::new(crate::lore_world::LoreWorldEngine::new()),
            world_file_lineage: RwLock::new(HashMap::new()),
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

    pub fn lore(&self) -> &Arc<crate::lore_world::LoreWorldEngine> {
        &self.lore_engine
    }

    fn current_file_blake3(&self, world: &str, norm_path: &str) -> Option<String> {
        if let Some(mf) = self.lore_engine.stat_manifest(world, norm_path) {
            return Some(mf.root_address.blake3_hex);
        }
        if let Ok(Some(bytes)) = self.agentfs.read_file(world, norm_path) {
            return Some(blake3::hash(&bytes).to_hex().to_string());
        }
        None
    }

    fn record_world_file_lineage(&self, world: &str, norm_path: &str, blake3_hex: &str) {
        if let Ok(mut map) = self.world_file_lineage.write() {
            map.entry((world.to_string(), norm_path.to_string()))
                .or_default()
                .insert(blake3_hex.to_string());
        }
    }

    /// Acquire a causal `SuccessorLock` (`LEP 2026-06-19`) on `path` inside `world`'s `LockScope`.
    pub fn acquire_world_lock(
        &self,
        world: &str,
        path: &str,
        actor: &str,
        ttl_ms: Option<u64>,
    ) -> Result<crate::lore_world::SuccessorLockLease, QueryErrorResponse> {
        if !self.has_world(world) {
            return Err(QueryErrorResponse::execution_error(&format!(
                "world '{world}' not found"
            )));
        }
        let norm = self.check_vfs_capability(world, path)?;
        let cur_b3 = self.current_file_blake3(world, &norm);
        let mut lineage = self
            .world_file_lineage
            .read()
            .ok()
            .and_then(|m| m.get(&(world.to_string(), norm.clone())).cloned())
            .unwrap_or_default();
        if let Some(ref b3) = cur_b3 {
            lineage.insert(b3.clone());
        }
        self.lore_engine.acquire_successor_lock(
            world,
            &norm,
            actor,
            ttl_ms,
            cur_b3.as_deref(),
            &lineage,
        )
    }

    pub fn release_world_lock(
        &self,
        world: &str,
        path: &str,
        force: bool,
    ) -> Result<bool, QueryErrorResponse> {
        if !self.has_world(world) && !force {
            return Err(QueryErrorResponse::execution_error(&format!(
                "world '{world}' not found"
            )));
        }
        let norm = self.check_vfs_capability(world, path)?;
        self.lore_engine.release_successor_lock(world, &norm, force)
    }

    /// Ingest a binary or sparse blob via `LoreWorldEngine` (`FastCDC` / `Fixed` + zero-`Hole` runs).
    pub fn put_chunked_blob(
        &self,
        world: &str,
        path: &str,
        data: &[u8],
        strategy: crate::lore_world::ChunkStrategy,
        actor: &str,
        explicit_unmergeable: Option<bool>,
    ) -> Result<crate::lore_world::PutChunkedBlobReceipt, QueryErrorResponse> {
        if !self.has_world(world) {
            return Err(QueryErrorResponse::execution_error(&format!(
                "world '{world}' not found"
            )));
        }
        let norm = self.check_vfs_capability(world, path)?;
        let _ = self.agentfs.delete_file(world, &norm);
        let receipt = self.lore_engine.put_blob_in_world(
            world,
            &norm,
            data,
            strategy,
            actor,
            explicit_unmergeable,
        )?;
        self.record_world_file_lineage(world, &norm, &receipt.root_address.blake3_hex);
        Ok(receipt)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn put_sparse_blob(
        &self,
        world: &str,
        path: &str,
        logical_size: u64,
        extents: &[crate::lore_world::SparseDataExtent<'_>],
        strategy: crate::lore_world::ChunkStrategy,
        actor: &str,
        explicit_unmergeable: Option<bool>,
    ) -> Result<crate::lore_world::PutChunkedBlobReceipt, QueryErrorResponse> {
        if !self.has_world(world) {
            return Err(QueryErrorResponse::execution_error(&format!(
                "world '{world}' not found"
            )));
        }
        let norm = self.check_vfs_capability(world, path)?;
        let _ = self.agentfs.delete_file(world, &norm);
        let receipt = self.lore_engine.put_sparse_extents_in_world(
            world,
            &norm,
            logical_size,
            extents,
            strategy,
            actor,
            explicit_unmergeable,
        )?;
        self.record_world_file_lineage(world, &norm, &receipt.root_address.blake3_hex);
        Ok(receipt)
    }

    /// Stat an effective file across ephemeral `WorldLayer`s -> local `LoreWorldEngine` / `JouleAgentFs` -> committed `WorldLink`s!
    pub fn stat_effective_file(&self, world: &str, norm_path: &str) -> Option<(u64, u64)> {
        self.stat_effective_file_depth(world, norm_path, 0)
    }

    fn stat_effective_file_depth(
        &self,
        world: &str,
        norm_path: &str,
        depth: usize,
    ) -> Option<(u64, u64)> {
        if depth >= crate::lore_world::MAX_COMPOSITION_DEPTH {
            return None;
        }
        for layer in self.lore_engine.layers_for_world(world) {
            if let Some(mapped) = crate::lore_world::LoreWorldEngine::remap_prefix_path(
                &layer.mount_prefix,
                &layer.source_prefix,
                norm_path,
            ) && let Some(st) =
                self.stat_effective_file_depth(&layer.source_world, &mapped, depth + 1)
            {
                return Some(st);
            }
        }
        if let Some(mf) = self.lore_engine.stat_manifest(world, norm_path) {
            return Some((mf.logical_size, mf.modified_at_ms));
        }
        if let Ok(Some(st)) = self.agentfs.stat_file(world, norm_path) {
            return Some((st.size_bytes as u64, st.modified_at_ms));
        }
        let mut links = self.lore_engine.links_for_world(world);
        links.sort_by(|a, b| b.mount_prefix.len().cmp(&a.mount_prefix.len()));
        for link in links {
            if let Some(mapped) = crate::lore_world::LoreWorldEngine::remap_prefix_path(
                &link.mount_prefix,
                &link.source_prefix,
                norm_path,
            ) && let Some(st) =
                self.stat_effective_file_depth(&link.target_world, &mapped, depth + 1)
            {
                return Some(st);
            }
        }
        None
    }

    /// $O(\log N)$ sparse byte-range read across `WorldLayer` -> `LoreWorldEngine` -> `JouleAgentFs` -> `WorldLink`!
    pub fn read_effective_range(
        &self,
        world: &str,
        path: &str,
        offset: u64,
        len: usize,
    ) -> Result<Option<(Vec<u8>, u64)>, QueryErrorResponse> {
        if !self.has_world(world) {
            return Err(QueryErrorResponse::execution_error(&format!(
                "world '{world}' not found"
            )));
        }
        let norm = self.check_vfs_capability(world, path)?;
        self.read_effective_range_depth(world, &norm, offset, len, 0)
    }

    fn read_effective_range_depth(
        &self,
        world: &str,
        norm_path: &str,
        offset: u64,
        len: usize,
        depth: usize,
    ) -> Result<Option<(Vec<u8>, u64)>, QueryErrorResponse> {
        if depth >= crate::lore_world::MAX_COMPOSITION_DEPTH {
            return Ok(None);
        }
        for layer in self.lore_engine.layers_for_world(world) {
            if let Some(mapped) = crate::lore_world::LoreWorldEngine::remap_prefix_path(
                &layer.mount_prefix,
                &layer.source_prefix,
                norm_path,
            ) && let Some(hit) = self.read_effective_range_depth(
                &layer.source_world,
                &mapped,
                offset,
                len,
                depth + 1,
            )? {
                return Ok(Some(hit));
            }
        }
        if let Some(hit) = self
            .lore_engine
            .read_manifest_range(world, norm_path, offset, len)?
        {
            return Ok(Some(hit));
        }
        if let Some(bytes) = self
            .agentfs
            .read_file(world, norm_path)
            .map_err(|e| sqlstate_err("53200", e.to_string()))?
        {
            let total = bytes.len() as u64;
            let start = (offset as usize).min(bytes.len());
            let end = start.saturating_add(len).min(bytes.len());
            return Ok(Some((bytes[start..end].to_vec(), total)));
        }
        let mut links = self.lore_engine.links_for_world(world);
        links.sort_by(|a, b| b.mount_prefix.len().cmp(&a.mount_prefix.len()));
        for link in links {
            if let Some(mapped) = crate::lore_world::LoreWorldEngine::remap_prefix_path(
                &link.mount_prefix,
                &link.source_prefix,
                norm_path,
            ) && let Some(hit) = self.read_effective_range_depth(
                &link.target_world,
                &mapped,
                offset,
                len,
                depth + 1,
            )? {
                return Ok(Some(hit));
            }
        }
        Ok(None)
    }

    /// Collect effective file paths visible in `world` (including `WorldLayer`s and `WorldLink`s),
    /// optionally filtered by `world`'s inbound sparse `.lore/view` rules.
    pub fn list_effective_paths(&self, world: &str, apply_view: bool) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        self.collect_effective_paths_depth(world, &mut out, 0);
        if apply_view {
            out.retain(|p| self.lore_engine.is_path_in_view(world, p));
        }
        out
    }

    fn collect_effective_paths_depth(&self, world: &str, out: &mut BTreeSet<String>, depth: usize) {
        if depth >= crate::lore_world::MAX_COMPOSITION_DEPTH {
            return;
        }
        if let Ok(files) = self.agentfs.list_files(world, "/") {
            for f in files {
                out.insert(f.path);
            }
        }
        for mf in self.lore_engine.list_manifests_for_world(world) {
            out.insert(mf.path);
        }
        for link in self.lore_engine.links_for_world(world) {
            let mut sub = BTreeSet::new();
            self.collect_effective_paths_depth(&link.target_world, &mut sub, depth + 1);
            for sp in sub {
                if let Some(rel) = crate::lore_world::LoreWorldEngine::remap_prefix_path(
                    &link.source_prefix,
                    &link.mount_prefix,
                    &sp,
                ) {
                    out.insert(rel);
                }
            }
        }
        for layer in self.lore_engine.layers_for_world(world) {
            let mut sub = BTreeSet::new();
            self.collect_effective_paths_depth(&layer.source_world, &mut sub, depth + 1);
            for sp in sub {
                if let Some(rel) = crate::lore_world::LoreWorldEngine::remap_prefix_path(
                    &layer.source_prefix,
                    &layer.mount_prefix,
                    &sp,
                ) {
                    out.insert(rel);
                }
            }
        }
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
        self.fork_world_with_lore(
            main_executor,
            name,
            parent,
            oci_image,
            energy_budget_uj,
            guardrails_strict,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fork_world_with_lore(
        &self,
        main_executor: &SimpleQueryExecutor,
        name: &str,
        parent: &str,
        oci_image: Option<String>,
        energy_budget_uj: Option<u64>,
        guardrails_strict: bool,
        scope_override: Option<&str>,
        partition_override: Option<&str>,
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

        // 1. Fork VFS workspace in `JouleAgentFs` + inherit `LoreWorldEngine` fragmented CAS manifests,
        //    `LockScope`, `Partition` (with optional Copy-on-Read fork), `WorldLink`s & `WorldView`s!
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
        self.lore_engine
            .on_fork_world(parent, clean, scope_override, partition_override)?;
        let fork_lore_manifests: Arc<BTreeMap<String, crate::lore_world::FragmentedFileManifest>> =
            Arc::new(
                self.lore_engine
                    .list_manifests_for_world(&vfs_parent)
                    .into_iter()
                    .map(|m| (m.path.clone(), m))
                    .collect(),
            );
        // Inherit per-file BLAKE3 causal lineage from `parent` so `SuccessorLock` knows `clean`'s ancestry!
        if let Ok(mut lin_map) = self.world_file_lineage.write() {
            let inherited_lin: Vec<((String, String), HashSet<String>)> = lin_map
                .iter()
                .filter_map(|((w, p), set)| {
                    (w == parent).then(|| ((clean.to_string(), p.clone()), set.clone()))
                })
                .collect();
            for (k, set) in inherited_lin {
                lin_map.insert(k, set);
            }
            for (p, mf) in fork_lore_manifests.iter() {
                lin_map
                    .entry((clean.to_string(), p.clone()))
                    .or_default()
                    .insert(mf.root_address.blake3_hex.clone());
            }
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
        if let Ok(mut lin_map) = self.world_file_lineage.write() {
            for (p, bytes) in fork_vfs_files.iter() {
                lin_map
                    .entry((clean.to_string(), p.clone()))
                    .or_default()
                    .insert(blake3::hash(bytes).to_hex().to_string());
            }
        }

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
                    fork_lore_manifests,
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
        self.lore_engine
            .enforce_write_lock_guard(world, &norm, actor)?;
        let _ = self.lore_engine.delete_manifest(world, &norm);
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
        self.record_world_file_lineage(
            world,
            &norm,
            &blake3::hash(content.as_bytes()).to_hex().to_string(),
        );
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
        if let Some((sz, _)) = self.stat_effective_file(world, &norm) {
            let cap = usize::try_from(sz).unwrap_or(usize::MAX);
            if let Some((bytes, _)) = self.read_effective_range_depth(world, &norm, 0, cap, 0)? {
                return Ok(Some(bytes));
            }
        }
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
        self.lore_engine
            .enforce_write_lock_guard(world, &norm, actor)?;
        // Automatically route large (>= 64 KiB) or binary-extension assets into `LoreWorldEngine` FastCDC CAS!
        if data.len() >= crate::lore_world::FASTCDC_AVG_BYTES
            || crate::lore_world::is_default_unmergeable_path(&norm)
        {
            let _ = self.put_chunked_blob(
                world,
                &norm,
                data,
                crate::lore_world::ChunkStrategy::FastCdc,
                actor,
                None,
            )?;
            return Ok(norm);
        }
        if let Ok(utf8_text) = std::str::from_utf8(data) {
            let (written_norm, _, _) = self.write_vfs_file(world, &norm, utf8_text, actor, None)?;
            return Ok(written_norm);
        }
        let _ = self.lore_engine.delete_manifest(world, &norm);
        self.agentfs
            .write_file(world, &norm, data)
            .map_err(|e| sqlstate_err("53200", e.to_string()))?;
        self.record_world_file_lineage(world, &norm, &blake3::hash(data).to_hex().to_string());
        Ok(norm)
    }

    pub fn read_vfs_file(
        &self,
        world: &str,
        path: &str,
    ) -> Result<Option<String>, QueryErrorResponse> {
        let maybe = self.read_vfs_bytes(world, path)?;
        Ok(maybe.map(|b| String::from_utf8_lossy(&b).to_string()))
    }

    pub fn delete_vfs_file(&self, world: &str, path: &str) -> Result<bool, QueryErrorResponse> {
        if !self.has_world(world) {
            return Err(QueryErrorResponse::execution_error(&format!(
                "world '{world}' not found"
            )));
        }
        let norm = self.check_vfs_capability(world, path)?;
        self.lore_engine
            .enforce_write_lock_guard(world, &norm, "delete")?;
        let del_lore = self.lore_engine.delete_manifest(world, &norm);
        let del_vfs = self
            .agentfs
            .delete_file(world, &norm)
            .map_err(|e| sqlstate_err("53200", e.to_string()))?;
        Ok(del_lore || del_vfs)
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
            d.head_commit_id = commit_id.clone();
        }

        // Advance causal `ChainLatest` in `world`'s `LockScope` for any locked or unmergeable assets (`LEP 2026-06-19`)!
        let mut commit_digests = BTreeMap::new();
        for mf in self.lore_engine.list_manifests_for_world(world) {
            commit_digests.insert(mf.path, mf.root_address.blake3_hex);
        }
        if let Ok(stats) = self.agentfs.list_files(world, "/") {
            for st in stats {
                if !commit_digests.contains_key(&st.path)
                    && let Ok(Some(bytes)) = self.agentfs.read_file(world, &st.path)
                {
                    commit_digests.insert(st.path, blake3::hash(&bytes).to_hex().to_string());
                }
            }
        }
        self.lore_engine
            .record_commit_chain_advances(world, &commit_id, actor, &commit_digests);

        Ok(rec)
    }

    /// Compute a unified multi-sorted 3-way diff (`VFS` + `LoreCAS` + `SQL` + `Ledger` + `Outbox` + `Conflicts`).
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

        // O(1) root-address diff across chunked/sparse `LoreWorldEngine` manifests (view-independent per ADR-00021)
        let cur_lore: BTreeMap<String, crate::lore_world::FragmentedFileManifest> = self
            .lore_engine
            .list_manifests_for_world(world)
            .into_iter()
            .map(|m| (m.path.clone(), m))
            .collect();
        let par_lore: BTreeMap<String, crate::lore_world::FragmentedFileManifest> = self
            .lore_engine
            .list_manifests_for_world(&parent)
            .into_iter()
            .map(|m| (m.path.clone(), m))
            .collect();
        let mut lore_paths: BTreeSet<String> = desc.fork_lore_manifests.keys().cloned().collect();
        lore_paths.extend(cur_lore.keys().cloned());
        for p in lore_paths {
            let b_sig = desc
                .fork_lore_manifests
                .get(&p)
                .map(|m| (&m.root_address.blake3_hex, m.logical_size));
            let s_sig = cur_lore
                .get(&p)
                .map(|m| (&m.root_address.blake3_hex, m.logical_size));
            let t_sig = par_lore
                .get(&p)
                .map(|m| (&m.root_address.blake3_hex, m.logical_size));
            if b_sig == s_sig {
                continue;
            }
            match (b_sig, s_sig) {
                (None, Some(_)) => vfs_added.push(p.clone()),
                (Some(_), Some(_)) => vfs_modified.push(p.clone()),
                (Some(_), None) => vfs_deleted.push(p.clone()),
                (None, None) => {}
            }
            if t_sig != b_sig && t_sig != s_sig {
                vfs_conflicts.push(p);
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

        // ── Pre-Check 2b: O(1) 3-Way Plan for Fragmented `LoreWorldEngine` Manifests & `SuccessorLock` Guards ──
        let src_lore: BTreeMap<String, crate::lore_world::FragmentedFileManifest> = self
            .lore_engine
            .list_manifests_for_world(source_world)
            .into_iter()
            .map(|m| (m.path.clone(), m))
            .collect();
        let tgt_lore: BTreeMap<String, crate::lore_world::FragmentedFileManifest> = self
            .lore_engine
            .list_manifests_for_world(&target_world)
            .into_iter()
            .map(|m| (m.path.clone(), m))
            .collect();
        let mut lore_paths: BTreeSet<String> = desc.fork_lore_manifests.keys().cloned().collect();
        lore_paths.extend(src_lore.keys().cloned());

        enum PlannedLoreOp {
            Upsert(String, crate::lore_world::FragmentedFileManifest),
            Delete(String),
            BinaryConflict {
                path: String,
                base_b3: String,
                src_b3: String,
                tgt_b3: String,
            },
        }
        let mut lore_plan = Vec::new();
        for path in lore_paths {
            let b_mf = desc.fork_lore_manifests.get(&path);
            let s_mf = src_lore.get(&path);
            let t_mf = tgt_lore.get(&path);
            let b_sig = b_mf.map(|m| (&m.root_address.blake3_hex, m.logical_size));
            let s_sig = s_mf.map(|m| (&m.root_address.blake3_hex, m.logical_size));
            let t_sig = t_mf.map(|m| (&m.root_address.blake3_hex, m.logical_size));
            if b_sig == s_sig || s_sig == t_sig {
                continue;
            }
            // Enforce causal `SuccessorLock` on `target_world`'s scope before clobbering!
            let active_scope = self.lore_engine.world_scope(&target_world);
            for lock in self.lore_engine.list_locks() {
                if lock.scope_name == active_scope
                    && lock.path == path
                    && lock.holder_world != source_world
                    && lock.holder_world != target_world
                {
                    return Err(sqlstate_err(
                        "40001",
                        format!(
                            "MERGE WORLD blocked on '{path}': held by active SuccessorLock '{}' on world '{}'",
                            lock.lock_id, lock.holder_world
                        ),
                    ));
                }
            }
            if t_sig == b_sig {
                match s_mf {
                    Some(mf) => lore_plan.push(PlannedLoreOp::Upsert(path, mf.clone())),
                    None => lore_plan.push(PlannedLoreOp::Delete(path)),
                }
            } else {
                if !allow_conflicts {
                    return Err(sqlstate_err(
                        "40001",
                        format!(
                            "WorldCommit strict binary/unmergeable conflict between '{source_world}' and '{target_world}' on '{path}'"
                        ),
                    ));
                }
                lore_plan.push(PlannedLoreOp::BinaryConflict {
                    path,
                    base_b3: b_mf
                        .map(|m| m.root_address.blake3_hex.clone())
                        .unwrap_or_default(),
                    src_b3: s_mf
                        .map(|m| m.root_address.blake3_hex.clone())
                        .unwrap_or_default(),
                    tgt_b3: t_mf
                        .map(|m| m.root_address.blake3_hex.clone())
                        .unwrap_or_default(),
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

        // ── Sort 3b: Apply `LoreWorldEngine` O(1) Fragmented Manifest Plan (Zero Byte Copy!) ──
        let src_part = self.lore_engine.world_partition(source_world);
        let tgt_part = self.lore_engine.world_partition(&target_world);
        for lop in lore_plan {
            match lop {
                PlannedLoreOp::Upsert(path, mut mf) => {
                    if src_part != tgt_part {
                        let auth = [src_part.clone(), tgt_part.clone()];
                        let _ = self.lore_engine.copy_fragment_across_partitions(
                            &src_part,
                            &tgt_part,
                            &auth,
                            &mf.root_address,
                        )?;
                        mf.partition_id = tgt_part.clone();
                    }
                    let _ = self.agentfs.delete_file(&target_world, &path);
                    self.record_world_file_lineage(
                        &target_world,
                        &path,
                        &mf.root_address.blake3_hex,
                    );
                    self.lore_engine.upsert_manifest_direct(&target_world, mf);
                    vfs_files_merged += 1;
                }
                PlannedLoreOp::Delete(path) => {
                    let _ = self.lore_engine.delete_manifest(&target_world, &path);
                    vfs_files_merged += 1;
                }
                PlannedLoreOp::BinaryConflict {
                    path,
                    base_b3,
                    src_b3,
                    tgt_b3,
                } => {
                    let cid = format!(
                        "bin-conflict-{}",
                        &blake3_hex_parts(&[
                            target_world.as_bytes(),
                            source_world.as_bytes(),
                            path.as_bytes(),
                        ])[..12]
                    );
                    if let Ok(mut dmap) = self.data_conflicts.write() {
                        dmap.insert(
                            cid.clone(),
                            RecordedDataConflict {
                                conflict_id: cid,
                                world: target_world.clone(),
                                domain: "binary_unmergeable".to_string(),
                                path_or_key: path,
                                base_value: base_b3,
                                sides_json: serde_json::json!([
                                    { "label": source_world, "blake3": src_b3 },
                                    { "label": target_world, "blake3": tgt_b3 }
                                ])
                                .to_string(),
                                resolved: false,
                                resolution: None,
                            },
                        );
                    }
                    vfs_first_class_conflicts += 1;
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
        self.lore_engine.on_drop_world(world);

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
            "sys_world_fragments" => Some(self.lore_engine.virtual_table_fragments()),
            "sys_world_locks" => Some(self.lore_engine.virtual_table_locks()),
            "sys_world_links" => Some(self.lore_engine.virtual_table_links()),
            "sys_world_layers" => Some(self.lore_engine.virtual_table_layers()),
            "sys_world_media_spans" => Some(self.lore_engine.virtual_table_media_spans()),
            "sys_world_dir_stats" => Some(self.lore_engine.virtual_table_dir_stats()),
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
                    .unwrap_or(0)
                    + self.lore_engine.list_manifests_for_world(name).len();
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
            for mf in self.lore_engine.list_manifests_for_world(&w) {
                rows.push(vec![
                    serde_json::json!(w),
                    serde_json::json!(mf.path),
                    serde_json::json!(mf.logical_size as i64),
                    serde_json::json!(mf.root_address.display_id()),
                    serde_json::json!(mf.tree_depth as i64),
                    serde_json::json!(mf.origin_world),
                    serde_json::json!(mf.modified_at_ms as i64),
                ]);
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
        // Hash fragmented `LoreWorldEngine` manifests (`48`-byte root address + logical_size)
        for mf in self.lore_engine.list_manifests_for_world(world) {
            hasher.update(b"lore_mf:");
            hasher.update(mf.path.as_bytes());
            hasher.update(mf.root_address.blake3_hex.as_bytes());
            hasher.update(mf.root_address.context_hex.as_bytes());
            hasher.update(&mf.logical_size.to_le_bytes());
        }
        // Hash committed `WorldLink`s (`Lore §22`), while intentionally excluding ephemeral `WorldLayer`s (`Lore §23`)!
        let mut links = self.lore_engine.links_for_world(world);
        links.sort_by(|a, b| a.mount_prefix.cmp(&b.mount_prefix));
        for l in links {
            hasher.update(b"lore_link:");
            hasher.update(l.mount_prefix.as_bytes());
            hasher.update(l.target_world.as_bytes());
            hasher.update(l.source_prefix.as_bytes());
            if let Some(ref pin) = l.pinned_commit_id {
                hasher.update(pin.as_bytes());
            }
            hasher.update(&[u8::from(l.auto_follow)]);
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
        || up.starts_with("SHOW WORLD FRAGMENTS")
        || up.starts_with("SHOW WORLD LOCKS")
        || up.starts_with("SHOW WORLD LINKS")
        || up.starts_with("SHOW WORLD LAYERS")
        || up.starts_with("SHOW WORLD SCOPES")
        || up.starts_with("SHOW WORLD MEDIA")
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
        ("SHOW", "WORLD")
            if toks
                .get(2)
                .is_some_and(|t| t.eq_ignore_ascii_case("FRAGMENTS")) =>
        {
            let (cols, rows) = world_rt.lore().virtual_table_fragments();
            Ok(world_rows_resp(
                cols,
                rows,
                None,
                start,
                "world-fragment-list",
            ))
        }
        ("SHOW", "WORLD") if toks.get(2).is_some_and(|t| t.eq_ignore_ascii_case("LOCKS")) => {
            let (cols, rows) = world_rt.lore().virtual_table_locks();
            Ok(world_rows_resp(cols, rows, None, start, "world-lock-list"))
        }
        ("SHOW", "WORLD") if toks.get(2).is_some_and(|t| t.eq_ignore_ascii_case("LINKS")) => {
            let (cols, rows) = world_rt.lore().virtual_table_links();
            Ok(world_rows_resp(cols, rows, None, start, "world-link-list"))
        }
        ("SHOW", "WORLD")
            if toks
                .get(2)
                .is_some_and(|t| t.eq_ignore_ascii_case("LAYERS")) =>
        {
            let (cols, rows) = world_rt.lore().virtual_table_layers();
            Ok(world_rows_resp(cols, rows, None, start, "world-layer-list"))
        }
        ("SHOW", "WORLD") if toks.get(2).is_some_and(|t| t.eq_ignore_ascii_case("MEDIA")) => {
            let (cols, rows) = world_rt.lore().virtual_table_media_spans();
            Ok(world_rows_resp(
                cols,
                rows,
                None,
                start,
                "world-media-spans-list",
            ))
        }
        ("SHOW", "WORLD")
            if toks
                .get(2)
                .is_some_and(|t| t.eq_ignore_ascii_case("SCOPES")) =>
        {
            let scopes = world_rt.lore().list_scopes();
            let rows = scopes
                .into_iter()
                .map(|s| {
                    vec![
                        serde_json::json!(s.scope_id),
                        serde_json::json!(s.name),
                        serde_json::json!(s.description),
                        serde_json::json!(s.archived),
                        serde_json::json!(s.created_at_ms as i64),
                    ]
                })
                .collect();
            Ok(world_rows_resp(
                vec![
                    "scope_id".into(),
                    "name".into(),
                    "description".into(),
                    "archived".into(),
                    "created_at_ms".into(),
                ],
                rows,
                None,
                start,
                "world-scope-list",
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
            let mut scope_override: Option<String> = None;
            let mut partition_override: Option<String> = None;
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
                    "SCOPE" | "LOCK_SCOPE" => {
                        i += 1;
                        scope_override = toks.get(i).cloned();
                    }
                    "PARTITION" | "TENANT_PARTITION" => {
                        i += 1;
                        partition_override = toks.get(i).cloned();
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
            let rec = world_rt.fork_world_with_lore(
                main_executor,
                &name,
                &parent,
                oci_image,
                budget_uj,
                strict,
                scope_override.as_deref(),
                partition_override.as_deref(),
            )?;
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
        ("PUT", "BLOB") => {
            // WORLD PUT BLOB '<path>' [IN|ON '<world>'] [CONTENT '<txt>' | BASE64 '<b64>']
            //   [LOGICAL_SIZE <u64>] [CHUNKING FASTCDC|FIXED] [CHUNK_BYTES <usize>] [ACTOR '<a>'] [UNMERGEABLE]
            let path = toks.get(3).cloned().ok_or_else(|| {
                QueryErrorResponse::syntax_error("missing file path in WORLD PUT BLOB", 1, 1)
            })?;
            let mut world = default_world.to_string();
            let mut content_utf8: Option<String> = None;
            let mut content_b64: Option<String> = None;
            let mut logical_size: Option<u64> = None;
            let mut chunk_mode: Option<String> = None;
            let mut chunk_bytes: Option<usize> = None;
            let mut actor = "agent".to_string();
            let mut unmergeable: Option<bool> = None;
            let mut i = 4usize;
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "IN" | "ON" => {
                        i += 1;
                        world = toks.get(i).cloned().unwrap_or_else(|| default_world.into());
                    }
                    "CONTENT" => {
                        i += 1;
                        content_utf8 = toks.get(i).cloned();
                    }
                    "BASE64" => {
                        i += 1;
                        content_b64 = toks.get(i).cloned();
                    }
                    "LOGICAL_SIZE" | "SPARSE_SIZE" => {
                        i += 1;
                        logical_size = toks.get(i).and_then(|s| s.replace('_', "").parse().ok());
                    }
                    "CHUNKING" | "STRATEGY" => {
                        i += 1;
                        chunk_mode = toks.get(i).cloned();
                    }
                    "CHUNK_BYTES" => {
                        i += 1;
                        chunk_bytes = toks.get(i).and_then(|s| s.replace('_', "").parse().ok());
                    }
                    "ACTOR" => {
                        i += 1;
                        actor = toks.get(i).cloned().unwrap_or_else(|| "agent".into());
                    }
                    "UNMERGEABLE" => {
                        unmergeable = Some(true);
                    }
                    _ => {}
                }
                i += 1;
            }
            let strat =
                crate::lore_world::ChunkStrategy::parse_opt(chunk_mode.as_deref(), chunk_bytes);
            let raw_bytes = if let Some(b64) = content_b64 {
                base64::engine::general_purpose::STANDARD
                    .decode(b64.trim())
                    .map_err(|e| {
                        QueryErrorResponse::execution_error(&format!(
                            "invalid BASE64 in WORLD PUT BLOB: {e}"
                        ))
                    })?
            } else {
                content_utf8.unwrap_or_default().into_bytes()
            };
            let rec = if let Some(lsz) = logical_size {
                let ext = if raw_bytes.is_empty() {
                    Vec::new()
                } else {
                    vec![crate::lore_world::SparseDataExtent {
                        offset: 0,
                        data: &raw_bytes,
                    }]
                };
                world_rt.put_sparse_blob(&world, &path, lsz, &ext, strat, &actor, unmergeable)?
            } else {
                world_rt.put_chunked_blob(&world, &path, &raw_bytes, strat, &actor, unmergeable)?
            };
            Ok(world_rows_resp(
                vec![
                    "world".into(),
                    "path".into(),
                    "blake3_hex".into(),
                    "context_hex".into(),
                    "logical_size".into(),
                    "new_chunks_stored".into(),
                    "dedup_chunks_reused".into(),
                    "hole_spans".into(),
                    "hole_bytes".into(),
                    "tree_depth".into(),
                    "strategy".into(),
                ],
                vec![vec![
                    serde_json::json!(rec.world),
                    serde_json::json!(rec.path),
                    serde_json::json!(rec.root_address.blake3_hex),
                    serde_json::json!(rec.root_address.context_hex),
                    serde_json::json!(rec.logical_size as i64),
                    serde_json::json!(rec.new_chunks_stored as i64),
                    serde_json::json!(rec.dedup_chunks_reused as i64),
                    serde_json::json!(rec.hole_spans as i64),
                    serde_json::json!(rec.hole_bytes as i64),
                    serde_json::json!(rec.tree_depth as i64),
                    serde_json::json!(rec.strategy),
                ]],
                Some(1),
                start,
                "world-lore-put-blob",
            ))
        }
        ("READ", "RANGE") => {
            // WORLD READ RANGE '<path>' [IN|ON '<world>'] [OFFSET <u64>] [LENGTH <usize>]
            let path = toks.get(3).cloned().ok_or_else(|| {
                QueryErrorResponse::syntax_error("missing file path in WORLD READ RANGE", 1, 1)
            })?;
            let mut world = default_world.to_string();
            let mut offset = 0u64;
            let mut len = 4096usize;
            let mut i = 4usize;
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "IN" | "ON" => {
                        i += 1;
                        world = toks.get(i).cloned().unwrap_or_else(|| default_world.into());
                    }
                    "OFFSET" => {
                        i += 1;
                        offset = toks
                            .get(i)
                            .and_then(|s| s.replace('_', "").parse().ok())
                            .unwrap_or(0);
                    }
                    "LENGTH" | "LEN" | "COUNT" => {
                        i += 1;
                        len = toks
                            .get(i)
                            .and_then(|s| s.replace('_', "").parse().ok())
                            .unwrap_or(4096);
                    }
                    _ => {}
                }
                i += 1;
            }
            let (slice, total_size) = world_rt
                .read_effective_range(&world, &path, offset, len)?
                .ok_or_else(|| {
                    sqlstate_err(
                        "42704",
                        format!("file '{path}' not found in world '{world}'"),
                    )
                })?;
            let b64 = base64::engine::general_purpose::STANDARD.encode(&slice);
            let utf8_prev = String::from_utf8(slice.clone()).ok();
            Ok(world_rows_resp(
                vec![
                    "world".into(),
                    "path".into(),
                    "offset".into(),
                    "byte_len".into(),
                    "logical_size".into(),
                    "base64".into(),
                    "utf8".into(),
                ],
                vec![vec![
                    serde_json::json!(world),
                    serde_json::json!(path),
                    serde_json::json!(offset as i64),
                    serde_json::json!(slice.len() as i64),
                    serde_json::json!(total_size as i64),
                    serde_json::json!(b64),
                    serde_json::json!(utf8_prev),
                ]],
                None,
                start,
                "world-lore-sparse-range-read",
            ))
        }
        ("LOCK", _) => {
            // WORLD LOCK [FILE|ASSET] '<path>' [IN|ON '<world>'] [ACTOR '<a>'] [TTL_MS <u64>]
            let (path, mut i) = if matches!(w2.as_str(), "FILE" | "ASSET") {
                (toks.get(3).cloned().unwrap_or_default(), 4usize)
            } else {
                (toks.get(2).cloned().unwrap_or_default(), 3usize)
            };
            if path.is_empty() {
                return Err(QueryErrorResponse::syntax_error(
                    "missing asset path in WORLD LOCK",
                    1,
                    1,
                ));
            }
            let mut world = default_world.to_string();
            let mut actor = "agent".to_string();
            let mut ttl_ms: Option<u64> = None;
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "IN" | "ON" => {
                        i += 1;
                        world = toks.get(i).cloned().unwrap_or_else(|| default_world.into());
                    }
                    "ACTOR" => {
                        i += 1;
                        actor = toks.get(i).cloned().unwrap_or_else(|| "agent".into());
                    }
                    "TTL" | "TTL_MS" => {
                        i += 1;
                        ttl_ms = toks.get(i).and_then(|s| s.replace('_', "").parse().ok());
                    }
                    _ => {}
                }
                i += 1;
            }
            let lease = world_rt.acquire_world_lock(&world, &path, &actor, ttl_ms)?;
            Ok(world_rows_resp(
                vec![
                    "lock_id".into(),
                    "scope_name".into(),
                    "path".into(),
                    "holder_world".into(),
                    "holder_actor".into(),
                    "base_blake3".into(),
                    "unmergeable".into(),
                ],
                vec![vec![
                    serde_json::json!(lease.lock_id),
                    serde_json::json!(lease.scope_name),
                    serde_json::json!(lease.path),
                    serde_json::json!(lease.holder_world),
                    serde_json::json!(lease.holder_actor),
                    serde_json::json!(lease.base_blake3),
                    serde_json::json!(lease.unmergeable),
                ]],
                Some(1),
                start,
                "world-lore-successor-lock",
            ))
        }
        ("UNLOCK", _) => {
            let (path, mut i) = if matches!(w2.as_str(), "FILE" | "ASSET") {
                (toks.get(3).cloned().unwrap_or_default(), 4usize)
            } else {
                (toks.get(2).cloned().unwrap_or_default(), 3usize)
            };
            let mut world = default_world.to_string();
            let mut force = false;
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "IN" | "ON" => {
                        i += 1;
                        world = toks.get(i).cloned().unwrap_or_else(|| default_world.into());
                    }
                    "FORCE" => force = true,
                    _ => {}
                }
                i += 1;
            }
            let released = world_rt.release_world_lock(&world, &path, force)?;
            Ok(world_rows_resp(
                vec!["world".into(), "path".into(), "released".into()],
                vec![vec![
                    serde_json::json!(world),
                    serde_json::json!(path),
                    serde_json::json!(released),
                ]],
                Some(usize::from(released)),
                start,
                "world-lore-successor-unlock",
            ))
        }
        ("CREATE", "SCOPE") => {
            let scope_name = toks.get(3).cloned().ok_or_else(|| {
                QueryErrorResponse::syntax_error("missing scope name in WORLD CREATE SCOPE", 1, 1)
            })?;
            let mut desc = "Custom causal lock scope".to_string();
            let mut i = 4usize;
            while i < toks.len() {
                if toks[i].eq_ignore_ascii_case("DESCRIPTION") {
                    i += 1;
                    desc = toks.get(i).cloned().unwrap_or_default();
                }
                i += 1;
            }
            let sc = world_rt.lore().ensure_scope(&scope_name, &desc)?;
            Ok(world_rows_resp(
                vec!["scope_id".into(), "name".into(), "archived".into()],
                vec![vec![
                    serde_json::json!(sc.scope_id),
                    serde_json::json!(sc.name),
                    serde_json::json!(sc.archived),
                ]],
                Some(1),
                start,
                "world-lore-scope-create",
            ))
        }
        ("ARCHIVE", "SCOPE") => {
            let scope_name = toks.get(3).cloned().ok_or_else(|| {
                QueryErrorResponse::syntax_error("missing scope name in WORLD ARCHIVE SCOPE", 1, 1)
            })?;
            let sc = world_rt.lore().archive_scope(&scope_name)?;
            Ok(world_rows_resp(
                vec!["scope_id".into(), "name".into(), "archived".into()],
                vec![vec![
                    serde_json::json!(sc.scope_id),
                    serde_json::json!(sc.name),
                    serde_json::json!(sc.archived),
                ]],
                Some(1),
                start,
                "world-lore-scope-archive",
            ))
        }
        ("LINK", _) => {
            // WORLD LINK '<mount_prefix>' [IN|ON '<world>'] TO '<target_world>' [SOURCE '<src_prefix>'] [PIN '<cid>'] [NO_AUTO_FOLLOW]
            let mount_prefix = toks.get(2).cloned().ok_or_else(|| {
                QueryErrorResponse::syntax_error("missing mount_prefix in WORLD LINK", 1, 1)
            })?;
            let mut world = default_world.to_string();
            let mut target_world = String::new();
            let mut source_prefix = "/".to_string();
            let mut pinned = None;
            let mut auto_follow = true;
            let mut i = 3usize;
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "IN" | "ON" => {
                        i += 1;
                        world = toks.get(i).cloned().unwrap_or_else(|| default_world.into());
                    }
                    "TO" | "TARGET" => {
                        i += 1;
                        target_world = toks.get(i).cloned().unwrap_or_default();
                    }
                    "SOURCE" | "PATH" => {
                        i += 1;
                        source_prefix = toks.get(i).cloned().unwrap_or_else(|| "/".into());
                    }
                    "PIN" | "COMMIT" => {
                        i += 1;
                        pinned = toks.get(i).cloned();
                    }
                    "NO_AUTO_FOLLOW" => auto_follow = false,
                    _ => {}
                }
                i += 1;
            }
            if !world_rt.has_world(&target_world) {
                return Err(QueryErrorResponse::execution_error(&format!(
                    "WorldLink target world '{target_world}' not found"
                )));
            }
            let link = world_rt.lore().add_world_link(
                &world,
                &mount_prefix,
                &target_world,
                &source_prefix,
                pinned,
                auto_follow,
            )?;
            Ok(world_rows_resp(
                vec![
                    "link_id".into(),
                    "world".into(),
                    "mount_prefix".into(),
                    "target_world".into(),
                    "source_prefix".into(),
                    "auto_follow".into(),
                ],
                vec![vec![
                    serde_json::json!(link.link_id),
                    serde_json::json!(link.world),
                    serde_json::json!(link.mount_prefix),
                    serde_json::json!(link.target_world),
                    serde_json::json!(link.source_prefix),
                    serde_json::json!(link.auto_follow),
                ]],
                Some(1),
                start,
                "world-lore-link",
            ))
        }
        ("LAYER", _) => {
            // WORLD LAYER '<mount_prefix>' [IN|ON '<world>'] FROM '<source_world>' [SOURCE '<src_prefix>'] [PRIORITY <i32>]
            let mount_prefix = toks.get(2).cloned().ok_or_else(|| {
                QueryErrorResponse::syntax_error("missing mount_prefix in WORLD LAYER", 1, 1)
            })?;
            let mut world = default_world.to_string();
            let mut source_world = String::new();
            let mut source_prefix = "/".to_string();
            let mut priority = 10i32;
            let mut i = 3usize;
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "IN" | "ON" => {
                        i += 1;
                        world = toks.get(i).cloned().unwrap_or_else(|| default_world.into());
                    }
                    "FROM" => {
                        i += 1;
                        source_world = toks.get(i).cloned().unwrap_or_default();
                    }
                    "SOURCE" | "PATH" => {
                        i += 1;
                        source_prefix = toks.get(i).cloned().unwrap_or_else(|| "/".into());
                    }
                    "PRIORITY" => {
                        i += 1;
                        priority = toks.get(i).and_then(|s| s.parse().ok()).unwrap_or(10);
                    }
                    _ => {}
                }
                i += 1;
            }
            if !world_rt.has_world(&source_world) {
                return Err(QueryErrorResponse::execution_error(&format!(
                    "WorldLayer source world '{source_world}' not found"
                )));
            }
            let layer = world_rt.lore().add_world_layer(
                &world,
                &mount_prefix,
                &source_world,
                &source_prefix,
                priority,
            )?;
            Ok(world_rows_resp(
                vec![
                    "layer_id".into(),
                    "world".into(),
                    "mount_prefix".into(),
                    "source_world".into(),
                    "source_prefix".into(),
                    "priority".into(),
                ],
                vec![vec![
                    serde_json::json!(layer.layer_id),
                    serde_json::json!(layer.world),
                    serde_json::json!(layer.mount_prefix),
                    serde_json::json!(layer.source_world),
                    serde_json::json!(layer.source_prefix),
                    serde_json::json!(layer.priority),
                ]],
                Some(1),
                start,
                "world-lore-layer",
            ))
        }
        ("CLEAR", "LAYERS") => {
            let mut world = default_world.to_string();
            let mut i = 3usize;
            while i < toks.len() {
                if matches!(toks[i].to_ascii_uppercase().as_str(), "IN" | "ON") {
                    i += 1;
                    world = toks.get(i).cloned().unwrap_or_else(|| default_world.into());
                }
                i += 1;
            }
            let removed = world_rt.lore().clear_world_layers(&world);
            Ok(world_rows_resp(
                vec!["world".into(), "layers_removed".into()],
                vec![vec![
                    serde_json::json!(world),
                    serde_json::json!(removed as i64),
                ]],
                Some(removed),
                start,
                "world-lore-layer-clear",
            ))
        }
        ("VIEW", _) => {
            // WORLD VIEW [IN|ON '<world>'] RULES '<rule1\nrule2>'
            let mut world = default_world.to_string();
            let mut raw_rules: Vec<String> = Vec::new();
            let mut i = 2usize;
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "IN" | "ON" => {
                        i += 1;
                        world = toks.get(i).cloned().unwrap_or_else(|| default_world.into());
                    }
                    "RULES" => {
                        i += 1;
                        if let Some(r) = toks.get(i) {
                            raw_rules.extend(
                                r.split(['\n', ';', ','])
                                    .map(|s| s.trim().to_string())
                                    .filter(|s| !s.is_empty()),
                            );
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            let spec = world_rt.lore().set_world_view(&world, raw_rules)?;
            Ok(world_rows_resp(
                vec!["world".into(), "compiled_rules".into(), "raw_rules".into()],
                vec![vec![
                    serde_json::json!(spec.world),
                    serde_json::json!(spec.compiled.len() as i64),
                    serde_json::json!(spec.raw_rules),
                ]],
                Some(spec.compiled.len()),
                start,
                "world-lore-view",
            ))
        }
        ("OBLITERATE", _) => {
            // WORLD OBLITERATE '<selector>' [IN|ON '<world>'] [DRY RUN | DRY_RUN] [FORCE]
            let selector = toks.get(2).cloned().ok_or_else(|| {
                QueryErrorResponse::syntax_error(
                    "missing path or fragment hash in WORLD OBLITERATE",
                    1,
                    1,
                )
            })?;
            let mut world = default_world.to_string();
            let mut dry_run = false;
            let mut force = false;
            let mut i = 3usize;
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "IN" | "ON" => {
                        i += 1;
                        world = toks.get(i).cloned().unwrap_or_else(|| default_world.into());
                    }
                    "DRY" | "DRY_RUN" => {
                        dry_run = true;
                        if toks
                            .get(i + 1)
                            .is_some_and(|nx| nx.eq_ignore_ascii_case("RUN"))
                        {
                            i += 1;
                        }
                    }
                    "FORCE" => force = true,
                    _ => {}
                }
                i += 1;
            }
            let rec = world_rt
                .lore()
                .obliterate(&world, &selector, dry_run, force)?;
            Ok(world_rows_resp(
                vec![
                    "partition_id".into(),
                    "selector".into(),
                    "phase".into(),
                    "fragments_matched".into(),
                    "fragments_obliterated".into(),
                    "bytes_reclaimed".into(),
                    "impacted_active_worlds".into(),
                ],
                vec![vec![
                    serde_json::json!(rec.partition_id),
                    serde_json::json!(rec.selector),
                    serde_json::json!(rec.phase),
                    serde_json::json!(rec.fragments_matched as i64),
                    serde_json::json!(rec.fragments_obliterated as i64),
                    serde_json::json!(rec.bytes_reclaimed as i64),
                    serde_json::json!(rec.impacted_active_worlds),
                ]],
                Some(rec.fragments_obliterated),
                start,
                "world-lore-obliterate",
            ))
        }
        ("PREFETCH", _) => {
            let mut world = default_world.to_string();
            let mut src_trace: Option<String> = None;
            let mut i = 2usize;
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "IN" | "ON" => {
                        i += 1;
                        world = toks.get(i).cloned().unwrap_or_else(|| default_world.into());
                    }
                    "FROM" => {
                        i += 1;
                        src_trace = toks.get(i).cloned();
                    }
                    _ => {}
                }
                i += 1;
            }
            let rec = world_rt
                .lore()
                .prefetch_from_trace(&world, src_trace.as_deref())?;
            Ok(world_rows_resp(
                vec![
                    "world".into(),
                    "events_replayed".into(),
                    "fragments_warmed".into(),
                    "bytes_warmed".into(),
                    "copy_on_read_promoted".into(),
                ],
                vec![vec![
                    serde_json::json!(rec.world),
                    serde_json::json!(rec.events_replayed as i64),
                    serde_json::json!(rec.fragments_warmed as i64),
                    serde_json::json!(rec.bytes_warmed as i64),
                    serde_json::json!(rec.copy_on_read_promoted as i64),
                ]],
                Some(rec.fragments_warmed),
                start,
                "world-lore-prefetch",
            ))
        }
        ("PARTITION", "FORK") => {
            // WORLD PARTITION FORK '<src_part>' TO '<dst_part>'
            let src_p = toks.get(3).cloned().unwrap_or_default();
            let mut dst_p = String::new();
            let mut i = 4usize;
            while i < toks.len() {
                if toks[i].eq_ignore_ascii_case("TO") {
                    i += 1;
                    dst_p = toks.get(i).cloned().unwrap_or_default();
                }
                i += 1;
            }
            let auth = vec![src_p.clone(), dst_p.clone()];
            let rec = world_rt
                .lore()
                .fork_partition_copy_on_read(&src_p, &dst_p, &auth)?;
            Ok(world_rows_resp(
                vec![
                    "mode".into(),
                    "src_partition".into(),
                    "dst_partition".into(),
                    "snapshot_fragments_granted".into(),
                    "payload_bytes_copied".into(),
                ],
                vec![vec![
                    serde_json::json!(rec.mode),
                    serde_json::json!(rec.src_partition),
                    serde_json::json!(rec.dst_partition),
                    serde_json::json!(rec.snapshot_fragments_granted as i64),
                    serde_json::json!(rec.payload_bytes_copied as i64),
                ]],
                Some(1),
                start,
                "world-lore-partition-fork",
            ))
        }
        ("CHECKPOINT", "FRAGMENTS") => {
            let p = toks.get(3).cloned().ok_or_else(|| {
                QueryErrorResponse::syntax_error(
                    "missing packfile path in WORLD CHECKPOINT FRAGMENTS",
                    1,
                    1,
                )
            })?;
            let rec = world_rt
                .lore()
                .checkpoint_packfile(std::path::Path::new(&p))?;
            Ok(world_rows_resp(
                vec![
                    "path".into(),
                    "fragments_written".into(),
                    "obliterated_tombstones".into(),
                    "packfile_bytes".into(),
                    "blake3_footer".into(),
                ],
                vec![vec![
                    serde_json::json!(rec.path),
                    serde_json::json!(rec.fragments_written as i64),
                    serde_json::json!(rec.obliterated_tombstones as i64),
                    serde_json::json!(rec.packfile_bytes as i64),
                    serde_json::json!(rec.blake3_footer),
                ]],
                Some(rec.fragments_written),
                start,
                "world-lore-packfile-checkpoint",
            ))
        }
        ("LOAD", "FRAGMENTS") => {
            let p = toks.get(3).cloned().ok_or_else(|| {
                QueryErrorResponse::syntax_error(
                    "missing packfile path in WORLD LOAD FRAGMENTS",
                    1,
                    1,
                )
            })?;
            let loaded = world_rt.lore().load_packfile(std::path::Path::new(&p))?;
            Ok(world_rows_resp(
                vec!["path".into(), "fragments_loaded".into()],
                vec![vec![serde_json::json!(p), serde_json::json!(loaded as i64)]],
                Some(loaded),
                start,
                "world-lore-packfile-load",
            ))
        }
        ("IMPORT", "LORE") => {
            let raw_json = toks.get(3).cloned().ok_or_else(|| {
                QueryErrorResponse::syntax_error("missing JSON packet in WORLD IMPORT LORE", 1, 1)
            })?;
            let mut world = default_world.to_string();
            let mut i = 4usize;
            while i < toks.len() {
                if matches!(toks[i].to_ascii_uppercase().as_str(), "IN" | "ON") {
                    i += 1;
                    world = toks.get(i).cloned().unwrap_or_else(|| default_world.into());
                }
                i += 1;
            }
            let packet: crate::lore_world::LoreSeamIngestReq = serde_json::from_str(&raw_json)
                .map_err(|e| {
                    QueryErrorResponse::syntax_error(&format!("invalid Lore seam JSON: {e}"), 1, 1)
                })?;
            let rec = world_rt.lore().ingest_lore_seam(&world, &packet)?;
            Ok(world_rows_resp(
                vec![
                    "world".into(),
                    "revision_id".into(),
                    "partition_id".into(),
                    "lock_scope".into(),
                    "files_ingested".into(),
                    "seam_attestation_blake3".into(),
                ],
                vec![vec![
                    serde_json::json!(rec.world),
                    serde_json::json!(rec.revision_id),
                    serde_json::json!(rec.partition_id),
                    serde_json::json!(rec.lock_scope),
                    serde_json::json!(rec.files_ingested as i64),
                    serde_json::json!(rec.seam_attestation_blake3),
                ]],
                Some(rec.files_ingested),
                start,
                "world-lore-seam-ingest",
            ))
        }
        ("INDEX", "MEDIA") => {
            // WORLD INDEX MEDIA [PREFIX '<p>'] [WINDOW_MS <u64>] [MAX_SPANS <usize>] [OWNER '<o>'] [IN <world>]
            let mut world = default_world.to_string();
            let mut req = crate::binary_media_cas::BinaryMediaIndexRequest::default();
            let mut i = 3usize;
            while i < toks.len() {
                match toks[i].to_ascii_uppercase().as_str() {
                    "IN" | "ON" => {
                        i += 1;
                        world = toks.get(i).cloned().unwrap_or_else(|| default_world.into());
                    }
                    "PREFIX" | "PATH" => {
                        i += 1;
                        req.path_prefix = toks.get(i).cloned();
                    }
                    "WINDOW_MS" | "WINDOW" => {
                        i += 1;
                        req.audio_window_ms =
                            toks.get(i).and_then(|s| s.replace('_', "").parse().ok());
                    }
                    "MAX_SPANS" | "LIMIT" => {
                        i += 1;
                        req.max_spans_per_file =
                            toks.get(i).and_then(|s| s.replace('_', "").parse().ok());
                    }
                    "OWNER" => {
                        i += 1;
                        req.channel_owner = toks.get(i).cloned();
                    }
                    _ => {}
                }
                i += 1;
            }
            let scholar = main_executor.scholar_morphic_handle();
            let rec = crate::binary_media_cas::index_world_binary_media(
                world_rt,
                Some(scholar.as_ref()),
                &world,
                &req,
            )?;
            Ok(world_rows_resp(
                vec![
                    "world".into(),
                    "path_prefix".into(),
                    "files_scanned".into(),
                    "files_indexed".into(),
                    "spans_extracted".into(),
                    "morphic_states_ingested".into(),
                    "formats_detected".into(),
                    "index_attestation_blake3".into(),
                ],
                vec![vec![
                    serde_json::json!(rec.world),
                    serde_json::json!(rec.path_prefix),
                    serde_json::json!(rec.files_scanned as i64),
                    serde_json::json!(rec.files_indexed as i64),
                    serde_json::json!(rec.spans_extracted as i64),
                    serde_json::json!(rec.morphic_states_ingested as i64),
                    serde_json::json!(rec.formats_detected),
                    serde_json::json!(rec.index_attestation_blake3),
                ]],
                Some(rec.spans_extracted),
                start,
                "world-binary-media-cas-index",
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
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    partition_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PutChunkedBlobHttpReq {
    path: String,
    #[serde(default)]
    content_utf8: Option<String>,
    #[serde(default)]
    content_base64: Option<String>,
    #[serde(default)]
    logical_size: Option<u64>,
    #[serde(default)]
    sparse_extents_base64: Vec<(u64, String)>,
    #[serde(default)]
    strategy: Option<String>,
    #[serde(default)]
    fixed_chunk_bytes: Option<usize>,
    #[serde(default)]
    actor: Option<String>,
    #[serde(default)]
    unmergeable: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct ReadRangeHttpQuery {
    path: String,
    #[serde(default)]
    offset: Option<u64>,
    #[serde(default)]
    len: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct PutRawBlobHttpQuery {
    path: String,
    #[serde(default)]
    strategy: Option<String>,
    #[serde(default)]
    fixed_chunk_bytes: Option<usize>,
    #[serde(default)]
    actor: Option<String>,
    #[serde(default)]
    unmergeable: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct LockAssetHttpReq {
    path: String,
    #[serde(default)]
    actor: Option<String>,
    #[serde(default)]
    ttl_ms: Option<u64>,
    #[serde(default)]
    force: bool,
}

#[derive(Debug, Deserialize)]
struct CreateScopeHttpReq {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    archive: bool,
}

#[derive(Debug, Deserialize)]
struct ObliterateHttpReq {
    selector: String,
    #[serde(default)]
    dry_run: bool,
    #[serde(default)]
    force: bool,
}

#[derive(Debug, Deserialize)]
struct AddWorldLinkHttpReq {
    mount_prefix: String,
    target_world: String,
    #[serde(default)]
    source_prefix: Option<String>,
    #[serde(default)]
    pinned_commit_id: Option<String>,
    #[serde(default = "default_true_bool")]
    auto_follow: bool,
}

fn default_true_bool() -> bool {
    true
}

#[derive(Debug, Deserialize)]
struct AddWorldLayerHttpReq {
    mount_prefix: String,
    source_world: String,
    #[serde(default)]
    source_prefix: Option<String>,
    #[serde(default)]
    priority: Option<i32>,
}

#[derive(Debug, Deserialize)]
struct SetWorldViewHttpReq {
    rules: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
struct PrefetchWorldHttpReq {
    #[serde(default)]
    source_trace_world: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PartitionForkHttpReq {
    src_partition: String,
    dst_partition: String,
    #[serde(default)]
    authorized_partitions: Vec<String>,
    #[serde(default)]
    fragment_address: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PackfileHttpReq {
    path: String,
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

#[derive(Debug, Deserialize)]
struct SemanticCascadeHttpCandidate {
    id: String,
    text: String,
}

#[derive(Debug, Deserialize)]
struct SemanticCascadeHttpReq {
    #[serde(default)]
    table: Option<String>,
    #[serde(default)]
    column: Option<String>,
    #[serde(default)]
    candidates: Vec<SemanticCascadeHttpCandidate>,
    query: String,
    #[serde(default)]
    tau_low: Option<f64>,
    #[serde(default)]
    tau_high: Option<f64>,
    #[serde(default)]
    top_k: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct FreeJoinHttpRelationInput {
    name: String,
    #[serde(default)]
    arity: Option<usize>,
    rows: Vec<Vec<i64>>,
}

#[derive(Debug, Deserialize)]
struct FreeJoinHttpReq {
    spec: String,
    #[serde(default)]
    relations: Vec<FreeJoinHttpRelationInput>,
    #[serde(default)]
    output_vars: Option<Vec<String>>,
    #[serde(default)]
    max_rows: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct PalimpzestHttpReq {
    #[serde(default)]
    table: Option<String>,
    #[serde(default)]
    column: Option<String>,
    #[serde(default)]
    candidates: Vec<SemanticCascadeHttpCandidate>,
    #[serde(default)]
    predicates: Vec<joule_db_query::palimpzest::SemanticPredicateSpec>,
    #[serde(default)]
    query: Option<String>,
    #[serde(default)]
    relational_selectivity: Option<f64>,
    #[serde(default)]
    min_quality: Option<f64>,
    #[serde(default)]
    max_energy_uj: Option<f64>,
    #[serde(default)]
    max_latency_ms: Option<f64>,
    #[serde(default)]
    policy: Option<String>,
    #[serde(default)]
    top_k: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct AcornRabitqUpsertHttpReq {
    index: String,
    #[serde(default)]
    dim: Option<usize>,
    #[serde(default)]
    ex_bits: Option<u8>,
    #[serde(default)]
    max_degree: Option<usize>,
    #[serde(default)]
    exact_rerank: Option<bool>,
    nodes: Vec<joule_db_query::acorn_rabitq::AcornRabitqNode>,
}

#[derive(Debug, Deserialize)]
struct AcornRabitqSearchHttpReq {
    index: String,
    query: Vec<f32>,
    #[serde(default)]
    filter: Option<String>,
    #[serde(default)]
    predicates: Vec<joule_db_query::acorn_rabitq::AttributePredicate>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    ef_search: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct IncrementalPprInitHttpReq {
    session: String,
    #[serde(default)]
    nodes: Vec<u64>,
    #[serde(default)]
    edges: Vec<[u64; 2]>,
    #[serde(default)]
    seed_weights: BTreeMap<u64, f64>,
    #[serde(default)]
    damping: Option<f64>,
    #[serde(default)]
    epsilon: Option<f64>,
    #[serde(default)]
    top_k: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct IncrementalPprDeltaHttpReq {
    session: String,
    #[serde(default)]
    added_edges: Vec<[u64; 2]>,
    #[serde(default)]
    removed_edges: Vec<[u64; 2]>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    verify_exact: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct RegVmEvalHttpReq {
    #[serde(default)]
    expressions: String,
    #[serde(default)]
    filters: Option<String>,
    #[serde(default)]
    columns: BTreeMap<String, Vec<f64>>,
    #[serde(default)]
    table: Option<String>,
}

#[derive(Debug, Deserialize)]
struct DbspJoinInitHttpReq {
    session: String,
    #[serde(default)]
    measure_op: Option<String>,
    #[serde(default)]
    use_right_group_key: Option<bool>,
    #[serde(default)]
    initial_left: Vec<joule_db_query::dbsp_join_ivm::DbspZTuple>,
    #[serde(default)]
    initial_right: Vec<joule_db_query::dbsp_join_ivm::DbspZTuple>,
    #[serde(default)]
    verify_exact: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct DbspJoinApplyHttpReq {
    session: String,
    #[serde(default)]
    delta_left: Vec<joule_db_query::dbsp_join_ivm::DbspZTuple>,
    #[serde(default)]
    delta_right: Vec<joule_db_query::dbsp_join_ivm::DbspZTuple>,
    #[serde(default)]
    verify_exact: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct DbspJoinSyncTablesHttpReq {
    session: String,
    left_table: String,
    left_id_col: String,
    left_join_col: String,
    left_group_col: String,
    left_measure_col: String,
    right_table: String,
    right_id_col: String,
    right_join_col: String,
    right_group_col: String,
    right_measure_col: String,
    #[serde(default)]
    measure_op: Option<String>,
    #[serde(default)]
    use_right_group_key: Option<bool>,
    #[serde(default)]
    verify_exact: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct RoaringUpsertHttpReq {
    name: String,
    #[serde(default)]
    ids: Vec<u32>,
    #[serde(default)]
    ranges: Vec<[u32; 2]>,
    #[serde(default)]
    spec: Option<String>,
    #[serde(default)]
    replace: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct RoaringIntersectHttpReq {
    bitmaps: Vec<String>,
    #[serde(default)]
    exclude_bitmaps: Vec<String>,
    #[serde(default)]
    op: Option<String>,
    #[serde(default)]
    sample_limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct RangeFilterBuildHttpReq {
    name: String,
    #[serde(default)]
    keys: Vec<i64>,
    #[serde(default)]
    spec: Option<String>,
    #[serde(default)]
    table: Option<String>,
    #[serde(default)]
    column: Option<String>,
    #[serde(default)]
    partition_rows: Option<usize>,
    #[serde(default)]
    resolution_bits: Option<u8>,
}

#[derive(Debug, Deserialize)]
struct RangeFilterProbeHttpReq {
    name: String,
    lo: i64,
    hi: i64,
}

#[derive(Debug, Deserialize)]
struct FastLanesEncodeHttpReq {
    handle: String,
    #[serde(default)]
    values: Vec<i64>,
    #[serde(default)]
    table: Option<String>,
    #[serde(default)]
    column: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FastLanesScanHttpReq {
    handle: String,
    lo: i64,
    hi: i64,
}

#[derive(Debug, Deserialize)]
struct DbspMultiJoinSyncHttpReq {
    session: String,
    specs: Vec<joule_db_query::dbsp_join_ivm::DbspMultiTableSpec>,
    #[serde(default)]
    group_table_idx: usize,
    #[serde(default)]
    measure_op: Option<String>,
    #[serde(default)]
    verify_exact: Option<bool>,
    #[serde(default)]
    session_id: Option<String>,
}

fn default_pgm_epsilon() -> usize {
    64
}

#[derive(Debug, Deserialize)]
struct PgmBuildHttpReq {
    name: String,
    #[serde(default = "default_pgm_epsilon")]
    epsilon: usize,
    #[serde(default)]
    keys: Vec<i64>,
    #[serde(default)]
    table: Option<String>,
    #[serde(default)]
    column: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PgmQueryHttpReq {
    name: String,
    lo: i64,
    hi: i64,
}

#[derive(Debug, Deserialize)]
struct DbspMultiJoinCheckpointHttpReq {
    session: String,
    #[serde(default)]
    path: Option<String>,
}

fn default_dyn_pgm_op() -> String {
    "upsert".to_string()
}

#[derive(Debug, Deserialize)]
struct DynamicPgmMutateHttpReq {
    name: String,
    #[serde(default = "default_dyn_pgm_op")]
    op: String,
    #[serde(default = "default_pgm_epsilon")]
    epsilon: usize,
    #[serde(default)]
    pairs: Vec<(i64, f64)>,
    #[serde(default)]
    keys: Vec<i64>,
    #[serde(default)]
    table: Option<String>,
    #[serde(default)]
    key_column: Option<String>,
    #[serde(default)]
    value_column: Option<String>,
    #[serde(default)]
    session_id: Option<String>,
}

fn default_delta_ckpt_action() -> String {
    "append".to_string()
}

fn default_max_delta_frames() -> usize {
    16
}

#[derive(Debug, Deserialize)]
struct DbspMultiJoinDeltaCheckpointHttpReq {
    session: String,
    #[serde(default = "default_delta_ckpt_action")]
    action: String,
    #[serde(default)]
    base_path: Option<String>,
    #[serde(default)]
    delta_path: Option<String>,
    #[serde(default = "default_max_delta_frames")]
    max_delta_frames: usize,
    #[serde(default)]
    force_compact: bool,
}

#[derive(Debug, Deserialize)]
struct MultiDimPgmBuildHttpReq {
    name: String,
    #[serde(default = "default_pgm_epsilon")]
    epsilon: usize,
    #[serde(default)]
    points: Vec<(i64, i64, i64, f64)>,
    #[serde(default)]
    table: Option<String>,
    #[serde(default)]
    x_column: Option<String>,
    #[serde(default)]
    y_column: Option<String>,
    #[serde(default)]
    z_column: Option<String>,
    #[serde(default)]
    value_column: Option<String>,
    #[serde(default)]
    session_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct MultiDimPgmQueryHttpReq {
    name: String,
    x_lo: i64,
    x_hi: i64,
    y_lo: i64,
    y_hi: i64,
    z_lo: i64,
    z_hi: i64,
}

fn default_jfl3_action() -> String {
    "encode_and_scan".to_string()
}

#[derive(Debug, Deserialize)]
struct FastLanesCascadeHttpReq {
    handle: String,
    #[serde(default = "default_jfl3_action")]
    action: String,
    #[serde(default)]
    values: Vec<i64>,
    #[serde(default)]
    table: Option<String>,
    #[serde(default)]
    column: Option<String>,
    #[serde(default)]
    lo: i64,
    #[serde(default)]
    hi: i64,
    #[serde(default)]
    session_id: Option<String>,
}

fn default_max_spans_64() -> usize {
    64
}

#[derive(Debug, Deserialize)]
struct InspectProtobufOpenvdbEbpfHttpReq {
    #[serde(default)]
    world: Option<String>,
    path: String,
    #[serde(default = "default_max_spans_64")]
    max_spans: usize,
}

fn default_flood_grid_bins() -> usize {
    16
}

#[derive(Debug, Deserialize)]
struct FloodBuildHttpReq {
    name: String,
    #[serde(default = "default_flood_grid_bins")]
    grid_bins_0: usize,
    #[serde(default = "default_flood_grid_bins")]
    grid_bins_1: usize,
    #[serde(default)]
    sort_axis: Option<u8>,
    #[serde(default = "default_pgm_epsilon")]
    epsilon: usize,
    #[serde(default)]
    points: Vec<(i64, i64, i64, f64)>,
    #[serde(default)]
    table: Option<String>,
    #[serde(default)]
    x_column: Option<String>,
    #[serde(default)]
    y_column: Option<String>,
    #[serde(default)]
    z_column: Option<String>,
    #[serde(default)]
    value_column: Option<String>,
    #[serde(default)]
    session_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FloodQueryHttpReq {
    name: String,
    x_lo: i64,
    x_hi: i64,
    y_lo: i64,
    y_hi: i64,
    z_lo: i64,
    z_hi: i64,
}

fn default_jcol_v3_seg_rows() -> usize {
    16_384
}

#[derive(Debug, Deserialize)]
struct JcolV3CascadeHttpReq {
    handle: String,
    #[serde(default = "default_jfl3_action")]
    action: String,
    #[serde(default)]
    values: Vec<i64>,
    #[serde(default)]
    table: Option<String>,
    #[serde(default)]
    column: Option<String>,
    #[serde(default = "default_jcol_v3_seg_rows")]
    seg_rows: usize,
    #[serde(default)]
    lo: i64,
    #[serde(default)]
    hi: i64,
    #[serde(default)]
    session_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct InspectQuantumCadProteomicsHttpReq {
    #[serde(default)]
    world: Option<String>,
    path: String,
    #[serde(default = "default_max_spans_64")]
    max_spans: usize,
}

#[derive(Debug, Deserialize)]
struct AbacusCalibrateHttpReq {
    session: String,
    #[serde(default)]
    exploration_c: Option<f64>,
    #[serde(default)]
    arms: Vec<joule_db_query::abacus_bandit::AbacusArmSpec>,
    #[serde(default)]
    observations: Vec<joule_db_query::abacus_bandit::AbacusObservation>,
    #[serde(default)]
    min_quality: Option<f64>,
    #[serde(default)]
    max_joules: Option<f64>,
    #[serde(default)]
    max_cost_usd: Option<f64>,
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
                    if let Some(sc) = req.scope {
                        sql.push_str(&format!(" SCOPE '{}'", sc.replace('\'', "''")));
                    }
                    if let Some(part) = req.partition_id {
                        sql.push_str(&format!(" PARTITION '{}'", part.replace('\'', "''")));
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
        .route(
            "/api/v1/worlds/{world}/blobs",
            post(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 Json(req): Json<PutChunkedBlobHttpReq>| async move {
                    let strat = crate::lore_world::ChunkStrategy::parse_opt(
                        req.strategy.as_deref(),
                        req.fixed_chunk_bytes,
                    );
                    let actor = req.actor.as_deref().unwrap_or("http-blob");
                    let res = (|| -> Result<crate::lore_world::PutChunkedBlobReceipt, QueryErrorResponse> {
                        if !req.sparse_extents_base64.is_empty() {
                            let mut decoded: Vec<(u64, Vec<u8>)> =
                                Vec::with_capacity(req.sparse_extents_base64.len());
                            for (off, b64) in &req.sparse_extents_base64 {
                                let b = base64::engine::general_purpose::STANDARD
                                    .decode(b64.trim())
                                    .map_err(|e| {
                                        QueryErrorResponse::execution_error(&format!(
                                            "invalid base64 extent: {e}"
                                        ))
                                    })?;
                                decoded.push((*off, b));
                            }
                            let refs: Vec<crate::lore_world::SparseDataExtent<'_>> = decoded
                                .iter()
                                .map(|(off, b)| crate::lore_world::SparseDataExtent {
                                    offset: *off,
                                    data: b.as_slice(),
                                })
                                .collect();
                            st.world_rt.put_sparse_blob(
                                &world,
                                &req.path,
                                req.logical_size.unwrap_or(0),
                                &refs,
                                strat,
                                actor,
                                req.unmergeable,
                            )
                        } else {
                            let raw = if let Some(b64) = req.content_base64 {
                                base64::engine::general_purpose::STANDARD
                                    .decode(b64.trim())
                                    .map_err(|e| {
                                        QueryErrorResponse::execution_error(&format!(
                                            "invalid base64 content: {e}"
                                        ))
                                    })?
                            } else {
                                req.content_utf8.unwrap_or_default().into_bytes()
                            };
                            if let Some(lsz) = req.logical_size {
                                let refs = if raw.is_empty() {
                                    Vec::new()
                                } else {
                                    vec![crate::lore_world::SparseDataExtent {
                                        offset: 0,
                                        data: &raw,
                                    }]
                                };
                                st.world_rt.put_sparse_blob(
                                    &world,
                                    &req.path,
                                    lsz,
                                    &refs,
                                    strat,
                                    actor,
                                    req.unmergeable,
                                )
                            } else {
                                st.world_rt.put_chunked_blob(
                                    &world,
                                    &req.path,
                                    &raw,
                                    strat,
                                    actor,
                                    req.unmergeable,
                                )
                            }
                        }
                    })();
                    lore_json_resp(res, "receipt")
                },
            )
            .layer(DefaultBodyLimit::max(256 * 1024 * 1024)),
        )
        .route(
            "/api/v1/worlds/{world}/blobs/raw",
            put(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 Query(q): Query<PutRawBlobHttpQuery>,
                 body: axum::body::Bytes| async move {
                    let strat = crate::lore_world::ChunkStrategy::parse_opt(
                        q.strategy.as_deref(),
                        q.fixed_chunk_bytes,
                    );
                    let actor = q.actor.as_deref().unwrap_or("http-raw-blob");
                    lore_json_resp(
                        st.world_rt.put_chunked_blob(
                            &world,
                            &q.path,
                            &body,
                            strat,
                            actor,
                            q.unmergeable,
                        ),
                        "receipt",
                    )
                },
            )
            .layer(DefaultBodyLimit::max(256 * 1024 * 1024)),
        )
        .route(
            "/api/v1/worlds/{world}/blobs/range",
            get(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 Query(q): Query<ReadRangeHttpQuery>| async move {
                    let off = q.offset.unwrap_or(0);
                    let ln = q.len.unwrap_or(4096);
                    match st.world_rt.read_effective_range(&world, &q.path, off, ln) {
                        Ok(Some((slice, total_size))) => {
                            let b64 = base64::engine::general_purpose::STANDARD.encode(&slice);
                            let utf8 = String::from_utf8(slice.clone()).ok();
                            (
                                StatusCode::OK,
                                Json(serde_json::json!({
                                    "ok": true,
                                    "world": world,
                                    "path": q.path,
                                    "offset": off,
                                    "byte_len": slice.len(),
                                    "logical_size": total_size,
                                    "base64": b64,
                                    "utf8": utf8,
                                })),
                            )
                                .into_response()
                        }
                        Ok(None) => (
                            StatusCode::NOT_FOUND,
                            Json(serde_json::json!({
                                "ok": false,
                                "code": "42704",
                                "error": format!("file '{}' not found in world '{}'", q.path, world),
                            })),
                        )
                            .into_response(),
                        Err(e) => lore_err_resp(e),
                    }
                },
            ),
        )
        .route(
            "/api/v1/worlds/locks",
            get(|State(st): State<WorldHttpState>| async move {
                (
                    StatusCode::OK,
                    Json(serde_json::json!({
                        "ok": true,
                        "locks": st.world_rt.lore().list_locks(),
                    })),
                )
                    .into_response()
            }),
        )
        .route(
            "/api/v1/worlds/{world}/locks",
            post(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 Json(req): Json<LockAssetHttpReq>| async move {
                    let actor = req.actor.as_deref().unwrap_or("http-actor");
                    lore_json_resp(
                        st.world_rt
                            .acquire_world_lock(&world, &req.path, actor, req.ttl_ms),
                        "lock",
                    )
                },
            )
            .delete(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 Json(req): Json<LockAssetHttpReq>| async move {
                    lore_json_resp(
                        st.world_rt
                            .release_world_lock(&world, &req.path, req.force),
                        "released",
                    )
                },
            ),
        )
        .route(
            "/api/v1/worlds/scopes",
            get(|State(st): State<WorldHttpState>| async move {
                (
                    StatusCode::OK,
                    Json(serde_json::json!({
                        "ok": true,
                        "scopes": st.world_rt.lore().list_scopes(),
                    })),
                )
                    .into_response()
            })
            .post(
                |State(st): State<WorldHttpState>, Json(req): Json<CreateScopeHttpReq>| async move {
                    let res = if req.archive {
                        st.world_rt.lore().archive_scope(&req.name)
                    } else {
                        st.world_rt.lore().ensure_scope(
                            &req.name,
                            req.description.as_deref().unwrap_or("HTTP lock scope"),
                        )
                    };
                    lore_json_resp(res, "scope")
                },
            ),
        )
        .route(
            "/api/v1/worlds/{world}/obliterate",
            post(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 Json(req): Json<ObliterateHttpReq>| async move {
                    lore_json_resp(
                        st.world_rt
                            .lore()
                            .obliterate(&world, &req.selector, req.dry_run, req.force),
                        "obliterate",
                    )
                },
            ),
        )
        .route(
            "/api/v1/worlds/{world}/links",
            get(
                |State(st): State<WorldHttpState>, Path(world): Path<String>| async move {
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "world": world,
                            "links": st.world_rt.lore().links_for_world(&world),
                        })),
                    )
                        .into_response()
                },
            )
            .post(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 Json(req): Json<AddWorldLinkHttpReq>| async move {
                    if !st.world_rt.has_world(&req.target_world) {
                        return lore_err_resp(QueryErrorResponse::execution_error(&format!(
                            "target world '{}' not found",
                            req.target_world
                        )));
                    }
                    lore_json_resp(
                        st.world_rt.lore().add_world_link(
                            &world,
                            &req.mount_prefix,
                            &req.target_world,
                            req.source_prefix.as_deref().unwrap_or("/"),
                            req.pinned_commit_id,
                            req.auto_follow,
                        ),
                        "link",
                    )
                },
            ),
        )
        .route(
            "/api/v1/worlds/{world}/layers",
            get(
                |State(st): State<WorldHttpState>, Path(world): Path<String>| async move {
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "world": world,
                            "layers": st.world_rt.lore().layers_for_world(&world),
                        })),
                    )
                        .into_response()
                },
            )
            .post(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 Json(req): Json<AddWorldLayerHttpReq>| async move {
                    if !st.world_rt.has_world(&req.source_world) {
                        return lore_err_resp(QueryErrorResponse::execution_error(&format!(
                            "source world '{}' not found",
                            req.source_world
                        )));
                    }
                    lore_json_resp(
                        st.world_rt.lore().add_world_layer(
                            &world,
                            &req.mount_prefix,
                            &req.source_world,
                            req.source_prefix.as_deref().unwrap_or("/"),
                            req.priority.unwrap_or(10),
                        ),
                        "layer",
                    )
                },
            )
            .delete(
                |State(st): State<WorldHttpState>, Path(world): Path<String>| async move {
                    let removed = st.world_rt.lore().clear_world_layers(&world);
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({ "ok": true, "world": world, "removed": removed })),
                    )
                        .into_response()
                },
            ),
        )
        .route(
            "/api/v1/worlds/{world}/view",
            get(
                |State(st): State<WorldHttpState>, Path(world): Path<String>| async move {
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "world": world,
                            "view": st.world_rt.lore().get_world_view(&world),
                            "visible_paths": st.world_rt.list_effective_paths(&world, true),
                        })),
                    )
                        .into_response()
                },
            )
            .post(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 Json(req): Json<SetWorldViewHttpReq>| async move {
                    lore_json_resp(
                        st.world_rt.lore().set_world_view(&world, req.rules),
                        "view",
                    )
                },
            ),
        )
        .route(
            "/api/v1/worlds/{world}/prefetch",
            post(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 body: Option<Json<PrefetchWorldHttpReq>>| async move {
                    let req = body.map(|Json(r)| r).unwrap_or_default();
                    lore_json_resp(
                        st.world_rt
                            .lore()
                            .prefetch_from_trace(&world, req.source_trace_world.as_deref()),
                        "prefetch",
                    )
                },
            ),
        )
        .route(
            "/api/v1/worlds/partitions/fork",
            post(
                |State(st): State<WorldHttpState>,
                 Json(req): Json<PartitionForkHttpReq>| async move {
                    let auth = if req.authorized_partitions.is_empty() {
                        vec![req.src_partition.clone(), req.dst_partition.clone()]
                    } else {
                        req.authorized_partitions
                    };
                    let res = if let Some(ref addr_str) = req.fragment_address {
                        let Some(addr) = crate::lore_world::FragmentAddress::parse(addr_str) else {
                            return lore_err_resp(QueryErrorResponse::syntax_error(
                                "expected '<blake3_64>:<context_32>' in fragment_address",
                                1,
                                1,
                            ));
                        };
                        st.world_rt.lore().copy_fragment_across_partitions(
                            &req.src_partition,
                            &req.dst_partition,
                            &auth,
                            &addr,
                        )
                    } else {
                        st.world_rt.lore().fork_partition_copy_on_read(
                            &req.src_partition,
                            &req.dst_partition,
                            &auth,
                        )
                    };
                    lore_json_resp(res, "partition_transfer")
                },
            ),
        )
        .route(
            "/api/v1/worlds/fragments/checkpoint",
            post(
                |State(st): State<WorldHttpState>, Json(req): Json<PackfileHttpReq>| async move {
                    lore_json_resp(
                        st.world_rt
                            .lore()
                            .checkpoint_packfile(std::path::Path::new(&req.path)),
                        "checkpoint",
                    )
                },
            ),
        )
        .route(
            "/api/v1/worlds/fragments/load",
            post(
                |State(st): State<WorldHttpState>, Json(req): Json<PackfileHttpReq>| async move {
                    lore_json_resp(
                        st.world_rt
                            .lore()
                            .load_packfile(std::path::Path::new(&req.path)),
                        "fragments_loaded",
                    )
                },
            ),
        )
        .route(
            "/api/v1/worlds/{world}/lore/ingest",
            post(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 Json(req): Json<crate::lore_world::LoreSeamIngestReq>| async move {
                    lore_json_resp(st.world_rt.lore().ingest_lore_seam(&world, &req), "seam")
                },
            ),
        )
        .route(
            "/api/v1/worlds/{world}/lore/manifest",
            get(
                |State(st): State<WorldHttpState>, Path(world): Path<String>| async move {
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "manifest": st.world_rt.lore().export_lore_manifest(&world),
                        })),
                    )
                        .into_response()
                },
            ),
        )
        .route(
            "/api/v1/worlds/{world}/media/index",
            post(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 body: Option<Json<crate::binary_media_cas::BinaryMediaIndexRequest>>| async move {
                    let req = body.map(|Json(r)| r).unwrap_or_default();
                    let scholar = st.executor.scholar_morphic_runtime();
                    lore_json_resp(
                        crate::binary_media_cas::index_world_binary_media(
                            &st.world_rt,
                            scholar.as_deref(),
                            &world,
                            &req,
                        ),
                        "media_index",
                    )
                },
            ),
        )
        .route(
            "/api/v1/worlds/{world}/media/spans",
            get(
                |State(st): State<WorldHttpState>, Path(world): Path<String>| async move {
                    let spans = st.world_rt.lore().list_media_spans(Some(&world));
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "world": world,
                            "count": spans.len(),
                            "spans": spans,
                        })),
                    )
                        .into_response()
                },
            ),
        )
        .route(
            "/api/v1/worlds/{world}/media/inspect",
            get(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 axum::extract::Query(q): axum::extract::Query<
                    std::collections::HashMap<String, String>,
                 >| async move {
                    let path = q.get("path").map(String::as_str).unwrap_or("/");
                    match crate::binary_media_cas::inspect_world_binary_header(
                        &st.world_rt,
                        &world,
                        path,
                    ) {
                        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
                        Err(e) => lore_err_resp(e),
                    }
                },
            ),
        )
        .route(
            "/api/v1/worlds/formats",
            get(|| async move {
                (
                    StatusCode::OK,
                    Json(crate::binary_media_cas::list_supported_binary_formats()),
                )
                    .into_response()
            }),
        )
        .route(
            "/api/v1/worlds/{world}/media/formats",
            get(|Path(world): Path<String>| async move {
                let mut val = crate::binary_media_cas::list_supported_binary_formats();
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("world".into(), serde_json::Value::String(world));
                }
                (StatusCode::OK, Json(val)).into_response()
            }),
        )
        .route(
            "/api/v1/semantic/cascade",
            post(
                |State(st): State<WorldHttpState>, Json(req): Json<SemanticCascadeHttpReq>| async move {
                    let tau_low = req.tau_low.unwrap_or(0.18).clamp(0.0, 0.99);
                    let tau_high = req.tau_high.unwrap_or(0.68).clamp(tau_low + 0.01, 1.0);
                    let top_k = req.top_k.unwrap_or(16).clamp(1, 2048);
                    if !req.candidates.is_empty() {
                        let pairs: Vec<(String, String)> = req
                            .candidates
                            .into_iter()
                            .map(|c| (c.id, c.text))
                            .collect();
                        let receipt = joule_db_query::semantic_cascade::lotus_confidence_cascade(
                            &pairs,
                            &req.query,
                            tau_low,
                            tau_high,
                            top_k,
                        );
                        return (
                            StatusCode::OK,
                            Json(serde_json::json!({
                                "ok": true,
                                "receipt": receipt,
                            })),
                        )
                            .into_response();
                    }
                    let Some(table) = req.table.as_deref() else {
                        return lore_err_resp(QueryErrorResponse {
                            code: "42601".into(),
                            message: "provide either `candidates` or (`table` + `column`)".into(),
                            line: None,
                            column: None,
                        });
                    };
                    let col = req.column.as_deref().unwrap_or("body");
                    let safe_tbl: String = table
                        .chars()
                        .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect();
                    let safe_col: String = col
                        .chars()
                        .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect();
                    let safe_q = req.query.replace('\'', "''");
                    exec_world_sql_http(
                        &st.executor,
                        format!(
                            "SELECT * FROM SEM_CASCADE('{safe_tbl}', '{safe_col}', '{safe_q}', {tau_low}, {tau_high}, {top_k})"
                        ),
                    )
                },
            ),
        )
        .route(
            "/api/v1/query/free_join",
            post(
                |State(st): State<WorldHttpState>, Json(req): Json<FreeJoinHttpReq>| async move {
                    let atoms = match joule_db_query::free_join::parse_free_join_spec(&req.spec) {
                        Ok(a) => a,
                        Err(msg) => {
                            return lore_err_resp(QueryErrorResponse {
                                code: "42601".into(),
                                message: msg,
                                line: None,
                                column: None,
                            });
                        }
                    };
                    if !req.relations.is_empty() {
                        let rels: Vec<joule_db_query::free_join::FreeJoinRelation> = req
                            .relations
                            .into_iter()
                            .map(|r| {
                                let ar = r.arity.unwrap_or_else(|| {
                                    r.rows.first().map_or(2, Vec::len)
                                });
                                joule_db_query::free_join::FreeJoinRelation::from_rows(
                                    r.name, ar, &r.rows,
                                )
                            })
                            .collect();
                        return match joule_db_query::free_join::execute_free_join(
                            &atoms,
                            &rels,
                            req.output_vars.as_deref(),
                            Some(req.max_rows.unwrap_or(1_000)),
                        ) {
                            Ok(receipt) => (
                                StatusCode::OK,
                                Json(serde_json::json!({
                                    "ok": true,
                                    "receipt": receipt,
                                })),
                            )
                                .into_response(),
                            Err(msg) => lore_err_resp(QueryErrorResponse::execution_error(&msg)),
                        };
                    }
                    let max_r = req.max_rows.unwrap_or(1_000).clamp(1, 100_000);
                    let safe_spec = req.spec.replace('\'', "''");
                    exec_world_sql_http(
                        &st.executor,
                        format!("SELECT * FROM FREE_JOIN('{safe_spec}', {max_r})"),
                    )
                },
            ),
        )
        .route(
            "/api/v1/semantic/plan",
            post(
                |State(st): State<WorldHttpState>, Json(req): Json<PalimpzestHttpReq>| async move {
                    let mut preds = req.predicates;
                    if preds.is_empty()
                        && let Some(ref q) = req.query
                    {
                        preds = joule_db_query::palimpzest::parse_semantic_predicates(q, 0.30);
                    }
                    if preds.is_empty() {
                        return lore_err_resp(QueryErrorResponse {
                            code: "42601".into(),
                            message: "provide `predicates` or `query`".into(),
                            line: None,
                            column: None,
                        });
                    }
                    let pairs: Vec<(String, String)> = if !req.candidates.is_empty() {
                        req.candidates.into_iter().map(|c| (c.id, c.text)).collect()
                    } else if let Some(ref table) = req.table {
                        let safe_tbl: String = table
                            .chars()
                            .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
                            .collect();
                        let col = req.column.as_deref().unwrap_or("body");
                        let sub = st.executor.execute(&crate::query::QueryRequest {
                            sql: format!("SELECT * FROM {safe_tbl}"),
                            ..Default::default()
                        });
                        let resp = match sub {
                            Ok(r) => r,
                            Err(e) => return lore_err_resp(e),
                        };
                        let Some(t_idx) = resp
                            .columns
                            .iter()
                            .position(|c| c.eq_ignore_ascii_case(col))
                        else {
                            return lore_err_resp(QueryErrorResponse::execution_error(&format!(
                                "column '{col}' not found in '{safe_tbl}'"
                            )));
                        };
                        let id_idx = resp
                            .columns
                            .iter()
                            .position(|c| c.eq_ignore_ascii_case("id"))
                            .unwrap_or(0);
                        let mut v = Vec::with_capacity(resp.rows.len());
                        for (ri, r) in resp.rows.iter().enumerate() {
                            if let Some(serde_json::Value::String(txt)) = r.get(t_idx) {
                                let rid = match r.get(id_idx) {
                                    Some(serde_json::Value::String(s)) => s.clone(),
                                    Some(serde_json::Value::Number(n)) => n.to_string(),
                                    _ => (ri + 1).to_string(),
                                };
                                v.push((rid, txt.clone()));
                            }
                        }
                        v
                    } else {
                        return lore_err_resp(QueryErrorResponse {
                            code: "42601".into(),
                            message: "provide `candidates` or (`table` + `column`)".into(),
                            line: None,
                            column: None,
                        });
                    };

                    match joule_db_query::palimpzest::plan_and_execute_palimpzest(
                        &pairs,
                        &joule_db_query::palimpzest::PalimpzestPlanRequest {
                            predicates: preds,
                            relational_selectivity: req.relational_selectivity,
                            min_quality: req.min_quality,
                            max_energy_uj: req.max_energy_uj,
                            max_latency_ms: req.max_latency_ms,
                            policy: req.policy,
                            top_k: req.top_k,
                        },
                    ) {
                        Ok(receipt) => (
                            StatusCode::OK,
                            Json(serde_json::json!({
                                "ok": true,
                                "receipt": receipt,
                            })),
                        )
                            .into_response(),
                        Err(msg) => lore_err_resp(QueryErrorResponse::execution_error(&msg)),
                    }
                },
            ),
        )
        .route(
            "/api/v1/oltp/combiner-stats",
            get(|State(st): State<WorldHttpState>| async move {
                let stats = st.executor.oltp_combiner_stats().unwrap_or_default();
                (
                    StatusCode::OK,
                    Json(serde_json::json!({
                        "ok": true,
                        "combiner": stats,
                    })),
                )
                    .into_response()
            }),
        )
        .route(
            "/api/v1/vector/acorn-rabitq/upsert",
            post(
                |State(st): State<WorldHttpState>, Json(req): Json<AcornRabitqUpsertHttpReq>| async move {
                    let Some(rt) = st.executor.sota_frontier_runtime() else {
                        return lore_err_resp(QueryErrorResponse::execution_error(
                            "SotaFrontierRuntime unavailable",
                        ));
                    };
                    let inferred_dim = req
                        .dim
                        .or_else(|| req.nodes.first().map(|n| n.vector.len()))
                        .unwrap_or(16)
                        .max(4);
                    let mut wreg = rt.acorn_rabitq.write().unwrap_or_else(|p| p.into_inner());
                    let node_cnt: usize;
                    let ex_b: u8;
                    if let Some(existing) = wreg.get_mut(&req.index) {
                        for n in req.nodes {
                            existing.upsert(n);
                        }
                        node_cnt = existing.len();
                        ex_b = req.ex_bits.unwrap_or(2);
                    } else {
                        let mut cfg =
                            joule_db_query::acorn_rabitq::AcornRabitqConfig::new(inferred_dim);
                        if let Some(b) = req.ex_bits {
                            cfg.ex_bits = b;
                        }
                        if let Some(md) = req.max_degree {
                            cfg.max_degree = md;
                        }
                        if let Some(er) = req.exact_rerank {
                            cfg.exact_rerank = er;
                        }
                        ex_b = cfg.ex_bits;
                        let built = joule_db_query::acorn_rabitq::AcornRabitqIndex::build_batch(
                            cfg, req.nodes,
                        );
                        node_cnt = built.len();
                        wreg.insert(req.index.clone(), built);
                    }
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "index": req.index,
                            "total_nodes": node_cnt,
                            "dim": inferred_dim,
                            "ex_bits": ex_b,
                        })),
                    )
                        .into_response()
                },
            ),
        )
        .route(
            "/api/v1/vector/acorn-rabitq/search",
            post(
                |State(st): State<WorldHttpState>, Json(req): Json<AcornRabitqSearchHttpReq>| async move {
                    let Some(rt) = st.executor.sota_frontier_runtime() else {
                        return lore_err_resp(QueryErrorResponse::execution_error(
                            "SotaFrontierRuntime unavailable",
                        ));
                    };
                    let mut preds = req.predicates;
                    if let Some(ref fs) = req.filter {
                        preds.extend(
                            joule_db_query::acorn_rabitq::AttributePredicate::parse_filter_spec(fs),
                        );
                    }
                    let k = req.top_k.unwrap_or(10).clamp(1, 1_000);
                    let ef = req.ef_search.unwrap_or_else(|| k.saturating_mul(6).max(32));
                    let rreg = rt.acorn_rabitq.read().unwrap_or_else(|p| p.into_inner());
                    let Some(idx) = rreg.get(&req.index) else {
                        return lore_err_resp(QueryErrorResponse::execution_error(&format!(
                            "ACORN-RaBitQ index '{}' not found",
                            req.index
                        )));
                    };
                    let report = idx.search(&req.query, &preds, k, ef);
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "index": req.index,
                            "report": report,
                        })),
                    )
                        .into_response()
                },
            ),
        )
        .route(
            "/api/v1/graphrag/ppr-incremental/init",
            post(
                |State(st): State<WorldHttpState>, Json(req): Json<IncrementalPprInitHttpReq>| async move {
                    let Some(rt) = st.executor.sota_frontier_runtime() else {
                        return lore_err_resp(QueryErrorResponse::execution_error(
                            "SotaFrontierRuntime unavailable",
                        ));
                    };
                    let edges_vec: Vec<(u64, u64)> =
                        req.edges.into_iter().map(|[u, v]| (u, v)).collect();
                    let sess = joule_db_query::acorn_rabitq::IncrementalPprSession::new(
                        &req.nodes,
                        &edges_vec,
                        &req.seed_weights,
                        req.damping.unwrap_or(0.85),
                        req.epsilon.unwrap_or(1e-7),
                    );
                    let k = req.top_k.unwrap_or(10).clamp(1, 1_000);
                    let top = sess.top_k(k);
                    let l1_err = sess.verify_l1_against_exact(80);
                    let mut wreg = rt.incremental_ppr.write().unwrap_or_else(|p| p.into_inner());
                    wreg.insert(req.session.clone(), sess);
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "session": req.session,
                            "l1_error_vs_exact_power_iter": l1_err,
                            "top_nodes": top,
                        })),
                    )
                        .into_response()
                },
            ),
        )
        .route(
            "/api/v1/graphrag/ppr-incremental/delta",
            post(
                |State(st): State<WorldHttpState>, Json(req): Json<IncrementalPprDeltaHttpReq>| async move {
                    let Some(rt) = st.executor.sota_frontier_runtime() else {
                        return lore_err_resp(QueryErrorResponse::execution_error(
                            "SotaFrontierRuntime unavailable",
                        ));
                    };
                    let added: Vec<(u64, u64)> =
                        req.added_edges.into_iter().map(|[u, v]| (u, v)).collect();
                    let removed: Vec<(u64, u64)> =
                        req.removed_edges.into_iter().map(|[u, v]| (u, v)).collect();
                    let k = req.top_k.unwrap_or(10).clamp(1, 1_000);
                    let mut wreg = rt.incremental_ppr.write().unwrap_or_else(|p| p.into_inner());
                    let Some(sess) = wreg.get_mut(&req.session) else {
                        return lore_err_resp(QueryErrorResponse::execution_error(&format!(
                            "Incremental PPR session '{}' not found",
                            req.session
                        )));
                    };
                    let receipt = sess.apply_edge_deltas(&added, &removed, k);
                    let do_verify = req.verify_exact.unwrap_or(receipt.node_count <= 512);
                    let l1_err = if do_verify {
                        Some(sess.verify_l1_against_exact(80))
                    } else {
                        None
                    };
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "session": req.session,
                            "l1_error_vs_exact_power_iter": l1_err,
                            "receipt": receipt,
                        })),
                    )
                        .into_response()
                },
            ),
        )
        .route(
            "/api/v1/sql/reg-vm/eval",
            post(
                |State(st): State<WorldHttpState>, Json(req): Json<RegVmEvalHttpReq>| async move {
                    let outputs = match joule_db_query::reg_expr_vm::RegExprAst::parse_named_outputs(
                        &req.expressions,
                    ) {
                        Ok(o) => o,
                        Err(e) => {
                            return lore_err_resp(QueryErrorResponse::execution_error(&e));
                        }
                    };
                    let flts = match req
                        .filters
                        .as_deref()
                        .map(joule_db_query::reg_expr_vm::RegExprAst::parse_filter_specs)
                        .transpose()
                    {
                        Ok(f) => f.unwrap_or_default(),
                        Err(e) => {
                            return lore_err_resp(QueryErrorResponse::execution_error(&e));
                        }
                    };
                    let prog = match joule_db_query::reg_expr_vm::CompiledRegProgram::compile(
                        &outputs, &flts,
                    ) {
                        Ok(p) => p,
                        Err(e) => {
                            return lore_err_resp(QueryErrorResponse::execution_error(&e));
                        }
                    };
                    let mut cols_map: BTreeMap<String, Vec<f64>> = req
                        .columns
                        .into_iter()
                        .map(|(k, v)| (k.to_ascii_lowercase(), v))
                        .collect();
                    if cols_map.is_empty()
                        && let Some(ref tbl) = req.table
                    {
                        let safe_tbl: String = tbl
                            .chars()
                            .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
                            .collect();
                        let col_list = prog.column_names.join(", ");
                        match st.executor.execute(&crate::query::QueryRequest {
                            sql: format!("SELECT {col_list} FROM {safe_tbl}"),
                            ..Default::default()
                        }) {
                            Ok(scan) => {
                                for (ci, cn) in prog.column_names.iter().enumerate() {
                                    let mut vec_col = Vec::with_capacity(scan.rows.len());
                                    for r in &scan.rows {
                                        let v = r
                                            .get(ci)
                                            .and_then(|x| {
                                                x.as_f64().or_else(|| x.as_i64().map(|k| k as f64))
                                            })
                                            .unwrap_or(0.0);
                                        vec_col.push(v);
                                    }
                                    cols_map.insert(cn.clone(), vec_col);
                                }
                            }
                            Err(err) => return lore_err_resp(err),
                        }
                    }
                    match prog.eval_aggregate_sum(&cols_map) {
                        Ok(summary) => (
                            StatusCode::OK,
                            Json(serde_json::json!({
                                "ok": true,
                                "summary": summary,
                            })),
                        )
                            .into_response(),
                        Err(e) => lore_err_resp(QueryErrorResponse::execution_error(&e)),
                    }
                },
            ),
        )
        .route(
            "/api/v1/dbsp/join-delta/init",
            post(
                |State(st): State<WorldHttpState>, Json(req): Json<DbspJoinInitHttpReq>| async move {
                    let Some(rt) = st.executor.sota_frontier_runtime() else {
                        return lore_err_resp(QueryErrorResponse::execution_error(
                            "SotaFrontierRuntime unavailable",
                        ));
                    };
                    let mop = req
                        .measure_op
                        .as_deref()
                        .map(joule_db_query::dbsp_join_ivm::DbspJoinMeasureOp::parse_str)
                        .unwrap_or_default();
                    let use_r = req.use_right_group_key.unwrap_or(true);
                    let mut sess =
                        joule_db_query::dbsp_join_ivm::DbspJoinIvmSession::new(mop, use_r);
                    let verify = req.verify_exact.unwrap_or(true);
                    let receipt =
                        sess.apply_deltas(&req.initial_left, &req.initial_right, verify);
                    let mut wreg = rt.dbsp_join_ivm.write().unwrap_or_else(|p| p.into_inner());
                    wreg.insert(req.session.clone(), sess);
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "session": req.session,
                            "receipt": receipt,
                        })),
                    )
                        .into_response()
                },
            ),
        )
        .route(
            "/api/v1/dbsp/join-delta/apply",
            post(
                |State(st): State<WorldHttpState>, Json(req): Json<DbspJoinApplyHttpReq>| async move {
                    let Some(rt) = st.executor.sota_frontier_runtime() else {
                        return lore_err_resp(QueryErrorResponse::execution_error(
                            "SotaFrontierRuntime unavailable",
                        ));
                    };
                    let verify = req.verify_exact.unwrap_or(true);
                    let mut wreg = rt.dbsp_join_ivm.write().unwrap_or_else(|p| p.into_inner());
                    let Some(sess) = wreg.get_mut(&req.session) else {
                        return lore_err_resp(QueryErrorResponse::execution_error(&format!(
                            "DBSP join session '{}' not found",
                            req.session
                        )));
                    };
                    let receipt = sess.apply_deltas(&req.delta_left, &req.delta_right, verify);
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "session": req.session,
                            "receipt": receipt,
                        })),
                    )
                        .into_response()
                },
            ),
        )
        .route(
            "/api/v1/semantic/abacus/calibrate",
            post(
                |State(st): State<WorldHttpState>, Json(req): Json<AbacusCalibrateHttpReq>| async move {
                    let Some(rt) = st.executor.sota_frontier_runtime() else {
                        return lore_err_resp(QueryErrorResponse::execution_error(
                            "SotaFrontierRuntime unavailable",
                        ));
                    };
                    let min_q = req.min_quality.unwrap_or(0.85).clamp(0.0, 1.0);
                    let exp_c = req.exploration_c.unwrap_or(0.8);
                    let mut wreg = rt.abacus_bandit.write().unwrap_or_else(|p| p.into_inner());
                    let sess = wreg.entry(req.session.clone()).or_insert_with(|| {
                        joule_db_query::abacus_bandit::AbacusBanditSession::new(exp_c)
                    });
                    if let Some(c) = req.exploration_c {
                        sess.exploration_c = c.clamp(0.05, 4.0);
                    }
                    if !req.arms.is_empty() {
                        sess.upsert_arms(&req.arms);
                    }
                    let accepted = if !req.observations.is_empty() {
                        sess.observe_batch(&req.observations)
                    } else {
                        0
                    };
                    let Some(recommendation) =
                        sess.recommend(min_q, req.max_joules, req.max_cost_usd)
                    else {
                        return lore_err_resp(QueryErrorResponse::execution_error(
                            "Abacus bandit session has zero registered operator arms",
                        ));
                    };
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "session": req.session,
                            "observations_accepted": accepted,
                            "recommendation": recommendation,
                        })),
                    )
                        .into_response()
                },
            ),
        )
        .route(
            "/api/v1/dbsp/join-delta/sync-tables",
            post(
                |State(st): State<WorldHttpState>,
                 Json(req): Json<DbspJoinSyncTablesHttpReq>| async move {
                    let mop = req
                        .measure_op
                        .as_deref()
                        .map(joule_db_query::dbsp_join_ivm::DbspJoinMeasureOp::parse_str)
                        .unwrap_or_default();
                    let use_r = req.use_right_group_key.unwrap_or(true);
                    let sync_receipt = match st.executor.sync_dbsp_join_tables(
                        &req.session,
                        (
                            &req.left_table,
                            &req.left_id_col,
                            &req.left_join_col,
                            &req.left_group_col,
                            &req.left_measure_col,
                        ),
                        (
                            &req.right_table,
                            &req.right_id_col,
                            &req.right_join_col,
                            &req.right_group_col,
                            &req.right_measure_col,
                        ),
                        mop,
                        use_r,
                        req.verify_exact,
                        None,
                    ) {
                        Ok(r) => r,
                        Err(e) => return lore_err_resp(e),
                    };
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "session": req.session,
                            "sync_receipt": sync_receipt,
                        })),
                    )
                        .into_response()
                },
            ),
        )
        .route(
            "/api/v1/index/roaring/upsert",
            post(
                |State(st): State<WorldHttpState>, Json(req): Json<RoaringUpsertHttpReq>| async move {
                    let Some(rt) = st.executor.sota_frontier_runtime() else {
                        return lore_err_resp(QueryErrorResponse::execution_error(
                            "SotaFrontierRuntime unavailable",
                        ));
                    };
                    let mut wmap = rt.roaring_bitmaps.write().unwrap_or_else(|p| p.into_inner());
                    if req.replace.unwrap_or(false) {
                        wmap.remove(&req.name);
                    }
                    let bm = wmap.entry(req.name.clone()).or_default();
                    bm.insert_slice(&req.ids);
                    for &[lo, hi] in &req.ranges {
                        bm.insert_range_inclusive(lo, hi);
                    }
                    if let Some(ref sp) = req.spec {
                        bm.insert_spec(sp);
                    }
                    bm.run_optimize();
                    let stats = bm.stats();
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "name": req.name,
                            "stats": stats,
                        })),
                    )
                        .into_response()
                },
            ),
        )
        .route(
            "/api/v1/index/roaring/intersect",
            post(
                |State(st): State<WorldHttpState>,
                 Json(req): Json<RoaringIntersectHttpReq>| async move {
                    use joule_db_query::roaring_hybrid::{RoaringBitmap32, RoaringSetOpReceipt};
                    let Some(rt) = st.executor.sota_frontier_runtime() else {
                        return lore_err_resp(QueryErrorResponse::execution_error(
                            "SotaFrontierRuntime unavailable",
                        ));
                    };
                    if req.bitmaps.is_empty() {
                        return lore_err_resp(QueryErrorResponse::execution_error(
                            "bitmaps must contain at least one named RoaringBitmap32",
                        ));
                    }
                    let rmap = rt.roaring_bitmaps.read().unwrap_or_else(|p| p.into_inner());
                    let mut refs: Vec<&RoaringBitmap32> = Vec::with_capacity(req.bitmaps.len());
                    for nm in &req.bitmaps {
                        let Some(b) = rmap.get(nm) else {
                            return lore_err_resp(QueryErrorResponse::execution_error(&format!(
                                "RoaringBitmap32 '{nm}' not found"
                            )));
                        };
                        refs.push(b);
                    }
                    let op_mode = req
                        .op
                        .as_deref()
                        .unwrap_or("and")
                        .trim()
                        .to_ascii_lowercase();
                    let jaccard_opt = if refs.len() == 2 && req.exclude_bitmaps.is_empty() {
                        Some(refs[0].jaccard(refs[1]))
                    } else {
                        None
                    };
                    let mut out_bm = if op_mode == "or" || op_mode == "union" {
                        let mut u = refs[0].clone();
                        for &b in &refs[1..] {
                            u = u.bitor(b);
                        }
                        u
                    } else {
                        RoaringBitmap32::intersect_all(&refs)
                    };
                    for ex in &req.exclude_bitmaps {
                        if let Some(eb) = rmap.get(ex) {
                            out_bm = out_bm.bitand_not(eb);
                        }
                    }
                    out_bm.run_optimize();
                    let stats = out_bm.stats();
                    let sample_ids =
                        out_bm.to_vec_limit(req.sample_limit.unwrap_or(32).clamp(1, 4096));
                    let receipt = RoaringSetOpReceipt {
                        operation: op_mode,
                        result_cardinality: stats.cardinality,
                        pairwise_jaccard_01: jaccard_opt,
                        stats,
                        sample_ids,
                    };
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "receipt": receipt,
                        })),
                    )
                        .into_response()
                },
            ),
        )
        .route(
            "/api/v1/worlds/{world}/fs/stat-tree",
            get(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 axum::extract::Query(q): axum::extract::Query<
                    std::collections::HashMap<String, String>,
                 >| async move {
                    let prefix = q.get("prefix").map(String::as_str);
                    let stat = st.world_rt.lore().stat_directory_tree(&world, prefix);
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "stat_tree": stat,
                        })),
                    )
                        .into_response()
                },
            ),
        )
        .route(
            "/api/v1/dbsp/cdc-watchers/stats",
            get(|State(st): State<WorldHttpState>| async move {
                let watchers = st.executor.dbsp_cdc_watcher_stats();
                (
                    StatusCode::OK,
                    Json(serde_json::json!({
                        "ok": true,
                        "watched_table_count": watchers.len(),
                        "watchers": watchers,
                    })),
                )
                    .into_response()
            }),
        )
        .route(
            "/api/v1/index/range-filter/build",
            post(
                |State(st): State<WorldHttpState>,
                 Json(req): Json<RangeFilterBuildHttpReq>| async move {
                    use joule_db_query::range_filter::SegmentedRangeFilterIndex;
                    let part_rows = req.partition_rows.unwrap_or(0);
                    let res_bits = req.resolution_bits.unwrap_or(10);
                    if let (Some(tbl), Some(col)) = (req.table.as_deref(), req.column.as_deref()) {
                        return match st.executor.build_range_filter_from_table(
                            &req.name,
                            tbl,
                            col,
                            if part_rows == 0 { 1_024 } else { part_rows },
                            res_bits,
                            None,
                        ) {
                            Ok(stats) => (
                                StatusCode::OK,
                                Json(serde_json::json!({
                                    "ok": true,
                                    "name": req.name,
                                    "stats": stats,
                                })),
                            )
                                .into_response(),
                            Err(e) => lore_err_resp(e),
                        };
                    }
                    let Some(rt) = st.executor.sota_frontier_runtime() else {
                        return lore_err_resp(QueryErrorResponse::execution_error(
                            "SotaFrontierRuntime unavailable",
                        ));
                    };
                    let mut all_keys = req.keys;
                    if let Some(ref sp) = req.spec {
                        all_keys.extend(SegmentedRangeFilterIndex::parse_key_spec(sp));
                    }
                    let idx =
                        SegmentedRangeFilterIndex::build_partitioned(&all_keys, part_rows, res_bits);
                    let stats = idx.stats();
                    let mut wmap = rt.range_filters.write().unwrap_or_else(|p| p.into_inner());
                    wmap.insert(req.name.clone(), idx);
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "name": req.name,
                            "stats": stats,
                        })),
                    )
                        .into_response()
                },
            ),
        )
        .route(
            "/api/v1/index/range-filter/probe",
            post(
                |State(st): State<WorldHttpState>,
                 Json(req): Json<RangeFilterProbeHttpReq>| async move {
                    let Some(rt) = st.executor.sota_frontier_runtime() else {
                        return lore_err_resp(QueryErrorResponse::execution_error(
                            "SotaFrontierRuntime unavailable",
                        ));
                    };
                    let rmap = rt.range_filters.read().unwrap_or_else(|p| p.into_inner());
                    let Some(idx) = rmap.get(&req.name) else {
                        return lore_err_resp(QueryErrorResponse::execution_error(&format!(
                            "SuccinctRangeFilter '{}' not found",
                            req.name
                        )));
                    };
                    let receipt = idx.probe_range(req.lo, req.hi);
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "name": req.name,
                            "receipt": receipt,
                        })),
                    )
                        .into_response()
                },
            ),
        )
        .route(
            "/api/v1/world/binary-cas/domain-summary",
            get(|| async move {
                let catalog = crate::binary_media_cas::list_supported_binary_formats();
                let mut by_domain: std::collections::BTreeMap<String, Vec<String>> =
                    std::collections::BTreeMap::new();
                if let Some(arr) = catalog["formats"].as_array() {
                    for f in arr {
                        let dom = f["domain"].as_str().unwrap_or("Other").to_string();
                        let fmt = f["format"].as_str().unwrap_or("unknown").to_string();
                        by_domain.entry(dom).or_default().push(fmt);
                    }
                }
                (
                    StatusCode::OK,
                    Json(serde_json::json!({
                        "ok": true,
                        "format_count": catalog["format_count"],
                        "domain_count": by_domain.len(),
                        "domains": by_domain,
                    })),
                )
                    .into_response()
            }),
        )
        .route(
            "/api/v1/index/fastlanes/encode",
            post(
                |State(st): State<WorldHttpState>,
                 Json(req): Json<FastLanesEncodeHttpReq>| async move {
                    if let (Some(tbl), Some(col)) = (req.table.as_deref(), req.column.as_deref()) {
                        return match st.executor.encode_fastlanes_from_table(
                            &req.handle,
                            tbl,
                            col,
                            None,
                        ) {
                            Ok(receipt) => (
                                StatusCode::OK,
                                Json(serde_json::json!({
                                    "ok": true,
                                    "receipt": receipt,
                                })),
                            )
                                .into_response(),
                            Err(e) => lore_err_resp(e),
                        };
                    }
                    let Some(rt) = st.executor.sota_frontier_runtime() else {
                        return lore_err_resp(QueryErrorResponse::execution_error(
                            "SotaFrontierRuntime unavailable",
                        ));
                    };
                    let (fl_col, receipt) =
                        joule_db_query::fastlanes_bitpack::FastLanesColumn::encode(
                            &req.handle,
                            &req.values,
                        );
                    let mut wmap = rt.fastlanes_cols.write().unwrap_or_else(|p| p.into_inner());
                    wmap.insert(req.handle.clone(), fl_col);
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "receipt": receipt,
                        })),
                    )
                        .into_response()
                },
            ),
        )
        .route(
            "/api/v1/index/fastlanes/scan",
            post(
                |State(st): State<WorldHttpState>,
                 Json(req): Json<FastLanesScanHttpReq>| async move {
                    let Some(rt) = st.executor.sota_frontier_runtime() else {
                        return lore_err_resp(QueryErrorResponse::execution_error(
                            "SotaFrontierRuntime unavailable",
                        ));
                    };
                    let rmap = rt.fastlanes_cols.read().unwrap_or_else(|p| p.into_inner());
                    let Some(fl) = rmap.get(&req.handle) else {
                        return lore_err_resp(QueryErrorResponse::execution_error(&format!(
                            "FastLanesColumn '{}' not found",
                            req.handle
                        )));
                    };
                    let receipt = fl.scan_between(req.lo, req.hi);
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "receipt": receipt,
                        })),
                    )
                        .into_response()
                },
            ),
        )
        .route(
            "/api/v1/dbsp/multi-join/sync",
            post(
                |State(st): State<WorldHttpState>,
                 Json(req): Json<DbspMultiJoinSyncHttpReq>| async move {
                    let mop = req
                        .measure_op
                        .as_deref()
                        .map(joule_db_query::dbsp_join_ivm::DbspJoinMeasureOp::parse_str)
                        .unwrap_or_default();
                    match st.executor.sync_dbsp_multi_join_tables(
                        &req.session,
                        &req.specs,
                        req.group_table_idx,
                        mop,
                        req.verify_exact,
                        req.session_id.as_deref(),
                    ) {
                        Ok(receipt) => (
                            StatusCode::OK,
                            Json(serde_json::json!({
                                "ok": true,
                                "session": req.session,
                                "receipt": receipt,
                            })),
                        )
                            .into_response(),
                        Err(e) => lore_err_resp(e),
                    }
                },
            ),
        )
        .route(
            "/api/v1/index/pgm/build",
            post(
                |State(st): State<WorldHttpState>, Json(req): Json<PgmBuildHttpReq>| async move {
                    match st.executor.build_pgm_index(
                        &req.name,
                        req.epsilon,
                        &req.keys,
                        req.table.as_deref(),
                        req.column.as_deref(),
                        None,
                    ) {
                        Ok(stats) => (
                            StatusCode::OK,
                            Json(serde_json::json!({
                                "ok": true,
                                "name": req.name,
                                "stats": stats,
                            })),
                        )
                            .into_response(),
                        Err(e) => lore_err_resp(e),
                    }
                },
            ),
        )
        .route(
            "/api/v1/index/pgm/query",
            post(
                |State(st): State<WorldHttpState>, Json(req): Json<PgmQueryHttpReq>| async move {
                    match st.executor.query_pgm_index(&req.name, req.lo, req.hi) {
                        Ok(result) => (
                            StatusCode::OK,
                            Json(serde_json::json!({
                                "ok": true,
                                "name": req.name,
                                "result": result,
                            })),
                        )
                            .into_response(),
                        Err(e) => lore_err_resp(e),
                    }
                },
            ),
        )
        .route(
            "/api/v1/dbsp/multi-join/checkpoint",
            post(
                |State(st): State<WorldHttpState>,
                 Json(req): Json<DbspMultiJoinCheckpointHttpReq>| async move {
                    match st
                        .executor
                        .checkpoint_dbsp_multi_join(&req.session, req.path.as_deref())
                    {
                        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
                        Err(e) => lore_err_resp(e),
                    }
                },
            ),
        )
        .route(
            "/api/v1/dbsp/multi-join/restore",
            post(
                |State(st): State<WorldHttpState>,
                 Json(req): Json<DbspMultiJoinCheckpointHttpReq>| async move {
                    match st
                        .executor
                        .restore_dbsp_multi_join(&req.session, req.path.as_deref())
                    {
                        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
                        Err(e) => lore_err_resp(e),
                    }
                },
            ),
        )
        .route(
            "/api/v1/index/dynamic-pgm/mutate",
            post(
                |State(st): State<WorldHttpState>,
                 Json(req): Json<DynamicPgmMutateHttpReq>| async move {
                    match st.executor.mutate_dynamic_pgm_index(
                        &req.name,
                        &req.op,
                        req.epsilon,
                        &req.pairs,
                        &req.keys,
                        req.table.as_deref(),
                        req.key_column.as_deref(),
                        req.value_column.as_deref(),
                        req.session_id.as_deref(),
                    ) {
                        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
                        Err(e) => lore_err_resp(e),
                    }
                },
            ),
        )
        .route(
            "/api/v1/index/dynamic-pgm/query",
            post(
                |State(st): State<WorldHttpState>, Json(req): Json<PgmQueryHttpReq>| async move {
                    match st
                        .executor
                        .query_dynamic_pgm_index(&req.name, req.lo, req.hi)
                    {
                        Ok(result) => (
                            StatusCode::OK,
                            Json(serde_json::json!({
                                "ok": true,
                                "name": req.name,
                                "result": result,
                            })),
                        )
                            .into_response(),
                        Err(e) => lore_err_resp(e),
                    }
                },
            ),
        )
        .route(
            "/api/v1/dbsp/multi-join/delta-checkpoint",
            post(
                |State(st): State<WorldHttpState>,
                 Json(req): Json<DbspMultiJoinDeltaCheckpointHttpReq>| async move {
                    match st.executor.delta_checkpoint_dbsp_multi_join(
                        &req.session,
                        &req.action,
                        req.base_path.as_deref(),
                        req.delta_path.as_deref(),
                        req.max_delta_frames,
                        req.force_compact,
                    ) {
                        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
                        Err(e) => lore_err_resp(e),
                    }
                },
            ),
        )
        .route(
            "/api/v1/index/multidim-pgm/build",
            post(
                |State(st): State<WorldHttpState>,
                 Json(req): Json<MultiDimPgmBuildHttpReq>| async move {
                    match st.executor.build_multidim_pgm_index(
                        &req.name,
                        req.epsilon,
                        &req.points,
                        req.table.as_deref(),
                        req.x_column.as_deref(),
                        req.y_column.as_deref(),
                        req.z_column.as_deref(),
                        req.value_column.as_deref(),
                        req.session_id.as_deref(),
                    ) {
                        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
                        Err(e) => lore_err_resp(e),
                    }
                },
            ),
        )
        .route(
            "/api/v1/index/multidim-pgm/query",
            post(
                |State(st): State<WorldHttpState>,
                 Json(req): Json<MultiDimPgmQueryHttpReq>| async move {
                    match st.executor.query_multidim_pgm_index(
                        &req.name,
                        (req.x_lo, req.x_hi),
                        (req.y_lo, req.y_hi),
                        (req.z_lo, req.z_hi),
                    ) {
                        Ok(result) => (
                            StatusCode::OK,
                            Json(serde_json::json!({
                                "ok": true,
                                "name": req.name,
                                "result": result,
                            })),
                        )
                            .into_response(),
                        Err(e) => lore_err_resp(e),
                    }
                },
            ),
        )
        .route(
            "/api/v1/index/fastlanes-cascade/scan",
            post(
                |State(st): State<WorldHttpState>,
                 Json(req): Json<FastLanesCascadeHttpReq>| async move {
                    match st.executor.scan_fastlanes_cascade(
                        &req.handle,
                        &req.action,
                        &req.values,
                        req.table.as_deref(),
                        req.column.as_deref(),
                        req.lo,
                        req.hi,
                        req.session_id.as_deref(),
                    ) {
                        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
                        Err(e) => lore_err_resp(e),
                    }
                },
            ),
        )
        .route(
            "/api/v1/worlds/media/inspect-protobuf-openvdb-ebpf",
            post(
                |State(st): State<WorldHttpState>,
                 Json(req): Json<InspectProtobufOpenvdbEbpfHttpReq>| async move {
                    let world = req.world.as_deref().unwrap_or("main");
                    let max_spans = req.max_spans.clamp(1, 512);
                    match crate::binary_media_cas::inspect_protobuf_openvdb_ebpf_spans(
                        &st.world_rt,
                        world,
                        &req.path,
                        max_spans,
                    ) {
                        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
                        Err(e) => lore_err_resp(e),
                    }
                },
            ),
        )
        .route(
            "/api/v1/index/flood/build",
            post(
                |State(st): State<WorldHttpState>, Json(req): Json<FloodBuildHttpReq>| async move {
                    match st.executor.build_flood_index(
                        &req.name,
                        req.grid_bins_0,
                        req.grid_bins_1,
                        req.sort_axis,
                        req.epsilon,
                        &req.points,
                        req.table.as_deref(),
                        req.x_column.as_deref(),
                        req.y_column.as_deref(),
                        req.z_column.as_deref(),
                        req.value_column.as_deref(),
                        req.session_id.as_deref(),
                    ) {
                        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
                        Err(e) => lore_err_resp(e),
                    }
                },
            ),
        )
        .route(
            "/api/v1/index/flood/query",
            post(
                |State(st): State<WorldHttpState>, Json(req): Json<FloodQueryHttpReq>| async move {
                    match st.executor.query_flood_index(
                        &req.name,
                        (req.x_lo, req.x_hi),
                        (req.y_lo, req.y_hi),
                        (req.z_lo, req.z_hi),
                    ) {
                        Ok(result) => (
                            StatusCode::OK,
                            Json(serde_json::json!({
                                "ok": true,
                                "name": req.name,
                                "result": result,
                            })),
                        )
                            .into_response(),
                        Err(e) => lore_err_resp(e),
                    }
                },
            ),
        )
        .route(
            "/api/v1/index/jcol-v3/scan",
            post(
                |State(st): State<WorldHttpState>,
                 Json(req): Json<JcolV3CascadeHttpReq>| async move {
                    match st.executor.scan_jcol_v3_cascade(
                        &req.handle,
                        &req.action,
                        &req.values,
                        req.table.as_deref(),
                        req.column.as_deref(),
                        req.seg_rows,
                        req.lo,
                        req.hi,
                        req.session_id.as_deref(),
                    ) {
                        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
                        Err(e) => lore_err_resp(e),
                    }
                },
            ),
        )
        .route(
            "/api/v1/worlds/media/inspect-quantum-cad-proteomics",
            post(
                |State(st): State<WorldHttpState>,
                 Json(req): Json<InspectQuantumCadProteomicsHttpReq>| async move {
                    let world = req.world.as_deref().unwrap_or("main");
                    let max_spans = req.max_spans.clamp(1, 512);
                    match crate::binary_media_cas::inspect_quantum_cad_proteomics_spans(
                        &st.world_rt,
                        world,
                        &req.path,
                        max_spans,
                    ) {
                        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
                        Err(e) => lore_err_resp(e),
                    }
                },
            ),
        )
        .with_state(state)
}

fn lore_err_resp(e: QueryErrorResponse) -> axum::response::Response {
    let status = match e.code.as_str() {
        "40001" | "23503" | "23505" | "23514" => StatusCode::CONFLICT,
        "42501" => StatusCode::FORBIDDEN,
        "42704" => StatusCode::NOT_FOUND,
        _ => StatusCode::BAD_REQUEST,
    };
    (
        status,
        Json(serde_json::json!({ "ok": false, "code": e.code, "error": e.message })),
    )
        .into_response()
}

fn lore_json_resp<T: Serialize>(
    res: Result<T, QueryErrorResponse>,
    key: &str,
) -> axum::response::Response {
    match res {
        Ok(val) => {
            let mut obj = serde_json::Map::new();
            obj.insert("ok".into(), serde_json::Value::Bool(true));
            obj.insert(
                key.into(),
                serde_json::to_value(val).unwrap_or(serde_json::Value::Null),
            );
            (StatusCode::OK, Json(serde_json::Value::Object(obj))).into_response()
        }
        Err(e) => lore_err_resp(e),
    }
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
