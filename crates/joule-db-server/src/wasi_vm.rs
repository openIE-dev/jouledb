//! Deterministic Fuel-Metered In-Process WebAssembly MVP + `wasi_snapshot_preview1` Sandbox
//!
//! Executes standard `.wasm` (`\0asm\x01\x00\x00\x00`) binaries directly in-process over a
//! `WorldCommit` Copy-on-Write VFS overlay (`JouleAgentFs`) with:
//! - **Zero OS subprocess spawn & zero host filesystem touch** (all `path_open`, `fd_read`,
//!   `fd_write`, and `path_unlink_file` syscalls execute against an isolated in-RAM CoW overlay
//!   validated through `WorldRuntime::check_vfs_capability`, returning `WASI_ERRNO_ACCES = 2` on
//!   unauthorized prefixes!).
//! - **Zero ambient environment leakage** (`environ_get` exposes only `JOULEDB_WORLD` and
//!   capability-granted `JOULEDB_SEALED_SECRET_*` handles).
//! - **Deterministic instruction-fuel metering** (`fuel_limit` bounds worst-case execution steps,
//!   aborting runaway loops with SQLSTATE `57014` in microseconds).
//! - **100% safe Rust (`0` `unsafe`, `#![deny(clippy::unwrap_used)]`, `0` external C/JIT deps)**.

#![deny(clippy::unwrap_used)]

use crate::QueryErrorResponse;
use crate::query::{QueryExecutor, QueryRequest};
use crate::world_commit::WorldRuntime;
use crate::world_mount::{WorldExecReceipt, WorldExecReq};
use rustc_hash::FxHashMap;
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock, RwLock};
use std::time::Instant;

const WASI_ERRNO_SUCCESS: i32 = 0;
const WASI_ERRNO_ACCES: i32 = 2;
const WASI_ERRNO_BADF: i32 = 8;
const WASI_ERRNO_FAULT: i32 = 21;
const WASI_ERRNO_INVAL: i32 = 28;
const WASI_ERRNO_NOENT: i32 = 44;

const WASI_OFLAGS_CREAT: u32 = 1 << 0;
const WASI_OFLAGS_TRUNC: u32 = 1 << 3;
const WASI_FDFLAGS_APPEND: u32 = 1 << 0;

const MAX_WASM_PAGES: usize = 256; // 16 MiB deterministic linear memory cap per sandbox
const WASM_PAGE_BYTES: usize = 65_536;
const DEFAULT_FUEL_LIMIT: u64 = 50_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ValType {
    I32,
    I64,
    F32,
    F64,
}

#[derive(Clone, Copy, Debug)]
enum Val {
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
}

impl Val {
    fn zero_of(vt: ValType) -> Self {
        match vt {
            ValType::I32 => Val::I32(0),
            ValType::I64 => Val::I64(0),
            ValType::F32 => Val::F32(0.0),
            ValType::F64 => Val::F64(0.0),
        }
    }

    fn as_i32(self) -> Result<i32, String> {
        match self {
            Val::I32(v) => Ok(v),
            _ => Err("type mismatch: expected i32".into()),
        }
    }

    fn as_i64(self) -> Result<i64, String> {
        match self {
            Val::I64(v) => Ok(v),
            _ => Err("type mismatch: expected i64".into()),
        }
    }

    fn as_f32(self) -> Result<f32, String> {
        match self {
            Val::F32(v) => Ok(v),
            _ => Err("type mismatch: expected f32".into()),
        }
    }

    fn as_f64(self) -> Result<f64, String> {
        match self {
            Val::F64(v) => Ok(v),
            _ => Err("type mismatch: expected f64".into()),
        }
    }

    fn encode_global(self) -> (u8, u64) {
        match self {
            Val::I32(v) => (0, (v as u32) as u64),
            Val::I64(v) => (1, v as u64),
            Val::F32(v) => (2, v.to_bits() as u64),
            Val::F64(v) => (3, v.to_bits()),
        }
    }

    fn decode_global(kind: u8, bits: u64) -> Self {
        match kind {
            0 => Val::I32((bits as u32) as i32),
            1 => Val::I64(bits as i64),
            2 => Val::F32(f32::from_bits(bits as u32)),
            _ => Val::F64(f64::from_bits(bits)),
        }
    }
}

/// Optional snapshot capture / resume controls for [`execute_wasi_module_with_snapshot_opts`].
#[derive(Debug, Clone, Default)]
pub struct WasiSnapshotExecOpts {
    pub resume_snapshot_id: Option<String>,
    pub capture_snapshot_tag: Option<String>,
    pub entrypoint: Option<String>,
}

#[derive(Clone, Debug)]
struct FuncType {
    params: Vec<ValType>,
    results: Vec<ValType>,
}

#[derive(Clone, Copy, Debug)]
enum HostSyscall {
    FdWrite,
    FdRead,
    FdClose,
    FdSeek,
    FdFdstatGet,
    FdPrestatGet,
    FdPrestatDirName,
    PathOpen,
    PathUnlinkFile,
    ArgsSizesGet,
    ArgsGet,
    EnvironSizesGet,
    EnvironGet,
    ClockTimeGet,
    RandomGet,
    ProcExit,
    /// `jouledb_env.jdb_sql_query(sql_ptr, sql_len, out_ptr, out_cap, nwritten_ptr) -> errno`
    JdbSqlQuery,
    /// `jouledb_env.jdb_ledger_transfer(debit_ptr, debit_len, credit_ptr, credit_len, amount_minor_i64, idem_ptr, idem_len) -> errno`
    JdbLedgerTransfer,
    /// `jouledb_env.jdb_outbox_stage(idem_ptr, idem_len, uri_ptr, uri_len, payload_ptr, payload_len) -> errno`
    JdbOutboxStage,
    /// `jouledb_env.jdb_energy_remaining_uj() -> i64`
    JdbEnergyRemainingUj,
    /// `jouledb_env.jdb_snapshot_yield(tag_ptr, tag_len, resume_code) -> errno`
    JdbSnapshotYield,
    /// `jouledb_env.jdb_is_resumed() -> i32` (`1` when restored from a snapshot, `0` on fresh start)
    JdbIsResumed,
    /// `jouledb_env.jdb_resume_code() -> i32` (`resume_code` saved in the snapshot, `0` on fresh start)
    JdbResumeCode,
}

#[derive(Clone, Debug)]
struct LocalFunc {
    type_idx: usize,
    locals: Vec<ValType>,
    code: Vec<u8>,
    /// Precomputed structured branch map:
    /// - for `Block`/`If` start offset -> `end_pc` (instruction index right after `End`)
    /// - for `If` start offset -> optional `else_pc` (instruction index right after `Else`)
    jump_end: BTreeMap<usize, usize>,
    jump_else: BTreeMap<usize, usize>,
}

#[derive(Clone, Debug)]
enum FuncDef {
    Host { type_idx: usize, call: HostSyscall },
    Local(Arc<LocalFunc>),
}

struct CompiledWasmModule {
    wasm_ver: u32,
    types: Vec<FuncType>,
    funcs: Vec<FuncDef>,
    init_table_len: usize,
    init_globals: Vec<Val>,
    init_pages: usize,
    max_pages: usize,
    exports: BTreeMap<String, (u8, usize)>,
    start_func: Option<usize>,
    elem_segments: Vec<(usize, Vec<usize>)>,
    data_segments: Vec<(usize, Vec<u8>)>,
}

fn wasm_module_cache() -> &'static RwLock<FxHashMap<[u8; 32], Arc<CompiledWasmModule>>> {
    static CACHE: OnceLock<RwLock<FxHashMap<[u8; 32], Arc<CompiledWasmModule>>>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(FxHashMap::default()))
}

struct OpenVfsFile {
    vpath: String,
    cursor: usize,
    writable: bool,
    append: bool,
}

enum VmTrap {
    ProcExit(i32),
    SnapshotYield { tag: Option<String>, resume_code: i32 },
    FuelExhausted(u64),
    Runtime(String),
}

struct WasiVm<'a> {
    world_rt: &'a WorldRuntime,
    executor: Option<&'a dyn QueryExecutor>,
    world: &'a str,
    module: Arc<CompiledWasmModule>,
    table: Vec<Option<usize>>,
    globals: Vec<Val>,
    memory: Vec<u8>,
    max_pages: usize,
    args: Vec<String>,
    envs: Vec<String>,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    /// `Some(bytes)` = created/modified or read-cached VFS file; `None` = unlinked tombstone.
    vfs_overlay: BTreeMap<String, Option<Vec<u8>>>,
    pre_hashes: BTreeMap<String, blake3::Hash>,
    mutated_paths: BTreeMap<String, bool>, // `true` = written, `false` = unlinked
    fds: BTreeMap<i32, OpenVfsFile>,
    next_fd: i32,
    rng_state: u64,
    fuel_limit: u64,
    fuel_used: u64,
    host_sql_ops: usize,
    host_ledger_ops: usize,
    host_outbox_ops: usize,
    resumed_from_snapshot: bool,
    resume_code_in: i32,
}

struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        if self.pos >= self.buf.len() {
            return Err("unexpected EOF in Wasm binary".into());
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn read_slice(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| "Wasm slice overflow".to_string())?;
        if end > self.buf.len() {
            return Err("unexpected EOF reading Wasm slice".into());
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_leb_u32(&mut self) -> Result<u32, String> {
        let mut res = 0u32;
        let mut shift = 0u32;
        for _ in 0..5 {
            let b = self.read_u8()?;
            res |= ((b & 0x7F) as u32) << shift;
            if (b & 0x80) == 0 {
                return Ok(res);
            }
            shift += 7;
        }
        Err("invalid u32 LEB128".into())
    }

    fn read_leb_i32(&mut self) -> Result<i32, String> {
        let mut res = 0i64;
        let mut shift = 0u32;
        let mut byte;
        for _ in 0..5 {
            byte = self.read_u8()?;
            res |= ((byte & 0x7F) as i64) << shift;
            shift += 7;
            if (byte & 0x80) == 0 {
                if shift < 64 && (byte & 0x40) != 0 {
                    res |= !0i64 << shift;
                }
                return Ok(res as i32);
            }
        }
        Err("invalid i32 LEB128".into())
    }

    fn read_leb_i64(&mut self) -> Result<i64, String> {
        let mut res = 0i128;
        let mut shift = 0u32;
        let mut byte;
        for _ in 0..10 {
            byte = self.read_u8()?;
            res |= ((byte & 0x7F) as i128) << shift;
            shift += 7;
            if (byte & 0x80) == 0 {
                if shift < 128 && (byte & 0x40) != 0 {
                    res |= !0i128 << shift;
                }
                return Ok(res as i64);
            }
        }
        Err("invalid i64 LEB128".into())
    }

    fn read_str(&mut self) -> Result<String, String> {
        let n = self.read_leb_u32()? as usize;
        let s = self.read_slice(n)?;
        std::str::from_utf8(s)
            .map(String::from)
            .map_err(|e| format!("invalid UTF-8 name in Wasm: {e}"))
    }

    fn read_val_type(&mut self) -> Result<ValType, String> {
        match self.read_u8()? {
            0x7F => Ok(ValType::I32),
            0x7E => Ok(ValType::I64),
            0x7D => Ok(ValType::F32),
            0x7C => Ok(ValType::F64),
            other => Err(format!("unsupported Wasm value type 0x{other:02x}")),
        }
    }
}

fn eval_const_expr(cur: &mut ByteCursor<'_>, globals: &[Val]) -> Result<Val, String> {
    let op = cur.read_u8()?;
    let v = match op {
        0x41 => Val::I32(cur.read_leb_i32()?),
        0x42 => Val::I64(cur.read_leb_i64()?),
        0x43 => {
            let b = cur.read_slice(4)?;
            Val::F32(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
        0x44 => {
            let b = cur.read_slice(8)?;
            Val::F64(f64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        }
        0x23 => {
            let gi = cur.read_leb_u32()? as usize;
            *globals
                .get(gi)
                .ok_or_else(|| format!("global.get {gi} out of bounds in const expr"))?
        }
        other => return Err(format!("unsupported const expr opcode 0x{other:02x}")),
    };
    let end = cur.read_u8()?;
    if end != 0x0B {
        return Err("missing 0x0B end in const expr".into());
    }
    Ok(v)
}

fn resolve_host_import(module: &str, name: &str) -> Result<HostSyscall, String> {
    if !matches!(
        module,
        "wasi_snapshot_preview1" | "wasi_unstable" | "env" | "jouledb_env" | "jouledb"
    ) {
        return Err(format!("unsupported Wasm import module '{module}.{name}'"));
    }
    match name {
        "fd_write" => Ok(HostSyscall::FdWrite),
        "fd_read" => Ok(HostSyscall::FdRead),
        "fd_close" => Ok(HostSyscall::FdClose),
        "fd_seek" => Ok(HostSyscall::FdSeek),
        "fd_fdstat_get" => Ok(HostSyscall::FdFdstatGet),
        "fd_prestat_get" => Ok(HostSyscall::FdPrestatGet),
        "fd_prestat_dir_name" => Ok(HostSyscall::FdPrestatDirName),
        "path_open" => Ok(HostSyscall::PathOpen),
        "path_unlink_file" => Ok(HostSyscall::PathUnlinkFile),
        "args_sizes_get" => Ok(HostSyscall::ArgsSizesGet),
        "args_get" => Ok(HostSyscall::ArgsGet),
        "environ_sizes_get" => Ok(HostSyscall::EnvironSizesGet),
        "environ_get" => Ok(HostSyscall::EnvironGet),
        "clock_time_get" => Ok(HostSyscall::ClockTimeGet),
        "random_get" => Ok(HostSyscall::RandomGet),
        "proc_exit" => Ok(HostSyscall::ProcExit),
        "jdb_sql_query" => Ok(HostSyscall::JdbSqlQuery),
        "jdb_ledger_transfer" => Ok(HostSyscall::JdbLedgerTransfer),
        "jdb_outbox_stage" => Ok(HostSyscall::JdbOutboxStage),
        "jdb_energy_remaining_uj" => Ok(HostSyscall::JdbEnergyRemainingUj),
        "jdb_snapshot_yield" => Ok(HostSyscall::JdbSnapshotYield),
        "jdb_is_resumed" => Ok(HostSyscall::JdbIsResumed),
        "jdb_resume_code" => Ok(HostSyscall::JdbResumeCode),
        _ => Err(format!("unsupported WASI/JouleDB import '{module}.{name}'")),
    }
}

/// Pre-scan structured control-flow instructions (`block`, `loop`, `if`, `else`, `end`) in `code`
/// so branches execute in $O(1)$ without re-scanning bytecode at runtime.
fn compute_control_jumps(
    code: &[u8],
) -> Result<(BTreeMap<usize, usize>, BTreeMap<usize, usize>), String> {
    let mut cur = ByteCursor::new(code);
    // `(start_pc, opcode)`
    let mut stack: Vec<(usize, u8)> = Vec::new();
    let mut jump_end = BTreeMap::new();
    let mut jump_else = BTreeMap::new();

    while cur.remaining() > 0 {
        let op_pc = cur.pos;
        let op = cur.read_u8()?;
        match op {
            0x02..=0x04 => {
                // blocktype: either `0x40` (empty), value type `0x7C..0x7F`, or signed 33-bit type idx
                let _ = cur.read_leb_i64()?;
                stack.push((op_pc, op));
            }
            0x05 => {
                let Some(&(if_pc, 0x04)) = stack.last() else {
                    return Err("misplaced 'else' opcode in Wasm function".into());
                };
                jump_else.insert(if_pc, cur.pos);
            }
            0x0B => {
                if let Some((blk_pc, _)) = stack.pop() {
                    jump_end.insert(blk_pc, cur.pos);
                } else {
                    // Function-level trailing `0x0B`
                    break;
                }
            }
            0x0C | 0x0D | 0x10 | 0x20..=0x24 => {
                let _ = cur.read_leb_u32()?;
            }
            0x0E => {
                let cnt = cur.read_leb_u32()?;
                for _ in 0..=cnt {
                    let _ = cur.read_leb_u32()?;
                }
            }
            0x11 => {
                let _ = cur.read_leb_u32()?;
                let _ = cur.read_u8()?;
            }
            0x28..=0x3E => {
                let _ = cur.read_leb_u32()?;
                let _ = cur.read_leb_u32()?;
            }
            0x3F | 0x40 => {
                let _ = cur.read_u8()?;
            }
            0x41 => {
                let _ = cur.read_leb_i32()?;
            }
            0x42 => {
                let _ = cur.read_leb_i64()?;
            }
            0x43 => {
                let _ = cur.read_slice(4)?;
            }
            0x44 => {
                let _ = cur.read_slice(8)?;
            }
            0xFC => {
                let sub = cur.read_leb_u32()?;
                if sub > 7 {
                    return Err(format!("unsupported 0xFC sub-opcode {sub}"));
                }
            }
            _ => {}
        }
    }
    Ok((jump_end, jump_else))
}

#[derive(Clone, Copy)]
struct BlockFrame {
    /// `0x02` block, `0x03` loop, `0x04` if, `0x00` function body
    kind: u8,
    branch_pc: usize,
    end_pc: usize,
    stack_height: usize,
    arity: usize,
    param_arity: usize,
}

impl<'a> WasiVm<'a> {
    fn mem_slice(&self, ptr: u32, len: u32) -> Result<&[u8], VmTrap> {
        let start = ptr as usize;
        let end = start
            .checked_add(len as usize)
            .ok_or_else(|| VmTrap::Runtime("Wasm memory address overflow".into()))?;
        if end > self.memory.len() {
            return Err(VmTrap::Runtime("Wasm out-of-bounds memory access".into()));
        }
        Ok(&self.memory[start..end])
    }

    fn mem_slice_mut(&mut self, ptr: u32, len: u32) -> Result<&mut [u8], VmTrap> {
        let start = ptr as usize;
        let end = start
            .checked_add(len as usize)
            .ok_or_else(|| VmTrap::Runtime("Wasm memory address overflow".into()))?;
        if end > self.memory.len() {
            return Err(VmTrap::Runtime("Wasm out-of-bounds memory write".into()));
        }
        Ok(&mut self.memory[start..end])
    }

    fn write_u32_mem(&mut self, ptr: u32, val: u32) -> Result<(), VmTrap> {
        let dst = self.mem_slice_mut(ptr, 4)?;
        dst.copy_from_slice(&val.to_le_bytes());
        Ok(())
    }

    fn write_u64_mem(&mut self, ptr: u32, val: u64) -> Result<(), VmTrap> {
        let dst = self.mem_slice_mut(ptr, 8)?;
        dst.copy_from_slice(&val.to_le_bytes());
        Ok(())
    }

    fn read_u32_mem(&self, ptr: u32) -> Result<u32, VmTrap> {
        let s = self.mem_slice(ptr, 4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn normalize_guest_path(raw_path: &str) -> Option<String> {
        let trimmed = raw_path.trim_matches('\0');
        let mut parts: Vec<&str> = Vec::new();
        for seg in trimmed.split('/') {
            if seg.is_empty() || seg == "." {
                continue;
            }
            if seg == ".." {
                return None;
            }
            parts.push(seg);
        }
        if parts.is_empty() {
            Some("/".to_string())
        } else {
            Some(format!("/{}", parts.join("/")))
        }
    }

    fn ensure_vfs_loaded(&mut self, norm_path: &str) -> Result<(), i32> {
        if self.world_rt.check_vfs_capability(self.world, norm_path).is_err() {
            return Err(WASI_ERRNO_ACCES);
        }
        if !self.vfs_overlay.contains_key(norm_path) {
            match self.world_rt.read_vfs_bytes(self.world, norm_path) {
                Ok(Some(bytes)) => {
                    self.pre_hashes
                        .entry(norm_path.to_string())
                        .or_insert_with(|| blake3::hash(&bytes));
                    self.vfs_overlay
                        .insert(norm_path.to_string(), Some(bytes));
                }
                Ok(None) => {
                    self.vfs_overlay.insert(norm_path.to_string(), None);
                }
                Err(_) => return Err(WASI_ERRNO_ACCES),
            }
        }
        Ok(())
    }

    fn exec_host(&mut self, call: HostSyscall, args: &[Val]) -> Result<Option<Val>, VmTrap> {
        match call {
            HostSyscall::ProcExit => {
                let code = args.first().copied().unwrap_or(Val::I32(0)).as_i32().unwrap_or(1);
                Err(VmTrap::ProcExit(code))
            }
            HostSyscall::FdPrestatGet => {
                let fd = args[0].as_i32().map_err(VmTrap::Runtime)?;
                let buf_ptr = args[1].as_i32().map_err(VmTrap::Runtime)? as u32;
                if fd == 3 {
                    // tag = 0 (PREOPENTYPE_DIR), name_len = 1 ("/")
                    let dst = self.mem_slice_mut(buf_ptr, 8)?;
                    dst[0..4].copy_from_slice(&0u32.to_le_bytes());
                    dst[4..8].copy_from_slice(&1u32.to_le_bytes());
                    Ok(Some(Val::I32(WASI_ERRNO_SUCCESS)))
                } else {
                    Ok(Some(Val::I32(WASI_ERRNO_BADF)))
                }
            }
            HostSyscall::FdPrestatDirName => {
                let fd = args[0].as_i32().map_err(VmTrap::Runtime)?;
                let path_ptr = args[1].as_i32().map_err(VmTrap::Runtime)? as u32;
                let path_len = args[2].as_i32().map_err(VmTrap::Runtime)? as u32;
                if fd == 3 {
                    if path_len < 1 {
                        return Ok(Some(Val::I32(WASI_ERRNO_INVAL)));
                    }
                    let dst = self.mem_slice_mut(path_ptr, 1)?;
                    dst[0] = b'/';
                    Ok(Some(Val::I32(WASI_ERRNO_SUCCESS)))
                } else {
                    Ok(Some(Val::I32(WASI_ERRNO_BADF)))
                }
            }
            HostSyscall::FdFdstatGet => {
                let fd = args[0].as_i32().map_err(VmTrap::Runtime)?;
                let buf_ptr = args[1].as_i32().map_err(VmTrap::Runtime)? as u32;
                if matches!(fd, 0..=3) || self.fds.contains_key(&fd) {
                    let dst = self.mem_slice_mut(buf_ptr, 24)?;
                    dst.fill(0);
                    // filetype: 2 = char_device (stdio), 3 = directory (fd 3), 4 = regular_file
                    dst[0] = match fd {
                        0..=2 => 2,
                        3 => 3,
                        _ => 4,
                    };
                    Ok(Some(Val::I32(WASI_ERRNO_SUCCESS)))
                } else {
                    Ok(Some(Val::I32(WASI_ERRNO_BADF)))
                }
            }
            HostSyscall::PathOpen => {
                let dirfd = args[0].as_i32().map_err(VmTrap::Runtime)?;
                let path_ptr = args[2].as_i32().map_err(VmTrap::Runtime)? as u32;
                let path_len = args[3].as_i32().map_err(VmTrap::Runtime)? as u32;
                let oflags = args[4].as_i32().map_err(VmTrap::Runtime)? as u32;
                let rights_base = args[5].as_i64().map_err(VmTrap::Runtime)? as u64;
                let fdflags = args[7].as_i32().map_err(VmTrap::Runtime)? as u32;
                let opened_ptr = args[8].as_i32().map_err(VmTrap::Runtime)? as u32;
                if dirfd != 3 {
                    return Ok(Some(Val::I32(WASI_ERRNO_BADF)));
                }
                let raw_bytes = match self.mem_slice(path_ptr, path_len) {
                    Ok(s) => s.to_vec(),
                    Err(_) => return Ok(Some(Val::I32(WASI_ERRNO_FAULT))),
                };
                let Ok(raw_str) = std::str::from_utf8(&raw_bytes) else {
                    return Ok(Some(Val::I32(WASI_ERRNO_INVAL)));
                };
                let Some(norm_path) = Self::normalize_guest_path(raw_str) else {
                    return Ok(Some(Val::I32(WASI_ERRNO_ACCES)));
                };
                if let Err(errno) = self.ensure_vfs_loaded(&norm_path) {
                    return Ok(Some(Val::I32(errno)));
                }
                let create = (oflags & WASI_OFLAGS_CREAT) != 0;
                let trunc = (oflags & WASI_OFLAGS_TRUNC) != 0;
                // WASI RIGHT_FD_WRITE = bit 6 (`1 << 6 = 64`), or `oflags` create/trunc
                let writable = create || trunc || (rights_base & (1 << 6)) != 0 || rights_base == 0;
                let exists = matches!(self.vfs_overlay.get(&norm_path), Some(Some(_)));
                if !exists && !create {
                    return Ok(Some(Val::I32(WASI_ERRNO_NOENT)));
                }
                if !exists || trunc {
                    self.vfs_overlay
                        .insert(norm_path.clone(), Some(Vec::new()));
                    self.mutated_paths.insert(norm_path.clone(), true);
                }
                let fd = self.next_fd;
                self.next_fd += 1;
                let append = (fdflags & WASI_FDFLAGS_APPEND) != 0;
                let cursor = if append {
                    self.vfs_overlay
                        .get(&norm_path)
                        .and_then(|o| o.as_ref().map(Vec::len))
                        .unwrap_or(0)
                } else {
                    0
                };
                self.fds.insert(
                    fd,
                    OpenVfsFile {
                        vpath: norm_path,
                        cursor,
                        writable,
                        append,
                    },
                );
                self.write_u32_mem(opened_ptr, fd as u32)?;
                Ok(Some(Val::I32(WASI_ERRNO_SUCCESS)))
            }
            HostSyscall::PathUnlinkFile => {
                let dirfd = args[0].as_i32().map_err(VmTrap::Runtime)?;
                let path_ptr = args[1].as_i32().map_err(VmTrap::Runtime)? as u32;
                let path_len = args[2].as_i32().map_err(VmTrap::Runtime)? as u32;
                if dirfd != 3 {
                    return Ok(Some(Val::I32(WASI_ERRNO_BADF)));
                }
                let raw_bytes = match self.mem_slice(path_ptr, path_len) {
                    Ok(s) => s.to_vec(),
                    Err(_) => return Ok(Some(Val::I32(WASI_ERRNO_FAULT))),
                };
                let Ok(raw_str) = std::str::from_utf8(&raw_bytes) else {
                    return Ok(Some(Val::I32(WASI_ERRNO_INVAL)));
                };
                let Some(norm_path) = Self::normalize_guest_path(raw_str) else {
                    return Ok(Some(Val::I32(WASI_ERRNO_ACCES)));
                };
                if let Err(errno) = self.ensure_vfs_loaded(&norm_path) {
                    return Ok(Some(Val::I32(errno)));
                }
                if !matches!(self.vfs_overlay.get(&norm_path), Some(Some(_))) {
                    return Ok(Some(Val::I32(WASI_ERRNO_NOENT)));
                }
                self.vfs_overlay.insert(norm_path.clone(), None);
                self.mutated_paths.insert(norm_path, false);
                Ok(Some(Val::I32(WASI_ERRNO_SUCCESS)))
            }
            HostSyscall::FdRead => {
                let fd = args[0].as_i32().map_err(VmTrap::Runtime)?;
                let iovs_ptr = args[1].as_i32().map_err(VmTrap::Runtime)? as u32;
                let iovs_len = args[2].as_i32().map_err(VmTrap::Runtime)? as u32;
                let nread_ptr = args[3].as_i32().map_err(VmTrap::Runtime)? as u32;
                if fd == 0 {
                    self.write_u32_mem(nread_ptr, 0)?;
                    return Ok(Some(Val::I32(WASI_ERRNO_SUCCESS)));
                }
                let Some((vpath, mut cur)) = self.fds.get(&fd).map(|f| (f.vpath.clone(), f.cursor))
                else {
                    return Ok(Some(Val::I32(WASI_ERRNO_BADF)));
                };
                let data = self
                    .vfs_overlay
                    .get(&vpath)
                    .and_then(|o| o.as_ref())
                    .cloned()
                    .unwrap_or_default();
                let mut total = 0u32;
                for i in 0..iovs_len {
                    let base = iovs_ptr.saturating_add(i.saturating_mul(8));
                    let buf_p = self.read_u32_mem(base)?;
                    let buf_l = self.read_u32_mem(base + 4)? as usize;
                    if cur >= data.len() || buf_l == 0 {
                        continue;
                    }
                    let take = buf_l.min(data.len() - cur);
                    let dst = self.mem_slice_mut(buf_p, take as u32)?;
                    dst.copy_from_slice(&data[cur..cur + take]);
                    cur += take;
                    total = total.saturating_add(take as u32);
                    if take < buf_l {
                        break;
                    }
                }
                if let Some(f) = self.fds.get_mut(&fd) {
                    f.cursor = cur;
                }
                self.write_u32_mem(nread_ptr, total)?;
                Ok(Some(Val::I32(WASI_ERRNO_SUCCESS)))
            }
            HostSyscall::FdWrite => {
                let fd = args[0].as_i32().map_err(VmTrap::Runtime)?;
                let iovs_ptr = args[1].as_i32().map_err(VmTrap::Runtime)? as u32;
                let iovs_len = args[2].as_i32().map_err(VmTrap::Runtime)? as u32;
                let nwritten_ptr = args[3].as_i32().map_err(VmTrap::Runtime)? as u32;

                let mut payload = Vec::new();
                for i in 0..iovs_len {
                    let base = iovs_ptr.saturating_add(i.saturating_mul(8));
                    let buf_p = self.read_u32_mem(base)?;
                    let buf_l = self.read_u32_mem(base + 4)?;
                    let chunk = self.mem_slice(buf_p, buf_l)?;
                    payload.extend_from_slice(chunk);
                }
                let written = payload.len() as u32;
                match fd {
                    1 => self.stdout.extend_from_slice(&payload),
                    2 => self.stderr.extend_from_slice(&payload),
                    _ => {
                        let Some(f) = self.fds.get_mut(&fd) else {
                            return Ok(Some(Val::I32(WASI_ERRNO_BADF)));
                        };
                        if !f.writable {
                            return Ok(Some(Val::I32(WASI_ERRNO_ACCES)));
                        }
                        let vpath = f.vpath.clone();
                        let entry = self
                            .vfs_overlay
                            .entry(vpath.clone())
                            .or_insert_with(|| Some(Vec::new()));
                        let buf = entry.get_or_insert_with(Vec::new);
                        if f.append {
                            f.cursor = buf.len();
                        }
                        let end = f.cursor + payload.len();
                        if end > buf.len() {
                            buf.resize(end, 0);
                        }
                        buf[f.cursor..end].copy_from_slice(&payload);
                        f.cursor = end;
                        self.mutated_paths.insert(vpath, true);
                    }
                }
                self.write_u32_mem(nwritten_ptr, written)?;
                Ok(Some(Val::I32(WASI_ERRNO_SUCCESS)))
            }
            HostSyscall::FdSeek => {
                let fd = args[0].as_i32().map_err(VmTrap::Runtime)?;
                let offset = args[1].as_i64().map_err(VmTrap::Runtime)?;
                let whence = args[2].as_i32().map_err(VmTrap::Runtime)?;
                let newoff_ptr = args[3].as_i32().map_err(VmTrap::Runtime)? as u32;
                let Some((vpath, cur_pos)) =
                    self.fds.get(&fd).map(|f| (f.vpath.clone(), f.cursor))
                else {
                    return Ok(Some(Val::I32(WASI_ERRNO_BADF)));
                };
                let len = self
                    .vfs_overlay
                    .get(&vpath)
                    .and_then(|o| o.as_ref().map(Vec::len))
                    .unwrap_or(0) as i64;
                let base = match whence {
                    0 => 0i64,
                    1 => cur_pos as i64,
                    2 => len,
                    _ => return Ok(Some(Val::I32(WASI_ERRNO_INVAL))),
                };
                let next = base.saturating_add(offset);
                if next < 0 {
                    return Ok(Some(Val::I32(WASI_ERRNO_INVAL)));
                }
                let new_cur = next as usize;
                if let Some(f) = self.fds.get_mut(&fd) {
                    f.cursor = new_cur;
                }
                self.write_u64_mem(newoff_ptr, new_cur as u64)?;
                Ok(Some(Val::I32(WASI_ERRNO_SUCCESS)))
            }
            HostSyscall::FdClose => {
                let fd = args[0].as_i32().map_err(VmTrap::Runtime)?;
                if self.fds.remove(&fd).is_some() {
                    Ok(Some(Val::I32(WASI_ERRNO_SUCCESS)))
                } else {
                    Ok(Some(Val::I32(WASI_ERRNO_BADF)))
                }
            }
            HostSyscall::ArgsSizesGet => {
                let argc_p = args[0].as_i32().map_err(VmTrap::Runtime)? as u32;
                let sz_p = args[1].as_i32().map_err(VmTrap::Runtime)? as u32;
                let sz: usize = self.args.iter().map(|s| s.len() + 1).sum();
                self.write_u32_mem(argc_p, self.args.len() as u32)?;
                self.write_u32_mem(sz_p, sz as u32)?;
                Ok(Some(Val::I32(WASI_ERRNO_SUCCESS)))
            }
            HostSyscall::ArgsGet => {
                let mut argv_p = args[0].as_i32().map_err(VmTrap::Runtime)? as u32;
                let mut buf_p = args[1].as_i32().map_err(VmTrap::Runtime)? as u32;
                let items = self.args.clone();
                for s in items {
                    self.write_u32_mem(argv_p, buf_p)?;
                    argv_p += 4;
                    let b = s.as_bytes();
                    let dst = self.mem_slice_mut(buf_p, (b.len() + 1) as u32)?;
                    dst[..b.len()].copy_from_slice(b);
                    dst[b.len()] = 0;
                    buf_p += (b.len() + 1) as u32;
                }
                Ok(Some(Val::I32(WASI_ERRNO_SUCCESS)))
            }
            HostSyscall::EnvironSizesGet => {
                let envc_p = args[0].as_i32().map_err(VmTrap::Runtime)? as u32;
                let sz_p = args[1].as_i32().map_err(VmTrap::Runtime)? as u32;
                let sz: usize = self.envs.iter().map(|s| s.len() + 1).sum();
                self.write_u32_mem(envc_p, self.envs.len() as u32)?;
                self.write_u32_mem(sz_p, sz as u32)?;
                Ok(Some(Val::I32(WASI_ERRNO_SUCCESS)))
            }
            HostSyscall::EnvironGet => {
                let mut env_p = args[0].as_i32().map_err(VmTrap::Runtime)? as u32;
                let mut buf_p = args[1].as_i32().map_err(VmTrap::Runtime)? as u32;
                let items = self.envs.clone();
                for s in items {
                    self.write_u32_mem(env_p, buf_p)?;
                    env_p += 4;
                    let b = s.as_bytes();
                    let dst = self.mem_slice_mut(buf_p, (b.len() + 1) as u32)?;
                    dst[..b.len()].copy_from_slice(b);
                    dst[b.len()] = 0;
                    buf_p += (b.len() + 1) as u32;
                }
                Ok(Some(Val::I32(WASI_ERRNO_SUCCESS)))
            }
            HostSyscall::ClockTimeGet => {
                let time_p = args[2].as_i32().map_err(VmTrap::Runtime)? as u32;
                // Deterministic logical clock proportional to executed fuel (`1_000 ns` per instruction)
                let logical_ns = 1_700_000_000_000_000_000u64.saturating_add(self.fuel_used * 1_000);
                self.write_u64_mem(time_p, logical_ns)?;
                Ok(Some(Val::I32(WASI_ERRNO_SUCCESS)))
            }
            HostSyscall::RandomGet => {
                let buf_p = args[0].as_i32().map_err(VmTrap::Runtime)? as u32;
                let buf_l = args[1].as_i32().map_err(VmTrap::Runtime)? as u32;
                let mut s = self.rng_state;
                let dst = self.mem_slice_mut(buf_p, buf_l)?;
                for slot in dst.iter_mut() {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    *slot = (s & 0xFF) as u8;
                }
                self.rng_state = s;
                Ok(Some(Val::I32(WASI_ERRNO_SUCCESS)))
            }
            HostSyscall::JdbSqlQuery => {
                if args.len() < 5 {
                    return Ok(Some(Val::I32(WASI_ERRNO_INVAL)));
                }
                let sql_ptr = args[0].as_i32().map_err(VmTrap::Runtime)? as u32;
                let sql_len = args[1].as_i32().map_err(VmTrap::Runtime)? as u32;
                let out_ptr = args[2].as_i32().map_err(VmTrap::Runtime)? as u32;
                let out_cap = args[3].as_i32().map_err(VmTrap::Runtime)? as u32;
                let nwritten_ptr = args[4].as_i32().map_err(VmTrap::Runtime)? as u32;
                let Ok(sql_bytes) = self.mem_slice(sql_ptr, sql_len) else {
                    return Ok(Some(Val::I32(WASI_ERRNO_FAULT)));
                };
                let Ok(sql_str) = std::str::from_utf8(sql_bytes).map(str::to_string) else {
                    return Ok(Some(Val::I32(WASI_ERRNO_INVAL)));
                };
                if self.world_rt.check_sql_capability(self.world, &sql_str).is_err() {
                    return Ok(Some(Val::I32(WASI_ERRNO_ACCES)));
                }
                let Some(exec) = self.executor else {
                    return Ok(Some(Val::I32(WASI_ERRNO_INVAL)));
                };
                let branch_id =
                    (!self.world.eq_ignore_ascii_case("main")).then(|| self.world.to_string());
                let qreq = QueryRequest {
                    sql: sql_str,
                    branch_id,
                    ..Default::default()
                };
                match exec.execute(&qreq) {
                    Ok(resp) => {
                        self.host_sql_ops += 1;
                        let json_bytes = serde_json::to_vec(&serde_json::json!({
                            "columns": resp.columns,
                            "rows": resp.rows,
                            "affected_rows": resp.affected_rows,
                        }))
                        .unwrap_or_default();
                        let take = json_bytes.len().min(out_cap as usize);
                        if take > 0 {
                            let Ok(dst) = self.mem_slice_mut(out_ptr, take as u32) else {
                                return Ok(Some(Val::I32(WASI_ERRNO_FAULT)));
                            };
                            dst.copy_from_slice(&json_bytes[..take]);
                        }
                        self.write_u32_mem(nwritten_ptr, take as u32)?;
                        Ok(Some(Val::I32(WASI_ERRNO_SUCCESS)))
                    }
                    Err(err) => {
                        let errno = if err.code == "42501" {
                            WASI_ERRNO_ACCES
                        } else {
                            WASI_ERRNO_INVAL
                        };
                        Ok(Some(Val::I32(errno)))
                    }
                }
            }
            HostSyscall::JdbLedgerTransfer => {
                if args.len() < 7 {
                    return Ok(Some(Val::I32(WASI_ERRNO_INVAL)));
                }
                let deb_ptr = args[0].as_i32().map_err(VmTrap::Runtime)? as u32;
                let deb_len = args[1].as_i32().map_err(VmTrap::Runtime)? as u32;
                let cred_ptr = args[2].as_i32().map_err(VmTrap::Runtime)? as u32;
                let cred_len = args[3].as_i32().map_err(VmTrap::Runtime)? as u32;
                let amount_minor = args[4].as_i64().map_err(VmTrap::Runtime)?;
                let idem_ptr = args[5].as_i32().map_err(VmTrap::Runtime)? as u32;
                let idem_len = args[6].as_i32().map_err(VmTrap::Runtime)? as u32;

                let read_str = |vm: &Self, p: u32, l: u32| -> Result<String, i32> {
                    let s = vm.mem_slice(p, l).map_err(|_| WASI_ERRNO_FAULT)?;
                    std::str::from_utf8(s)
                        .map(str::to_string)
                        .map_err(|_| WASI_ERRNO_INVAL)
                };
                let (debit, credit, idem) = match (
                    read_str(self, deb_ptr, deb_len),
                    read_str(self, cred_ptr, cred_len),
                    read_str(self, idem_ptr, idem_len),
                ) {
                    (Ok(d), Ok(c), Ok(i)) => (d, c, i),
                    (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                        return Ok(Some(Val::I32(e)));
                    }
                };
                if amount_minor <= 0 {
                    return Ok(Some(Val::I32(WASI_ERRNO_INVAL)));
                }
                if self
                    .world_rt
                    .check_sql_capability(self.world, "SELECT jouledb_ledger ledger_transfer")
                    .is_err()
                {
                    return Ok(Some(Val::I32(WASI_ERRNO_ACCES)));
                }
                let Some(exec) = self.executor else {
                    return Ok(Some(Val::I32(WASI_ERRNO_INVAL)));
                };
                let branch_id =
                    (!self.world.eq_ignore_ascii_case("main")).then(|| self.world.to_string());
                let qreq = QueryRequest {
                    sql: "SELECT ledger_transfer($1, $2, $3, $4)".to_string(),
                    args: vec![
                        serde_json::json!(idem),
                        serde_json::json!(debit),
                        serde_json::json!(credit),
                        serde_json::json!(amount_minor),
                    ],
                    branch_id,
                    ..Default::default()
                };
                match exec.execute(&qreq) {
                    Ok(_) => {
                        self.host_ledger_ops += 1;
                        Ok(Some(Val::I32(WASI_ERRNO_SUCCESS)))
                    }
                    Err(err) => {
                        let errno = if err.code == "42501" {
                            WASI_ERRNO_ACCES
                        } else {
                            WASI_ERRNO_INVAL
                        };
                        Ok(Some(Val::I32(errno)))
                    }
                }
            }
            HostSyscall::JdbOutboxStage => {
                if args.len() < 6 {
                    return Ok(Some(Val::I32(WASI_ERRNO_INVAL)));
                }
                let idem_ptr = args[0].as_i32().map_err(VmTrap::Runtime)? as u32;
                let idem_len = args[1].as_i32().map_err(VmTrap::Runtime)? as u32;
                let uri_ptr = args[2].as_i32().map_err(VmTrap::Runtime)? as u32;
                let uri_len = args[3].as_i32().map_err(VmTrap::Runtime)? as u32;
                let pay_ptr = args[4].as_i32().map_err(VmTrap::Runtime)? as u32;
                let pay_len = args[5].as_i32().map_err(VmTrap::Runtime)? as u32;

                let read_str = |vm: &Self, p: u32, l: u32| -> Result<String, i32> {
                    let s = vm.mem_slice(p, l).map_err(|_| WASI_ERRNO_FAULT)?;
                    std::str::from_utf8(s)
                        .map(str::to_string)
                        .map_err(|_| WASI_ERRNO_INVAL)
                };
                let (idem, uri, payload_raw) = match (
                    read_str(self, idem_ptr, idem_len),
                    read_str(self, uri_ptr, uri_len),
                    read_str(self, pay_ptr, pay_len),
                ) {
                    (Ok(i), Ok(u), Ok(p)) => (i, u, p),
                    (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                        return Ok(Some(Val::I32(e)));
                    }
                };
                let payload_val = serde_json::from_str::<serde_json::Value>(&payload_raw)
                    .unwrap_or(serde_json::Value::String(payload_raw));
                match self
                    .world_rt
                    .stage_outbox(self.world, &idem, "wasm-outbox", &uri, payload_val)
                {
                    Ok(_) => {
                        self.host_outbox_ops += 1;
                        Ok(Some(Val::I32(WASI_ERRNO_SUCCESS)))
                    }
                    Err(err) => {
                        let errno = if err.code == "42501" {
                            WASI_ERRNO_ACCES
                        } else {
                            WASI_ERRNO_INVAL
                        };
                        Ok(Some(Val::I32(errno)))
                    }
                }
            }
            HostSyscall::JdbEnergyRemainingUj => {
                let rem_fuel = self.fuel_limit.saturating_sub(self.fuel_used);
                Ok(Some(Val::I64((rem_fuel / 1_000) as i64)))
            }
            HostSyscall::JdbIsResumed => Ok(Some(Val::I32(i32::from(self.resumed_from_snapshot)))),
            HostSyscall::JdbResumeCode => Ok(Some(Val::I32(self.resume_code_in))),
            HostSyscall::JdbSnapshotYield => {
                if args.len() < 3 {
                    return Ok(Some(Val::I32(WASI_ERRNO_INVAL)));
                }
                let tag_ptr = args[0].as_i32().map_err(VmTrap::Runtime)? as u32;
                let tag_len = args[1].as_i32().map_err(VmTrap::Runtime)? as u32;
                let resume_code = args[2].as_i32().map_err(VmTrap::Runtime)?;
                let tag = if tag_len > 0 {
                    let Ok(s_bytes) = self.mem_slice(tag_ptr, tag_len) else {
                        return Ok(Some(Val::I32(WASI_ERRNO_FAULT)));
                    };
                    let Ok(s) = std::str::from_utf8(s_bytes) else {
                        return Ok(Some(Val::I32(WASI_ERRNO_INVAL)));
                    };
                    Some(s.to_string())
                } else {
                    None
                };
                Err(VmTrap::SnapshotYield { tag, resume_code })
            }
        }
    }

    fn block_arities(&self, bt: i64) -> Result<(usize, usize), VmTrap> {
        match bt {
            -64 => Ok((0, 0)), // 0x40 empty blocktype
            -1 => Ok((0, 1)),  // 0x7F i32
            -2 => Ok((0, 1)),  // 0x7E i64
            -3 => Ok((0, 1)),  // 0x7D f32
            -4 => Ok((0, 1)),  // 0x7C f64
            idx if idx >= 0 => {
                let ft = self
                    .module
                    .types
                    .get(idx as usize)
                    .ok_or_else(|| VmTrap::Runtime("invalid block type index".into()))?;
                Ok((ft.params.len(), ft.results.len()))
            }
            other => Err(VmTrap::Runtime(format!("invalid blocktype {other}"))),
        }
    }

    fn call_func(&mut self, func_idx: usize, args: Vec<Val>, depth: usize) -> Result<Vec<Val>, VmTrap> {
        if depth > 512 {
            return Err(VmTrap::Runtime("Wasm call stack depth limit exceeded".into()));
        }
        let fdef = self
            .module
            .funcs
            .get(func_idx)
            .cloned()
            .ok_or_else(|| VmTrap::Runtime(format!("function index {func_idx} out of bounds")))?;
        match fdef {
            FuncDef::Host { type_idx, call } => {
                if args.len() != self.module.types[type_idx].params.len() {
                    return Err(VmTrap::Runtime("host call arg count mismatch".into()));
                }
                let out = self.exec_host(call, &args)?;
                Ok(out.into_iter().collect())
            }
            FuncDef::Local(lf) => {
                let (nparams, nresults) = {
                    let ft = &self.module.types[lf.type_idx];
                    (ft.params.len(), ft.results.len())
                };
                if args.len() != nparams {
                    return Err(VmTrap::Runtime("local call arg count mismatch".into()));
                }
                let mut locals = args;
                for &vt in &lf.locals {
                    locals.push(Val::zero_of(vt));
                }
                let mut stack: Vec<Val> = Vec::with_capacity(32);
                let mut blocks: Vec<BlockFrame> = vec![BlockFrame {
                    kind: 0x00,
                    branch_pc: lf.code.len(),
                    end_pc: lf.code.len(),
                    stack_height: 0,
                    arity: nresults,
                    param_arity: 0,
                }];

                let mut cur = ByteCursor::new(&lf.code);
                let pop_val = |stk: &mut Vec<Val>| -> Result<Val, VmTrap> {
                    stk.pop()
                        .ok_or_else(|| VmTrap::Runtime("Wasm operand stack underflow".into()))
                };

                while cur.pos < lf.code.len() {
                    self.fuel_used += 1;
                    if self.fuel_used > self.fuel_limit {
                        return Err(VmTrap::FuelExhausted(self.fuel_limit));
                    }
                    let op_pc = cur.pos;
                    let op = cur.read_u8().map_err(VmTrap::Runtime)?;
                    match op {
                        0x00 => return Err(VmTrap::Runtime("Wasm unreachable executed".into())),
                        0x01 => {}
                        0x02 | 0x03 => {
                            let bt = cur.read_leb_i64().map_err(VmTrap::Runtime)?;
                            let (p_ar, r_ar) = self.block_arities(bt)?;
                            let end_pc = *lf
                                .jump_end
                                .get(&op_pc)
                                .ok_or_else(|| VmTrap::Runtime("missing block end".into()))?;
                            let base_h = stack.len().saturating_sub(p_ar);
                            blocks.push(BlockFrame {
                                kind: op,
                                branch_pc: if op == 0x03 { cur.pos } else { end_pc },
                                end_pc,
                                stack_height: base_h,
                                arity: if op == 0x03 { p_ar } else { r_ar },
                                param_arity: p_ar,
                            });
                        }
                        0x04 => {
                            let bt = cur.read_leb_i64().map_err(VmTrap::Runtime)?;
                            let (p_ar, r_ar) = self.block_arities(bt)?;
                            let cond = pop_val(&mut stack)?.as_i32().map_err(VmTrap::Runtime)?;
                            let end_pc = *lf
                                .jump_end
                                .get(&op_pc)
                                .ok_or_else(|| VmTrap::Runtime("missing if end".into()))?;
                            let base_h = stack.len().saturating_sub(p_ar);
                            if cond != 0 {
                                blocks.push(BlockFrame {
                                    kind: 0x04,
                                    branch_pc: end_pc,
                                    end_pc,
                                    stack_height: base_h,
                                    arity: r_ar,
                                    param_arity: p_ar,
                                });
                            } else if let Some(&else_pc) = lf.jump_else.get(&op_pc) {
                                blocks.push(BlockFrame {
                                    kind: 0x04,
                                    branch_pc: end_pc,
                                    end_pc,
                                    stack_height: base_h,
                                    arity: r_ar,
                                    param_arity: p_ar,
                                });
                                cur.pos = else_pc;
                            } else {
                                cur.pos = end_pc;
                            }
                        }
                        0x05 => {
                            // Reached `else` from the taken `then` branch -> jump to `end_pc`
                            let bf = blocks
                                .pop()
                                .ok_or_else(|| VmTrap::Runtime("block underflow on else".into()))?;
                            cur.pos = bf.end_pc;
                        }
                        0x0B => {
                            let bf = blocks
                                .pop()
                                .ok_or_else(|| VmTrap::Runtime("block underflow on end".into()))?;
                            let _ = bf.param_arity;
                            if blocks.is_empty() {
                                break;
                            }
                        }
                        0x0C | 0x0D => {
                            let label_depth =
                                cur.read_leb_u32().map_err(VmTrap::Runtime)? as usize;
                            let do_br = if op == 0x0D {
                                pop_val(&mut stack)?.as_i32().map_err(VmTrap::Runtime)? != 0
                            } else {
                                true
                            };
                            if do_br {
                                if label_depth >= blocks.len() {
                                    return Err(VmTrap::Runtime("branch depth out of bounds".into()));
                                }
                                let target_idx = blocks.len() - 1 - label_depth;
                                let target = blocks[target_idx];
                                let mut kept = Vec::with_capacity(target.arity);
                                for _ in 0..target.arity {
                                    kept.push(pop_val(&mut stack)?);
                                }
                                kept.reverse();
                                stack.truncate(target.stack_height);
                                stack.extend(kept);
                                if target.kind == 0x03 {
                                    blocks.truncate(target_idx + 1);
                                    cur.pos = target.branch_pc;
                                } else {
                                    blocks.truncate(target_idx);
                                    cur.pos = target.branch_pc;
                                    if blocks.is_empty() {
                                        break;
                                    }
                                }
                            }
                        }
                        0x0E => {
                            let cnt = cur.read_leb_u32().map_err(VmTrap::Runtime)? as usize;
                            let mut targets = Vec::with_capacity(cnt + 1);
                            for _ in 0..=cnt {
                                targets.push(
                                    cur.read_leb_u32().map_err(VmTrap::Runtime)? as usize,
                                );
                            }
                            let idx = pop_val(&mut stack)?.as_i32().map_err(VmTrap::Runtime)? as u32
                                as usize;
                            let label_depth = targets[idx.min(cnt)];
                            if label_depth >= blocks.len() {
                                return Err(VmTrap::Runtime("br_table depth out of bounds".into()));
                            }
                            let target_idx = blocks.len() - 1 - label_depth;
                            let target = blocks[target_idx];
                            let mut kept = Vec::with_capacity(target.arity);
                            for _ in 0..target.arity {
                                kept.push(pop_val(&mut stack)?);
                            }
                            kept.reverse();
                            stack.truncate(target.stack_height);
                            stack.extend(kept);
                            if target.kind == 0x03 {
                                blocks.truncate(target_idx + 1);
                                cur.pos = target.branch_pc;
                            } else {
                                blocks.truncate(target_idx);
                                cur.pos = target.branch_pc;
                                if blocks.is_empty() {
                                    break;
                                }
                            }
                        }
                        0x0F => {
                            // return
                            break;
                        }
                        0x10 => {
                            let callee = cur.read_leb_u32().map_err(VmTrap::Runtime)? as usize;
                            let ctype_idx = match self
                                .module
                                .funcs
                                .get(callee)
                                .ok_or_else(|| VmTrap::Runtime("call idx OOB".into()))?
                            {
                                FuncDef::Host { type_idx, .. } => *type_idx,
                                FuncDef::Local(l) => l.type_idx,
                            };
                            let nparams = self.module.types[ctype_idx].params.len();
                            let mut cargs = Vec::with_capacity(nparams);
                            for _ in 0..nparams {
                                cargs.push(pop_val(&mut stack)?);
                            }
                            cargs.reverse();
                            let res = self.call_func(callee, cargs, depth + 1)?;
                            stack.extend(res);
                        }
                        0x11 => {
                            let expected_t = cur.read_leb_u32().map_err(VmTrap::Runtime)? as usize;
                            let _tbl = cur.read_u8().map_err(VmTrap::Runtime)?;
                            let elem_idx =
                                pop_val(&mut stack)?.as_i32().map_err(VmTrap::Runtime)? as usize;
                            let callee = self
                                .table
                                .get(elem_idx)
                                .and_then(|x| *x)
                                .ok_or_else(|| VmTrap::Runtime("call_indirect uninitialized".into()))?;
                            let actual_t = match &self.module.funcs[callee] {
                                FuncDef::Host { type_idx, .. } => *type_idx,
                                FuncDef::Local(l) => l.type_idx,
                            };
                            if self.module.types[actual_t].params != self.module.types[expected_t].params
                                || self.module.types[actual_t].results != self.module.types[expected_t].results
                            {
                                return Err(VmTrap::Runtime(
                                    "call_indirect signature mismatch".into(),
                                ));
                            }
                            let nparams = self.module.types[expected_t].params.len();
                            let mut cargs = Vec::with_capacity(nparams);
                            for _ in 0..nparams {
                                cargs.push(pop_val(&mut stack)?);
                            }
                            cargs.reverse();
                            let res = self.call_func(callee, cargs, depth + 1)?;
                            stack.extend(res);
                        }
                        0x1A => {
                            let _ = pop_val(&mut stack)?;
                        }
                        0x1B => {
                            let c = pop_val(&mut stack)?.as_i32().map_err(VmTrap::Runtime)?;
                            let v2 = pop_val(&mut stack)?;
                            let v1 = pop_val(&mut stack)?;
                            stack.push(if c != 0 { v1 } else { v2 });
                        }
                        0x20 => {
                            let li = cur.read_leb_u32().map_err(VmTrap::Runtime)? as usize;
                            let v = *locals
                                .get(li)
                                .ok_or_else(|| VmTrap::Runtime("local.get OOB".into()))?;
                            stack.push(v);
                        }
                        0x21 => {
                            let li = cur.read_leb_u32().map_err(VmTrap::Runtime)? as usize;
                            let v = pop_val(&mut stack)?;
                            let slot = locals
                                .get_mut(li)
                                .ok_or_else(|| VmTrap::Runtime("local.set OOB".into()))?;
                            *slot = v;
                        }
                        0x22 => {
                            let li = cur.read_leb_u32().map_err(VmTrap::Runtime)? as usize;
                            let v = *stack
                                .last()
                                .ok_or_else(|| VmTrap::Runtime("local.tee empty stack".into()))?;
                            let slot = locals
                                .get_mut(li)
                                .ok_or_else(|| VmTrap::Runtime("local.tee OOB".into()))?;
                            *slot = v;
                        }
                        0x23 => {
                            let gi = cur.read_leb_u32().map_err(VmTrap::Runtime)? as usize;
                            let v = *self
                                .globals
                                .get(gi)
                                .ok_or_else(|| VmTrap::Runtime("global.get OOB".into()))?;
                            stack.push(v);
                        }
                        0x24 => {
                            let gi = cur.read_leb_u32().map_err(VmTrap::Runtime)? as usize;
                            let v = pop_val(&mut stack)?;
                            let slot = self
                                .globals
                                .get_mut(gi)
                                .ok_or_else(|| VmTrap::Runtime("global.set OOB".into()))?;
                            *slot = v;
                        }
                        0x28..=0x35 => {
                            let _align = cur.read_leb_u32().map_err(VmTrap::Runtime)?;
                            let offset = cur.read_leb_u32().map_err(VmTrap::Runtime)?;
                            let base =
                                pop_val(&mut stack)?.as_i32().map_err(VmTrap::Runtime)? as u32;
                            let ea = base
                                .checked_add(offset)
                                .ok_or_else(|| VmTrap::Runtime("load address overflow".into()))?;
                            let v = match op {
                                0x28 => {
                                    let s = self.mem_slice(ea, 4)?;
                                    Val::I32(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
                                }
                                0x29 => {
                                    let s = self.mem_slice(ea, 8)?;
                                    Val::I64(i64::from_le_bytes([
                                        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                                    ]))
                                }
                                0x2A => {
                                    let s = self.mem_slice(ea, 4)?;
                                    Val::F32(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
                                }
                                0x2B => {
                                    let s = self.mem_slice(ea, 8)?;
                                    Val::F64(f64::from_le_bytes([
                                        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                                    ]))
                                }
                                0x2C => Val::I32(self.mem_slice(ea, 1)?[0] as i8 as i32),
                                0x2D => Val::I32(self.mem_slice(ea, 1)?[0] as i32),
                                0x2E => {
                                    let s = self.mem_slice(ea, 2)?;
                                    Val::I32(i16::from_le_bytes([s[0], s[1]]) as i32)
                                }
                                0x2F => {
                                    let s = self.mem_slice(ea, 2)?;
                                    Val::I32(u16::from_le_bytes([s[0], s[1]]) as i32)
                                }
                                0x30 => Val::I64(self.mem_slice(ea, 1)?[0] as i8 as i64),
                                0x31 => Val::I64(self.mem_slice(ea, 1)?[0] as i64),
                                0x32 => {
                                    let s = self.mem_slice(ea, 2)?;
                                    Val::I64(i16::from_le_bytes([s[0], s[1]]) as i64)
                                }
                                0x33 => {
                                    let s = self.mem_slice(ea, 2)?;
                                    Val::I64(u16::from_le_bytes([s[0], s[1]]) as i64)
                                }
                                0x34 => {
                                    let s = self.mem_slice(ea, 4)?;
                                    Val::I64(i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as i64)
                                }
                                _ => {
                                    let s = self.mem_slice(ea, 4)?;
                                    Val::I64(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as i64)
                                }
                            };
                            stack.push(v);
                        }
                        0x36..=0x3E => {
                            let _align = cur.read_leb_u32().map_err(VmTrap::Runtime)?;
                            let offset = cur.read_leb_u32().map_err(VmTrap::Runtime)?;
                            let val = pop_val(&mut stack)?;
                            let base =
                                pop_val(&mut stack)?.as_i32().map_err(VmTrap::Runtime)? as u32;
                            let ea = base
                                .checked_add(offset)
                                .ok_or_else(|| VmTrap::Runtime("store address overflow".into()))?;
                            match op {
                                0x36 => {
                                    let v = val.as_i32().map_err(VmTrap::Runtime)?;
                                    self.mem_slice_mut(ea, 4)?.copy_from_slice(&v.to_le_bytes());
                                }
                                0x37 => {
                                    let v = val.as_i64().map_err(VmTrap::Runtime)?;
                                    self.mem_slice_mut(ea, 8)?.copy_from_slice(&v.to_le_bytes());
                                }
                                0x38 => {
                                    let v = val.as_f32().map_err(VmTrap::Runtime)?;
                                    self.mem_slice_mut(ea, 4)?.copy_from_slice(&v.to_le_bytes());
                                }
                                0x39 => {
                                    let v = val.as_f64().map_err(VmTrap::Runtime)?;
                                    self.mem_slice_mut(ea, 8)?.copy_from_slice(&v.to_le_bytes());
                                }
                                0x3A => {
                                    let v = val.as_i32().map_err(VmTrap::Runtime)? as u8;
                                    self.mem_slice_mut(ea, 1)?[0] = v;
                                }
                                0x3B => {
                                    let v = val.as_i32().map_err(VmTrap::Runtime)? as u16;
                                    self.mem_slice_mut(ea, 2)?.copy_from_slice(&v.to_le_bytes());
                                }
                                0x3C => {
                                    let v = val.as_i64().map_err(VmTrap::Runtime)? as u8;
                                    self.mem_slice_mut(ea, 1)?[0] = v;
                                }
                                0x3D => {
                                    let v = val.as_i64().map_err(VmTrap::Runtime)? as u16;
                                    self.mem_slice_mut(ea, 2)?.copy_from_slice(&v.to_le_bytes());
                                }
                                _ => {
                                    let v = val.as_i64().map_err(VmTrap::Runtime)? as u32;
                                    self.mem_slice_mut(ea, 4)?.copy_from_slice(&v.to_le_bytes());
                                }
                            }
                        }
                        0x3F => {
                            let _ = cur.read_u8().map_err(VmTrap::Runtime)?;
                            stack.push(Val::I32((self.memory.len() / WASM_PAGE_BYTES) as i32));
                        }
                        0x40 => {
                            let _ = cur.read_u8().map_err(VmTrap::Runtime)?;
                            let delta =
                                pop_val(&mut stack)?.as_i32().map_err(VmTrap::Runtime)? as usize;
                            let cur_pages = self.memory.len() / WASM_PAGE_BYTES;
                            let new_pages = cur_pages.saturating_add(delta);
                            if new_pages > self.max_pages {
                                stack.push(Val::I32(-1));
                            } else {
                                self.memory.resize(new_pages * WASM_PAGE_BYTES, 0);
                                stack.push(Val::I32(cur_pages as i32));
                            }
                        }
                        0x41 => stack.push(Val::I32(cur.read_leb_i32().map_err(VmTrap::Runtime)?)),
                        0x42 => stack.push(Val::I64(cur.read_leb_i64().map_err(VmTrap::Runtime)?)),
                        0x43 => {
                            let b = cur.read_slice(4).map_err(VmTrap::Runtime)?;
                            stack.push(Val::F32(f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
                        }
                        0x44 => {
                            let b = cur.read_slice(8).map_err(VmTrap::Runtime)?;
                            stack.push(Val::F64(f64::from_le_bytes([
                                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                            ])));
                        }
                        0x45 => {
                            let a = pop_val(&mut stack)?.as_i32().map_err(VmTrap::Runtime)?;
                            stack.push(Val::I32(i32::from(a == 0)));
                        }
                        0x46..=0x4F => {
                            let b = pop_val(&mut stack)?.as_i32().map_err(VmTrap::Runtime)?;
                            let a = pop_val(&mut stack)?.as_i32().map_err(VmTrap::Runtime)?;
                            let r = match op {
                                0x46 => a == b,
                                0x47 => a != b,
                                0x48 => a < b,
                                0x49 => (a as u32) < (b as u32),
                                0x4A => a > b,
                                0x4B => (a as u32) > (b as u32),
                                0x4C => a <= b,
                                0x4D => (a as u32) <= (b as u32),
                                0x4E => a >= b,
                                _ => (a as u32) >= (b as u32),
                            };
                            stack.push(Val::I32(i32::from(r)));
                        }
                        0x50 => {
                            let a = pop_val(&mut stack)?.as_i64().map_err(VmTrap::Runtime)?;
                            stack.push(Val::I32(i32::from(a == 0)));
                        }
                        0x51..=0x5A => {
                            let b = pop_val(&mut stack)?.as_i64().map_err(VmTrap::Runtime)?;
                            let a = pop_val(&mut stack)?.as_i64().map_err(VmTrap::Runtime)?;
                            let r = match op {
                                0x51 => a == b,
                                0x52 => a != b,
                                0x53 => a < b,
                                0x54 => (a as u64) < (b as u64),
                                0x55 => a > b,
                                0x56 => (a as u64) > (b as u64),
                                0x57 => a <= b,
                                0x58 => (a as u64) <= (b as u64),
                                0x59 => a >= b,
                                _ => (a as u64) >= (b as u64),
                            };
                            stack.push(Val::I32(i32::from(r)));
                        }
                        0x61..=0x66 => {
                            let b = pop_val(&mut stack)?.as_f64().map_err(VmTrap::Runtime)?;
                            let a = pop_val(&mut stack)?.as_f64().map_err(VmTrap::Runtime)?;
                            let r = match op {
                                0x61 => a == b,
                                0x62 => a != b,
                                0x63 => a < b,
                                0x64 => a > b,
                                0x65 => a <= b,
                                _ => a >= b,
                            };
                            stack.push(Val::I32(i32::from(r)));
                        }
                        0x67..=0x69 => {
                            let a = pop_val(&mut stack)?.as_i32().map_err(VmTrap::Runtime)?;
                            let v = match op {
                                0x67 => a.leading_zeros() as i32,
                                0x68 => a.trailing_zeros() as i32,
                                _ => a.count_ones() as i32,
                            };
                            stack.push(Val::I32(v));
                        }
                        0x6A..=0x78 => {
                            let b = pop_val(&mut stack)?.as_i32().map_err(VmTrap::Runtime)?;
                            let a = pop_val(&mut stack)?.as_i32().map_err(VmTrap::Runtime)?;
                            let v = match op {
                                0x6A => a.wrapping_add(b),
                                0x6B => a.wrapping_sub(b),
                                0x6C => a.wrapping_mul(b),
                                0x6D => {
                                    if b == 0 {
                                        return Err(VmTrap::Runtime("i32.div_s by zero".into()));
                                    }
                                    a.wrapping_div(b)
                                }
                                0x6E => {
                                    if b == 0 {
                                        return Err(VmTrap::Runtime("i32.div_u by zero".into()));
                                    }
                                    ((a as u32) / (b as u32)) as i32
                                }
                                0x6F => {
                                    if b == 0 {
                                        return Err(VmTrap::Runtime("i32.rem_s by zero".into()));
                                    }
                                    a.wrapping_rem(b)
                                }
                                0x70 => {
                                    if b == 0 {
                                        return Err(VmTrap::Runtime("i32.rem_u by zero".into()));
                                    }
                                    ((a as u32) % (b as u32)) as i32
                                }
                                0x71 => a & b,
                                0x72 => a | b,
                                0x73 => a ^ b,
                                0x74 => a.wrapping_shl(b as u32),
                                0x75 => a.wrapping_shr(b as u32),
                                0x76 => ((a as u32).wrapping_shr(b as u32)) as i32,
                                0x77 => a.rotate_left(b as u32),
                                _ => a.rotate_right(b as u32),
                            };
                            stack.push(Val::I32(v));
                        }
                        0x79..=0x7B => {
                            let a = pop_val(&mut stack)?.as_i64().map_err(VmTrap::Runtime)?;
                            let v = match op {
                                0x79 => a.leading_zeros() as i64,
                                0x7A => a.trailing_zeros() as i64,
                                _ => a.count_ones() as i64,
                            };
                            stack.push(Val::I64(v));
                        }
                        0x7C..=0x8A => {
                            let b = pop_val(&mut stack)?.as_i64().map_err(VmTrap::Runtime)?;
                            let a = pop_val(&mut stack)?.as_i64().map_err(VmTrap::Runtime)?;
                            let v = match op {
                                0x7C => a.wrapping_add(b),
                                0x7D => a.wrapping_sub(b),
                                0x7E => a.wrapping_mul(b),
                                0x7F => {
                                    if b == 0 {
                                        return Err(VmTrap::Runtime("i64.div_s by zero".into()));
                                    }
                                    a.wrapping_div(b)
                                }
                                0x80 => {
                                    if b == 0 {
                                        return Err(VmTrap::Runtime("i64.div_u by zero".into()));
                                    }
                                    ((a as u64) / (b as u64)) as i64
                                }
                                0x81 => {
                                    if b == 0 {
                                        return Err(VmTrap::Runtime("i64.rem_s by zero".into()));
                                    }
                                    a.wrapping_rem(b)
                                }
                                0x82 => {
                                    if b == 0 {
                                        return Err(VmTrap::Runtime("i64.rem_u by zero".into()));
                                    }
                                    ((a as u64) % (b as u64)) as i64
                                }
                                0x83 => a & b,
                                0x84 => a | b,
                                0x85 => a ^ b,
                                0x86 => a.wrapping_shl(b as u32),
                                0x87 => a.wrapping_shr(b as u32),
                                0x88 => ((a as u64).wrapping_shr(b as u64 as u32)) as i64,
                                0x89 => a.rotate_left(b as u32),
                                _ => a.rotate_right(b as u32),
                            };
                            stack.push(Val::I64(v));
                        }
                        0x99..=0xA6 => {
                            match op {
                                0x99 => {
                                    let a = pop_val(&mut stack)?.as_f64().map_err(VmTrap::Runtime)?;
                                    stack.push(Val::F64(a.abs()));
                                }
                                0x9A => {
                                    let a = pop_val(&mut stack)?.as_f64().map_err(VmTrap::Runtime)?;
                                    stack.push(Val::F64(-a));
                                }
                                0x9F => {
                                    let a = pop_val(&mut stack)?.as_f64().map_err(VmTrap::Runtime)?;
                                    stack.push(Val::F64(a.sqrt()));
                                }
                                0xA0..=0xA3 => {
                                    let b = pop_val(&mut stack)?.as_f64().map_err(VmTrap::Runtime)?;
                                    let a = pop_val(&mut stack)?.as_f64().map_err(VmTrap::Runtime)?;
                                    let r = match op {
                                        0xA0 => a + b,
                                        0xA1 => a - b,
                                        0xA2 => a * b,
                                        _ => a / b,
                                    };
                                    stack.push(Val::F64(r));
                                }
                                0xA4 => {
                                    let b = pop_val(&mut stack)?.as_f64().map_err(VmTrap::Runtime)?;
                                    let a = pop_val(&mut stack)?.as_f64().map_err(VmTrap::Runtime)?;
                                    stack.push(Val::F64(a.min(b)));
                                }
                                0xA5 => {
                                    let b = pop_val(&mut stack)?.as_f64().map_err(VmTrap::Runtime)?;
                                    let a = pop_val(&mut stack)?.as_f64().map_err(VmTrap::Runtime)?;
                                    stack.push(Val::F64(a.max(b)));
                                }
                                _ => {
                                    return Err(VmTrap::Runtime(format!(
                                        "unsupported f64 opcode 0x{op:02x}"
                                    )));
                                }
                            }
                        }
                        0xA7 => {
                            let a = pop_val(&mut stack)?.as_i64().map_err(VmTrap::Runtime)?;
                            stack.push(Val::I32(a as i32));
                        }
                        0xAC => {
                            let a = pop_val(&mut stack)?.as_i32().map_err(VmTrap::Runtime)?;
                            stack.push(Val::I64(a as i64));
                        }
                        0xAD => {
                            let a = pop_val(&mut stack)?.as_i32().map_err(VmTrap::Runtime)?;
                            stack.push(Val::I64((a as u32) as i64));
                        }
                        0xB7 => {
                            let a = pop_val(&mut stack)?.as_i32().map_err(VmTrap::Runtime)?;
                            stack.push(Val::F64(a as f64));
                        }
                        0xB8 => {
                            let a = pop_val(&mut stack)?.as_i32().map_err(VmTrap::Runtime)?;
                            stack.push(Val::F64((a as u32) as f64));
                        }
                        0xB9 => {
                            let a = pop_val(&mut stack)?.as_i64().map_err(VmTrap::Runtime)?;
                            stack.push(Val::F64(a as f64));
                        }
                        0xBA => {
                            let a = pop_val(&mut stack)?.as_i64().map_err(VmTrap::Runtime)?;
                            stack.push(Val::F64((a as u64) as f64));
                        }
                        0xBC => {
                            let a = pop_val(&mut stack)?.as_f32().map_err(VmTrap::Runtime)?;
                            stack.push(Val::I32(a.to_bits() as i32));
                        }
                        0xBD => {
                            let a = pop_val(&mut stack)?.as_f64().map_err(VmTrap::Runtime)?;
                            stack.push(Val::I64(a.to_bits() as i64));
                        }
                        0xBE => {
                            let a = pop_val(&mut stack)?.as_i32().map_err(VmTrap::Runtime)?;
                            stack.push(Val::F32(f32::from_bits(a as u32)));
                        }
                        0xBF => {
                            let a = pop_val(&mut stack)?.as_i64().map_err(VmTrap::Runtime)?;
                            stack.push(Val::F64(f64::from_bits(a as u64)));
                        }
                        0xC0 => {
                            let a = pop_val(&mut stack)?.as_i32().map_err(VmTrap::Runtime)?;
                            stack.push(Val::I32((a as i8) as i32));
                        }
                        0xC1 => {
                            let a = pop_val(&mut stack)?.as_i32().map_err(VmTrap::Runtime)?;
                            stack.push(Val::I32((a as i16) as i32));
                        }
                        other => {
                            return Err(VmTrap::Runtime(format!(
                                "unsupported Wasm opcode 0x{other:02x}"
                            )));
                        }
                    }
                }

                let mut res = Vec::with_capacity(nresults);
                for _ in 0..nresults {
                    res.push(pop_val(&mut stack)?);
                }
                res.reverse();
                Ok(res)
            }
        }
    }
}

fn compile_or_get_wasm_module(
    norm_wasm_path: &str,
    bytes: &[u8],
) -> Result<(Arc<CompiledWasmModule>, bool), QueryErrorResponse> {
    if bytes.len() < 8 || bytes[0..4] != [0x00, b'a', b's', b'm'] {
        return Err(QueryErrorResponse::execution_error(&format!(
            "invalid WebAssembly magic header in '{norm_wasm_path}'"
        )));
    }
    let wasm_ver = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if wasm_ver != 1 {
        return Err(QueryErrorResponse::execution_error(&format!(
            "unsupported WebAssembly version {wasm_ver} in '{norm_wasm_path}'"
        )));
    }

    let hash_key = *blake3::hash(bytes).as_bytes();
    if let Ok(g) = wasm_module_cache().read()
        && let Some(hit) = g.get(&hash_key)
    {
        return Ok((hit.clone(), true));
    }

    let parse_err =
        |msg: String| QueryErrorResponse::execution_error(&format!("Wasm decode error: {msg}"));

    let mut cur = ByteCursor::new(&bytes[8..]);
    let mut types: Vec<FuncType> = Vec::new();
    let mut funcs: Vec<FuncDef> = Vec::new();
    let mut local_func_types: Vec<usize> = Vec::new();
    let mut init_table_len = 0usize;
    let mut init_globals: Vec<Val> = Vec::new();
    let mut init_pages = 1usize;
    let mut max_pages = MAX_WASM_PAGES;
    let mut exports: BTreeMap<String, (u8, usize)> = BTreeMap::new();
    let mut start_func: Option<usize> = None;
    let mut elem_segments: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut code_bodies: Vec<(Vec<ValType>, Vec<u8>)> = Vec::new();
    let mut data_segments: Vec<(usize, Vec<u8>)> = Vec::new();

    while cur.remaining() > 0 {
        let sec_id = cur.read_u8().map_err(parse_err)?;
        let sec_len = cur.read_leb_u32().map_err(parse_err)? as usize;
        let sec_bytes = cur.read_slice(sec_len).map_err(parse_err)?;
        let mut sc = ByteCursor::new(sec_bytes);
        match sec_id {
            0 => {} // Custom section (name / producers / debug)
            1 => {
                let cnt = sc.read_leb_u32().map_err(parse_err)?;
                for _ in 0..cnt {
                    let form = sc.read_u8().map_err(parse_err)?;
                    if form != 0x60 {
                        return Err(parse_err(format!("expected functype 0x60, got 0x{form:02x}")));
                    }
                    let np = sc.read_leb_u32().map_err(parse_err)? as usize;
                    let mut params = Vec::with_capacity(np);
                    for _ in 0..np {
                        params.push(sc.read_val_type().map_err(parse_err)?);
                    }
                    let nr = sc.read_leb_u32().map_err(parse_err)? as usize;
                    let mut results = Vec::with_capacity(nr);
                    for _ in 0..nr {
                        results.push(sc.read_val_type().map_err(parse_err)?);
                    }
                    types.push(FuncType { params, results });
                }
            }
            2 => {
                let cnt = sc.read_leb_u32().map_err(parse_err)?;
                for _ in 0..cnt {
                    let mod_name = sc.read_str().map_err(parse_err)?;
                    let field_name = sc.read_str().map_err(parse_err)?;
                    let kind = sc.read_u8().map_err(parse_err)?;
                    match kind {
                        0x00 => {
                            let tidx = sc.read_leb_u32().map_err(parse_err)? as usize;
                            let call = resolve_host_import(&mod_name, &field_name)
                                .map_err(parse_err)?;
                            funcs.push(FuncDef::Host {
                                type_idx: tidx,
                                call,
                            });
                        }
                        0x02 => {
                            let flags = sc.read_u8().map_err(parse_err)?;
                            init_pages =
                                (sc.read_leb_u32().map_err(parse_err)? as usize).min(MAX_WASM_PAGES);
                            if (flags & 1) != 0 {
                                max_pages = (sc.read_leb_u32().map_err(parse_err)? as usize)
                                    .min(MAX_WASM_PAGES);
                            }
                        }
                        other => {
                            return Err(parse_err(format!(
                                "unsupported Wasm import kind 0x{other:02x}"
                            )));
                        }
                    }
                }
            }
            3 => {
                let cnt = sc.read_leb_u32().map_err(parse_err)?;
                for _ in 0..cnt {
                    local_func_types.push(sc.read_leb_u32().map_err(parse_err)? as usize);
                }
            }
            4 => {
                let cnt = sc.read_leb_u32().map_err(parse_err)?;
                for _ in 0..cnt {
                    let _elem_type = sc.read_u8().map_err(parse_err)?;
                    let flags = sc.read_u8().map_err(parse_err)?;
                    let init_n =
                        (sc.read_leb_u32().map_err(parse_err)? as usize).min(65_536);
                    if (flags & 1) != 0 {
                        let _max_n = sc.read_leb_u32().map_err(parse_err)?;
                    }
                    init_table_len = init_table_len.max(init_n);
                }
            }
            5 => {
                let cnt = sc.read_leb_u32().map_err(parse_err)?;
                for _ in 0..cnt {
                    let flags = sc.read_u8().map_err(parse_err)?;
                    init_pages =
                        (sc.read_leb_u32().map_err(parse_err)? as usize).min(MAX_WASM_PAGES);
                    if (flags & 1) != 0 {
                        max_pages =
                            (sc.read_leb_u32().map_err(parse_err)? as usize).min(MAX_WASM_PAGES);
                    }
                }
            }
            6 => {
                let cnt = sc.read_leb_u32().map_err(parse_err)?;
                for _ in 0..cnt {
                    let _vt = sc.read_val_type().map_err(parse_err)?;
                    let _mut = sc.read_u8().map_err(parse_err)?;
                    let init_v = eval_const_expr(&mut sc, &init_globals).map_err(parse_err)?;
                    init_globals.push(init_v);
                }
            }
            7 => {
                let cnt = sc.read_leb_u32().map_err(parse_err)?;
                for _ in 0..cnt {
                    let name = sc.read_str().map_err(parse_err)?;
                    let kind = sc.read_u8().map_err(parse_err)?;
                    let idx = sc.read_leb_u32().map_err(parse_err)? as usize;
                    exports.insert(name, (kind, idx));
                }
            }
            8 => {
                start_func = Some(sc.read_leb_u32().map_err(parse_err)? as usize);
            }
            9 => {
                let cnt = sc.read_leb_u32().map_err(parse_err)?;
                for _ in 0..cnt {
                    let _tbl_idx = sc.read_leb_u32().map_err(parse_err)?;
                    let off = eval_const_expr(&mut sc, &init_globals)
                        .and_then(Val::as_i32)
                        .map_err(parse_err)? as usize;
                    let n = sc.read_leb_u32().map_err(parse_err)? as usize;
                    let mut fidxs = Vec::with_capacity(n);
                    for _ in 0..n {
                        fidxs.push(sc.read_leb_u32().map_err(parse_err)? as usize);
                    }
                    elem_segments.push((off, fidxs));
                }
            }
            10 => {
                let cnt = sc.read_leb_u32().map_err(parse_err)? as usize;
                if cnt != local_func_types.len() {
                    return Err(parse_err("Wasm function/code count mismatch".into()));
                }
                for _ in 0..cnt {
                    let body_len = sc.read_leb_u32().map_err(parse_err)? as usize;
                    let body = sc.read_slice(body_len).map_err(parse_err)?;
                    let mut bc = ByteCursor::new(body);
                    let decl_cnt = bc.read_leb_u32().map_err(parse_err)?;
                    let mut locals = Vec::new();
                    for _ in 0..decl_cnt {
                        let n = bc.read_leb_u32().map_err(parse_err)? as usize;
                        let vt = bc.read_val_type().map_err(parse_err)?;
                        if locals.len().saturating_add(n) > 8_192 {
                            return Err(parse_err("excessive Wasm local count".into()));
                        }
                        for _ in 0..n {
                            locals.push(vt);
                        }
                    }
                    let code_slice = bc.read_slice(bc.remaining()).map_err(parse_err)?.to_vec();
                    code_bodies.push((locals, code_slice));
                }
            }
            11 => {
                let cnt = sc.read_leb_u32().map_err(parse_err)?;
                for _ in 0..cnt {
                    let flags = sc.read_leb_u32().map_err(parse_err)?;
                    if flags != 0 {
                        return Err(parse_err(format!("unsupported data segment mode {flags}")));
                    }
                    let off = eval_const_expr(&mut sc, &init_globals)
                        .and_then(Val::as_i32)
                        .map_err(parse_err)? as usize;
                    let dlen = sc.read_leb_u32().map_err(parse_err)? as usize;
                    let dbytes = sc.read_slice(dlen).map_err(parse_err)?.to_vec();
                    data_segments.push((off, dbytes));
                }
            }
            _ => {}
        }
    }

    for (tidx, (locals, code)) in local_func_types.into_iter().zip(code_bodies) {
        if tidx >= types.len() {
            return Err(parse_err("function type index out of bounds".into()));
        }
        let (jump_end, jump_else) = compute_control_jumps(&code).map_err(parse_err)?;
        funcs.push(FuncDef::Local(Arc::new(LocalFunc {
            type_idx: tidx,
            locals,
            code,
            jump_end,
            jump_else,
        })));
    }

    let compiled = Arc::new(CompiledWasmModule {
        wasm_ver,
        types,
        funcs,
        init_table_len,
        init_globals,
        init_pages,
        max_pages,
        exports,
        start_func,
        elem_segments,
        data_segments,
    });
    if let Ok(mut g) = wasm_module_cache().write() {
        if g.len() >= 128 {
            g.clear();
        }
        g.insert(hash_key, compiled.clone());
    }
    Ok((compiled, false))
}

/// Execute a `.wasm` binary inside `world`'s capability-scoped `WorldCommit` CoW VFS!
pub fn execute_wasi_module(
    world_rt: &WorldRuntime,
    world: &str,
    norm_wasm_path: &str,
    bytes: &[u8],
    req: &WorldExecReq,
    t0: Instant,
) -> Result<WorldExecReceipt, QueryErrorResponse> {
    execute_wasi_module_with_executor(world_rt, None, world, norm_wasm_path, bytes, req, t0)
}

/// Execute a `.wasm` binary inside `world` with optional `jouledb_env` SQL + Ledger + Outbox host ABI!
pub fn execute_wasi_module_with_executor(
    world_rt: &WorldRuntime,
    executor: Option<&dyn QueryExecutor>,
    world: &str,
    norm_wasm_path: &str,
    bytes: &[u8],
    req: &WorldExecReq,
    t0: Instant,
) -> Result<WorldExecReceipt, QueryErrorResponse> {
    execute_wasi_module_with_snapshot_opts(
        world_rt,
        executor,
        world,
        norm_wasm_path,
        bytes,
        req,
        &WasiSnapshotExecOpts::default(),
        t0,
    )
}

/// Execute or resume a `.wasm` binary inside `world` with optional content-addressed snapshot capture/restore!
#[allow(clippy::too_many_arguments)]
pub fn execute_wasi_module_with_snapshot_opts(
    world_rt: &WorldRuntime,
    executor: Option<&dyn QueryExecutor>,
    world: &str,
    norm_wasm_path: &str,
    bytes: &[u8],
    req: &WorldExecReq,
    snap_opts: &WasiSnapshotExecOpts,
    t0: Instant,
) -> Result<WorldExecReceipt, QueryErrorResponse> {
    let parse_err =
        |msg: String| QueryErrorResponse::execution_error(&format!("Wasm decode error: {msg}"));
    let module_blake3_hex = blake3::hash(bytes).to_hex().to_string();
    let (module, wasm_cache_hit) = compile_or_get_wasm_module(norm_wasm_path, bytes)?;
    let wasm_ver = module.wasm_ver;

    // Locate entrypoint (explicit `snap_opts.entrypoint`, or `_start` / `main` / `run` / `start_func`)
    let entry_func = if let Some(ref ep) = snap_opts.entrypoint {
        let idx = module
            .exports
            .get(ep.as_str())
            .and_then(|&(k, idx)| (k == 0x00).then_some(idx))
            .ok_or_else(|| {
                QueryErrorResponse::execution_error(&format!(
                    "exported Wasm function '{ep}' not found in '{norm_wasm_path}'"
                ))
            })?;
        Some(idx)
    } else {
        module
            .exports
            .get("_start")
            .or_else(|| module.exports.get("main"))
            .or_else(|| module.exports.get("run"))
            .and_then(|&(k, idx)| (k == 0x00).then_some(idx))
            .or(module.start_func)
    };

    let Some(entry_idx) = entry_func else {
        // Valid header-only / library `.wasm` module with no runnable entrypoint
        let vfs_root = world_rt.vfs_root_hex(world)?;
        return Ok(WorldExecReceipt {
            world: world.to_string(),
            runtime_mode: format!("wasi-p2-sandbox(wasm_v{wasm_ver}, zero-ambient-env)"),
            exit_code: 0,
            stdout: format!(
                "validated WASI module {norm_wasm_path} ({} bytes, blake3={module_blake3_hex})\n",
                bytes.len(),
            ),
            stderr: String::new(),
            duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
            files_projected: 1,
            files_created: Vec::new(),
            files_modified: Vec::new(),
            files_deleted: Vec::new(),
            new_vfs_root: vfs_root,
            wasm_cache_hit,
            host_sql_ops: 0,
            host_ledger_ops: 0,
            host_outbox_ops: 0,
            snapshot_id: None,
            resumed_from_snapshot: false,
        });
    };

    let max_pages = module.max_pages;
    let (memory, globals, resumed_from_snapshot, resume_code_in) =
        if let Some(ref resume_id) = snap_opts.resume_snapshot_id {
            let snap = world_rt.get_wasm_snapshot(resume_id).ok_or_else(|| {
                QueryErrorResponse::execution_error(&format!(
                    "Wasm snapshot '{resume_id}' not found"
                ))
            })?;
            if snap.module_blake3 != module_blake3_hex {
                return Err(QueryErrorResponse::execution_error(&format!(
                    "snapshot '{resume_id}' module BLAKE3 mismatch ({} != {})",
                    snap.module_blake3, module_blake3_hex
                )));
            }
            let pages = (snap.memory_pages as usize)
                .max(module.init_pages)
                .min(max_pages);
            let mut mem = vec![0u8; pages * WASM_PAGE_BYTES];
            for (&chunk_idx, chunk_bytes) in &snap.chunks_4k {
                let start_off =
                    (chunk_idx as usize) * crate::world_commit::WASM_SNAPSHOT_CHUNK_BYTES;
                let end_off = start_off.saturating_add(chunk_bytes.len());
                if end_off <= mem.len() {
                    mem[start_off..end_off].copy_from_slice(chunk_bytes);
                }
            }
            let mut globs = module.init_globals.clone();
            for (gi, &(gk, gv)) in snap.globals_encoded.iter().enumerate() {
                if gi < globs.len() {
                    globs[gi] = Val::decode_global(gk, gv);
                }
            }
            (mem, globs, true, snap.resume_code)
        } else {
            let mut mem = vec![0u8; module.init_pages * WASM_PAGE_BYTES];
            for (off, dbytes) in &module.data_segments {
                let end = off
                    .checked_add(dbytes.len())
                    .ok_or_else(|| parse_err("data segment overflow".into()))?;
                if end > mem.len() {
                    let need_pages = end.div_ceil(WASM_PAGE_BYTES);
                    if need_pages > max_pages {
                        return Err(parse_err("data segment exceeds linear memory max".into()));
                    }
                    mem.resize(need_pages * WASM_PAGE_BYTES, 0);
                }
                mem[*off..end].copy_from_slice(dbytes);
            }
            (mem, module.init_globals.clone(), false, 0)
        };

    let mut table = vec![None; module.init_table_len];
    for (off, fidxs) in &module.elem_segments {
        let need = off.saturating_add(fidxs.len());
        if need > table.len() {
            table.resize(need, None);
        }
        for (i, &fi) in fidxs.iter().enumerate() {
            table[*off + i] = Some(fi);
        }
    }

    // Build zero-ambient-authority guest argv + env
    let mut guest_args = Vec::new();
    if req.program.eq_ignore_ascii_case("wasi") {
        if req.args.is_empty() {
            guest_args.push(norm_wasm_path.to_string());
        } else {
            guest_args.extend(req.args.iter().cloned());
        }
    } else {
        guest_args.push(norm_wasm_path.to_string());
        guest_args.extend(req.args.iter().cloned());
    }

    let mut guest_envs = vec![format!("JOULEDB_WORLD={world}")];
    let mut fuel_limit = DEFAULT_FUEL_LIMIT;
    if let Some(pol) = world_rt.capability_policy(world) {
        if let Some(max_uj) = pol.max_energy_uj {
            // Deterministic fuel conversion: 1 instruction = 1 nJ => 1_000 instructions per uJ!
            fuel_limit = max_uj.saturating_mul(1_000).clamp(1, 500_000_000);
        }
        for (idx, handle) in pol.sealed_secret_handles.iter().enumerate() {
            let val = format!("sealed://{handle}");
            guest_envs.push(format!("JOULEDB_SEALED_SECRET_{idx}={val}"));
            let sanitized: String = handle
                .chars()
                .map(|ch| {
                    if ch.is_ascii_alphanumeric() {
                        ch.to_ascii_uppercase()
                    } else {
                        '_'
                    }
                })
                .collect();
            if !sanitized.is_empty() {
                guest_envs.push(format!("JOULEDB_SEALED_SECRET_{sanitized}={val}"));
            }
        }
    }
    if let Some(tms) = req.timeout_ms {
        fuel_limit = fuel_limit.min(tms.saturating_mul(25_000).max(1_000));
    }

    if entry_idx >= module.funcs.len() {
        return Err(parse_err("entry function index OOB".into()));
    }
    let entry_type_idx = match &module.funcs[entry_idx] {
        FuncDef::Host { type_idx, .. } => *type_idx,
        FuncDef::Local(l) => l.type_idx,
    };
    let entry_params: Vec<Val> = module.types[entry_type_idx]
        .params
        .iter()
        .map(|&vt| Val::zero_of(vt))
        .collect();

    let mut vm = WasiVm {
        world_rt,
        executor,
        world,
        module,
        table,
        globals,
        memory,
        max_pages,
        args: guest_args,
        envs: guest_envs,
        stdout: Vec::new(),
        stderr: Vec::new(),
        vfs_overlay: BTreeMap::new(),
        pre_hashes: BTreeMap::new(),
        mutated_paths: BTreeMap::new(),
        fds: BTreeMap::new(),
        next_fd: 4,
        rng_state: 0x9E37_79B9_7F4A_7C15,
        fuel_limit,
        fuel_used: 0,
        host_sql_ops: 0,
        host_ledger_ops: 0,
        host_outbox_ops: 0,
        resumed_from_snapshot,
        resume_code_in,
    };

    let mut yielded_snapshot: Option<(Option<String>, i32)> = None;
    let exit_code = match vm.call_func(entry_idx, entry_params, 0) {
        Ok(vals) => match vals.first() {
            Some(Val::I32(c)) => *c,
            _ => 0,
        },
        Err(VmTrap::ProcExit(code)) => code,
        Err(VmTrap::SnapshotYield { tag, resume_code }) => {
            yielded_snapshot = Some((tag, resume_code));
            resume_code
        }
        Err(VmTrap::FuelExhausted(lim)) => {
            return Err(QueryErrorResponse {
                code: "57014".into(),
                message: format!(
                    "WASI sandbox fuel limit ({lim} instructions) exhausted in '{norm_wasm_path}' on world '{world}'"
                ),
                line: None,
                column: None,
            });
        }
        Err(VmTrap::Runtime(msg)) => {
            return Err(QueryErrorResponse::execution_error(&format!(
                "WASI trap in '{norm_wasm_path}': {msg}"
            )));
        }
    };

    // Fold CoW overlay mutations atomically back into `world`'s `JouleAgentFs` + `OpLog`!
    let actor = req.actor.as_deref().unwrap_or("wasi-sandbox");
    let files_projected = vm.vfs_overlay.len().max(1);
    let mut files_created = Vec::new();
    let mut files_modified = Vec::new();
    let mut files_deleted = Vec::new();

    for (vpath, was_written) in &vm.mutated_paths {
        if *was_written {
            if let Some(Some(new_bytes)) = vm.vfs_overlay.get(vpath) {
                let new_h = blake3::hash(new_bytes);
                match vm.pre_hashes.get(vpath) {
                    None => {
                        if world_rt
                            .write_vfs_bytes(world, vpath, new_bytes, actor)
                            .is_ok()
                        {
                            files_created.push(vpath.clone());
                        }
                    }
                    Some(old_h) if *old_h != new_h => {
                        if world_rt
                            .write_vfs_bytes(world, vpath, new_bytes, actor)
                            .is_ok()
                        {
                            files_modified.push(vpath.clone());
                        }
                    }
                    _ => {}
                }
            }
        } else if vm.pre_hashes.contains_key(vpath)
            && world_rt.delete_vfs_file(world, vpath).is_ok()
        {
            files_deleted.push(vpath.clone());
        }
    }

    // Record content-addressed Wasm snapshot if yielded via `jdb_snapshot_yield` or requested via `capture_snapshot_tag`!
    let snapshot_id = if yielded_snapshot.is_some() || snap_opts.capture_snapshot_tag.is_some() {
        let (eff_tag, eff_code) = match yielded_snapshot {
            Some((ytag, ycode)) => (
                ytag.or_else(|| snap_opts.capture_snapshot_tag.clone()),
                ycode,
            ),
            None => (snap_opts.capture_snapshot_tag.clone(), exit_code),
        };
        let encoded_globals: Vec<(u8, u64)> =
            vm.globals.iter().copied().map(Val::encode_global).collect();
        let sum = world_rt.record_wasm_snapshot(
            world,
            norm_wasm_path,
            &module_blake3_hex,
            &vm.memory,
            encoded_globals,
            eff_code,
            vm.fuel_used,
            eff_tag,
        )?;
        Some(sum.snapshot_id)
    } else {
        None
    };

    let new_vfs_root = world_rt.vfs_root_hex(world)?;
    Ok(WorldExecReceipt {
        world: world.to_string(),
        runtime_mode: format!("wasi-p2-sandbox(wasm_v{wasm_ver}, zero-ambient-env)"),
        exit_code,
        stdout: String::from_utf8_lossy(&vm.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&vm.stderr).into_owned(),
        duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
        files_projected,
        files_created,
        files_modified,
        files_deleted,
        new_vfs_root,
        wasm_cache_hit,
        host_sql_ops: vm.host_sql_ops,
        host_ledger_ops: vm.host_ledger_ops,
        host_outbox_ops: vm.host_outbox_ops,
        snapshot_id,
        resumed_from_snapshot,
    })
}
