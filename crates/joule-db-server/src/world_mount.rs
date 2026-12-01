//! Zero-Daemon Loopback `NFSv3` (`RFC 1813` + `MOUNT v3`), `RFC 4918 WebDAV`, & Capability-Scoped
//! `WORLD EXEC` POSIX / `WASI` Overlay Runner for `WorldCommit`.
//!
//! Bridges unmodified host POSIX tools (`cargo`, `rustc`, `python3`, `pytest`, `node`, `rg`,
//! macOS `Finder` / `mount_nfs`, Linux `mount -t nfs` / `gio`) and deterministic `WASI` modules
//! directly onto in-RAM `0.133 ms` Copy-on-Write `WorldCommit` branches — with **zero** `dockerd`,
//! **zero** `rpcbind` root portmapper (`port == mountport`), **zero** `macFUSE`/`FUSE` kernel
//! extensions, and **zero** ambient host environment leakage.

use crate::query::{QueryErrorResponse, QueryExecutor};
use crate::world_commit::{WorldHttpState, WorldRuntime};
use axum::{
    Json, Router,
    body::Body,
    extract::{Path, Query, State},
    http::{HeaderMap, Method, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{any, get, post},
};
use joule_db_branch::agentfs::normalize_vfs_path;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path as FsPath;
use std::sync::{
    Arc, RwLock,
    atomic::{AtomicU64, Ordering},
};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const RPC_CALL: u32 = 0;
const RPC_REPLY: u32 = 1;
const MSG_ACCEPTED: u32 = 0;
const ACCEPT_SUCCESS: u32 = 0;
const ACCEPT_PROG_UNAVAIL: u32 = 1;
const ACCEPT_PROC_UNAVAIL: u32 = 3;

const MOUNT_PROG: u32 = 100005;
const MOUNT_VERS3: u32 = 3;
const NFS_PROG: u32 = 100003;
const NFS_VERS3: u32 = 3;

const NFS3_OK: u32 = 0;
const NFS3ERR_NOENT: u32 = 2;
const NFS3ERR_IO: u32 = 5;
const NFS3ERR_ACCES: u32 = 13;
const NFS3ERR_EXIST: u32 = 17;
const NFS3ERR_NOTDIR: u32 = 20;
const NFS3ERR_ISDIR: u32 = 21;
const NFS3ERR_INVAL: u32 = 22;
const NFS3ERR_NOTEMPTY: u32 = 66;
const NFS3ERR_STALE: u32 = 70;

const NF3REG: u32 = 1;
const NF3DIR: u32 = 2;
const FILE_SYNC: u32 = 2;
const FH_MAGIC: [u8; 8] = *b"JWLDNFS3";

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn world_hash64(world: &str) -> u64 {
    let h = blake3::hash(world.as_bytes());
    let b = h.as_bytes();
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

// ============================================================================
// Minimal Safe XDR Encoder / Decoder (`RFC 4506`)
// ============================================================================

struct XdrReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> XdrReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn u32(&mut self) -> Option<u32> {
        if self.pos + 4 > self.buf.len() {
            return None;
        }
        let v = u32::from_be_bytes([
            self.buf[self.pos],
            self.buf[self.pos + 1],
            self.buf[self.pos + 2],
            self.buf[self.pos + 3],
        ]);
        self.pos += 4;
        Some(v)
    }

    fn u64(&mut self) -> Option<u64> {
        let hi = self.u32()? as u64;
        let lo = self.u32()? as u64;
        Some((hi << 32) | lo)
    }

    fn opaque(&mut self) -> Option<&'a [u8]> {
        let len = self.u32()? as usize;
        let padded = (len + 3) & !3;
        if self.pos.checked_add(padded)? > self.buf.len() {
            return None;
        }
        let out = &self.buf[self.pos..self.pos + len];
        self.pos += padded;
        Some(out)
    }

    fn string(&mut self) -> Option<String> {
        let bytes = self.opaque()?;
        Some(String::from_utf8_lossy(bytes).into_owned())
    }

    fn skip_auth(&mut self) -> Option<()> {
        let _flavor = self.u32()?;
        let _body = self.opaque()?;
        Some(())
    }
}

#[derive(Default)]
struct XdrWriter {
    buf: Vec<u8>,
}

impl XdrWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    fn u64(&mut self, v: u64) {
        self.u32((v >> 32) as u32);
        self.u32(v as u32);
    }

    fn bool(&mut self, b: bool) {
        self.u32(if b { 1 } else { 0 });
    }

    fn opaque(&mut self, data: &[u8]) {
        self.u32(data.len() as u32);
        self.buf.extend_from_slice(data);
        let rem = data.len() & 3;
        if rem != 0 {
            let pad = [0u8; 4];
            self.buf.extend_from_slice(&pad[..4 - rem]);
        }
    }

    fn fixed(&mut self, data: &[u8]) {
        self.buf.extend_from_slice(data);
        let rem = data.len() & 3;
        if rem != 0 {
            let pad = [0u8; 4];
            self.buf.extend_from_slice(&pad[..4 - rem]);
        }
    }

    fn str(&mut self, s: &str) {
        self.opaque(s.as_bytes());
    }
}

// ============================================================================
// Mount Registry, Inode Table & Virtual Directory State
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldMountInfo {
    pub mount_id: String,
    pub protocol: String,
    pub world: String,
    pub endpoint: String,
    pub macos_mount_cmd: String,
    pub linux_mount_cmd: String,
    pub active: bool,
    pub ops_served: u64,
    pub created_at_ms: u64,
}

pub struct WorldMountRegistry {
    next_inode: AtomicU64,
    world_by_hash: RwLock<HashMap<u64, String>>,
    path_to_inode: RwLock<HashMap<(String, String), u64>>,
    inode_to_path: RwLock<HashMap<(u64, u64), String>>,
    explicit_dirs: RwLock<HashMap<String, BTreeSet<String>>>,
    nfs_port: RwLock<Option<u16>>,
    nfs_ops_served: AtomicU64,
    webdav_ops_served: AtomicU64,
    exec_runs: AtomicU64,
    mounted_clients: RwLock<BTreeMap<String, u64>>,
}

impl Default for WorldMountRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl WorldMountRegistry {
    pub fn new() -> Self {
        let reg = Self {
            next_inode: AtomicU64::new(100),
            world_by_hash: RwLock::new(HashMap::new()),
            path_to_inode: RwLock::new(HashMap::new()),
            inode_to_path: RwLock::new(HashMap::new()),
            explicit_dirs: RwLock::new(HashMap::new()),
            nfs_port: RwLock::new(None),
            nfs_ops_served: AtomicU64::new(0),
            webdav_ops_served: AtomicU64::new(0),
            exec_runs: AtomicU64::new(0),
            mounted_clients: RwLock::new(BTreeMap::new()),
        };
        reg.register_world("main");
        reg
    }

    pub fn register_world(&self, world: &str) -> u64 {
        let wh = world_hash64(world);
        if let Ok(mut map) = self.world_by_hash.write() {
            map.insert(wh, world.to_string());
        }
        if let Ok(mut p2i) = self.path_to_inode.write() {
            p2i.insert((world.to_string(), "/".to_string()), 1);
        }
        if let Ok(mut i2p) = self.inode_to_path.write() {
            i2p.insert((wh, 1), "/".to_string());
        }
        wh
    }

    pub fn inode_for(&self, world: &str, norm_path: &str) -> u64 {
        let wh = self.register_world(world);
        if norm_path == "/" {
            return 1;
        }
        let key = (world.to_string(), norm_path.to_string());
        if let Ok(p2i) = self.path_to_inode.read()
            && let Some(&ino) = p2i.get(&key)
        {
            return ino;
        }
        let ino = self.next_inode.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut p2i) = self.path_to_inode.write() {
            let entry = *p2i.entry(key).or_insert(ino);
            if let Ok(mut i2p) = self.inode_to_path.write() {
                i2p.insert((wh, entry), norm_path.to_string());
            }
            return entry;
        }
        ino
    }

    pub fn encode_fh(&self, world: &str, norm_path: &str) -> [u8; 32] {
        let wh = self.register_world(world);
        let ino = self.inode_for(world, norm_path);
        let mut fh = [0u8; 32];
        fh[0..8].copy_from_slice(&FH_MAGIC);
        fh[8..16].copy_from_slice(&wh.to_be_bytes());
        fh[16..24].copy_from_slice(&ino.to_be_bytes());
        fh
    }

    pub fn decode_fh(&self, raw: &[u8]) -> Option<(String, u64, String)> {
        if raw.len() != 32 || raw[0..8] != FH_MAGIC {
            return None;
        }
        let wh = u64::from_be_bytes([
            raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
        ]);
        let ino = u64::from_be_bytes([
            raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
        ]);
        let world = self.world_by_hash.read().ok()?.get(&wh)?.clone();
        let path = if ino == 1 {
            "/".to_string()
        } else {
            self.inode_to_path.read().ok()?.get(&(wh, ino))?.clone()
        };
        Some((world, ino, path))
    }

    pub fn update_inode_path(&self, world: &str, old_path: &str, new_path: &str) {
        let wh = self.register_world(world);
        if let Ok(mut p2i) = self.path_to_inode.write()
            && let Some(ino) = p2i.remove(&(world.to_string(), old_path.to_string()))
        {
            p2i.insert((world.to_string(), new_path.to_string()), ino);
            if let Ok(mut i2p) = self.inode_to_path.write() {
                i2p.insert((wh, ino), new_path.to_string());
            }
        }
    }

    pub fn add_explicit_dir(&self, world: &str, dir_path: &str) {
        if let Ok(mut map) = self.explicit_dirs.write() {
            map.entry(world.to_string())
                .or_default()
                .insert(dir_path.to_string());
        }
    }

    pub fn remove_explicit_dir(&self, world: &str, dir_path: &str) -> bool {
        if let Ok(mut map) = self.explicit_dirs.write()
            && let Some(set) = map.get_mut(world)
        {
            return set.remove(dir_path);
        }
        false
    }

    pub fn has_explicit_dir(&self, world: &str, dir_path: &str) -> bool {
        self.explicit_dirs
            .read()
            .ok()
            .and_then(|m| m.get(world).map(|s| s.contains(dir_path)))
            .unwrap_or(false)
    }

    pub fn explicit_dirs_for(&self, world: &str) -> BTreeSet<String> {
        self.explicit_dirs
            .read()
            .ok()
            .and_then(|m| m.get(world).cloned())
            .unwrap_or_default()
    }

    pub fn active_nfs_port(&self) -> Option<u16> {
        self.nfs_port.read().ok().and_then(|g| *g)
    }

    pub fn virtual_table_mounts(
        &self,
        worlds: &[String],
    ) -> (Vec<String>, Vec<Vec<serde_json::Value>>) {
        let cols = vec![
            "protocol".into(),
            "world".into(),
            "endpoint".into(),
            "mount_cmd".into(),
            "ops_served".into(),
            "active".into(),
        ];
        let mut rows = Vec::new();
        let nfs_p = self.active_nfs_port();
        let nfs_ops = self.nfs_ops_served.load(Ordering::Relaxed);
        let dav_ops = self.webdav_ops_served.load(Ordering::Relaxed);
        let exec_ops = self.exec_runs.load(Ordering::Relaxed);
        for w in worlds {
            if let Some(p) = nfs_p {
                rows.push(vec![
                    serde_json::json!("nfsv3_loopback"),
                    serde_json::json!(w),
                    serde_json::json!(format!("nfs://127.0.0.1:{p}/{w}")),
                    serde_json::json!(format!(
                        "mount_nfs -o nolocks,vers=3,tcp,port={p},mountport={p} 127.0.0.1:/{w} /tmp/jdb_{w}"
                    )),
                    serde_json::json!(nfs_ops as i64),
                    serde_json::json!(true),
                ]);
            }
            rows.push(vec![
                serde_json::json!("webdav_rfc4918"),
                serde_json::json!(w),
                serde_json::json!(format!("/dav/worlds/{w}/")),
                serde_json::json!(format!("open 'http://127.0.0.1:8080/dav/worlds/{w}/'")),
                serde_json::json!(dav_ops as i64),
                serde_json::json!(true),
            ]);
            rows.push(vec![
                serde_json::json!("world_exec_overlay"),
                serde_json::json!(w),
                serde_json::json!(format!("/api/v1/worlds/{w}/exec")),
                serde_json::json!(format!("WORLD EXEC IN '{w}' CMD 'python3 -V'")),
                serde_json::json!(exec_ops as i64),
                serde_json::json!(true),
            ]);
        }
        (cols, rows)
    }
}

// ============================================================================
// Zero-Daemon Loopback `NFSv3` + `MOUNTv3` Server (`RFC 1813` over Single TCP Port)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NfsServerInfo {
    pub port: u16,
    pub bind_addr: String,
    pub macos_mount_template: String,
    pub linux_mount_template: String,
    pub already_running: bool,
}

/// Start (or return the already-running) in-process loopback `NFSv3` + `MOUNTv3` TCP server.
pub async fn ensure_world_nfs_server(
    world_rt: Arc<WorldRuntime>,
    requested_port: u16,
) -> Result<NfsServerInfo, String> {
    if let Some(existing) = world_rt.mount_registry().active_nfs_port()
        && (requested_port == 0 || requested_port == existing)
    {
        return Ok(build_nfs_info(existing, true));
    }

    let bind_target = format!("127.0.0.1:{requested_port}");
    let listener = TcpListener::bind(&bind_target)
        .await
        .map_err(|e| format!("failed to bind loopback NFSv3 listener on {bind_target}: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("failed to read NFSv3 local_addr: {e}"))?
        .port();

    if let Ok(mut slot) = world_rt.mount_registry().nfs_port.write() {
        *slot = Some(port);
    }

    let rt_bg = world_rt.clone();
    tokio::spawn(async move {
        loop {
            let Ok((stream, _peer)) = listener.accept().await else {
                break;
            };
            let _ = stream.set_nodelay(true);
            let rt_conn = rt_bg.clone();
            tokio::spawn(async move {
                let _ = serve_nfs_tcp_conn(stream, rt_conn).await;
            });
        }
    });

    Ok(build_nfs_info(port, false))
}

/// Synchronous wrapper callable from `execute_world_sql` inside or outside a Tokio runtime.
pub fn ensure_world_nfs_server_sync(
    world_rt: Arc<WorldRuntime>,
    requested_port: u16,
) -> Result<NfsServerInfo, QueryErrorResponse> {
    if let Some(existing) = world_rt.mount_registry().active_nfs_port()
        && (requested_port == 0 || requested_port == existing)
    {
        return Ok(build_nfs_info(existing, true));
    }
    let std_listener = std::net::TcpListener::bind(("127.0.0.1", requested_port)).map_err(|e| {
        QueryErrorResponse::execution_error(&format!("NFSv3 loopback bind failed: {e}"))
    })?;
    std_listener
        .set_nonblocking(true)
        .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?;
    let port = std_listener
        .local_addr()
        .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))?
        .port();

    if let Ok(mut slot) = world_rt.mount_registry().nfs_port.write() {
        *slot = Some(port);
    }

    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        let rt_bg = world_rt;
        handle.spawn(async move {
            let Ok(listener) = TcpListener::from_std(std_listener) else {
                return;
            };
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let _ = stream.set_nodelay(true);
                let rt_conn = rt_bg.clone();
                tokio::spawn(async move {
                    let _ = serve_nfs_tcp_conn(stream, rt_conn).await;
                });
            }
        });
    } else {
        std::thread::spawn(move || {
            let Ok(rt) = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            else {
                return;
            };
            rt.block_on(async move {
                let Ok(listener) = TcpListener::from_std(std_listener) else {
                    return;
                };
                loop {
                    let Ok((stream, _)) = listener.accept().await else {
                        break;
                    };
                    let _ = stream.set_nodelay(true);
                    let rt_conn = world_rt.clone();
                    tokio::task::spawn_local(async move {
                        let _ = serve_nfs_tcp_conn(stream, rt_conn).await;
                    });
                }
            });
        });
    }

    Ok(build_nfs_info(port, false))
}

fn build_nfs_info(port: u16, already_running: bool) -> NfsServerInfo {
    NfsServerInfo {
        port,
        bind_addr: format!("127.0.0.1:{port}"),
        macos_mount_template: format!(
            "mkdir -p /tmp/jdb_world && mount_nfs -o nolocks,vers=3,tcp,port={port},mountport={port} 127.0.0.1:/<world> /tmp/jdb_world"
        ),
        linux_mount_template: format!(
            "mkdir -p /tmp/jdb_world && sudo mount -t nfs -o nolock,vers=3,tcp,port={port},mountport={port} 127.0.0.1:/<world> /tmp/jdb_world"
        ),
        already_running,
    }
}

async fn serve_nfs_tcp_conn(
    mut stream: TcpStream,
    world_rt: Arc<WorldRuntime>,
) -> std::io::Result<()> {
    let mut msg_buf = Vec::with_capacity(65_536);
    loop {
        msg_buf.clear();
        loop {
            let mut rm = [0u8; 4];
            if let Err(e) = stream.read_exact(&mut rm).await {
                if msg_buf.is_empty() && e.kind() == std::io::ErrorKind::UnexpectedEof {
                    return Ok(());
                }
                return Err(e);
            }
            let header = u32::from_be_bytes(rm);
            let last_frag = (header & 0x8000_0000) != 0;
            let frag_len = (header & 0x7FFF_FFFF) as usize;
            if frag_len > 16 * 1024 * 1024 {
                return Ok(());
            }
            let cur = msg_buf.len();
            msg_buf.resize(cur + frag_len, 0);
            stream.read_exact(&mut msg_buf[cur..]).await?;
            if last_frag {
                break;
            }
        }

        let reply = handle_rpc_record(&msg_buf, &world_rt);
        let rec_hdr = 0x8000_0000u32 | (reply.len() as u32);
        let mut frame = Vec::with_capacity(4 + reply.len());
        frame.extend_from_slice(&rec_hdr.to_be_bytes());
        frame.extend_from_slice(&reply);
        stream.write_all(&frame).await?;
    }
}

fn rpc_reply_header(xid: u32, accept_stat: u32) -> XdrWriter {
    let mut w = XdrWriter::with_capacity(256);
    w.u32(xid);
    w.u32(RPC_REPLY);
    w.u32(MSG_ACCEPTED);
    w.u32(0); // AUTH_NONE
    w.opaque(&[]);
    w.u32(accept_stat);
    w
}

fn handle_rpc_record(pkt: &[u8], world_rt: &WorldRuntime) -> Vec<u8> {
    let mut r = XdrReader::new(pkt);
    let Some(xid) = r.u32() else {
        return Vec::new();
    };
    let Some(mtype) = r.u32() else {
        return Vec::new();
    };
    if mtype != RPC_CALL {
        return rpc_reply_header(xid, ACCEPT_PROC_UNAVAIL).buf;
    }
    let Some(_rpcvers) = r.u32() else {
        return rpc_reply_header(xid, ACCEPT_PROC_UNAVAIL).buf;
    };
    let Some(prog) = r.u32() else {
        return rpc_reply_header(xid, ACCEPT_PROG_UNAVAIL).buf;
    };
    let Some(vers) = r.u32() else {
        return rpc_reply_header(xid, ACCEPT_PROG_UNAVAIL).buf;
    };
    let Some(proc_num) = r.u32() else {
        return rpc_reply_header(xid, ACCEPT_PROC_UNAVAIL).buf;
    };
    if r.skip_auth().is_none() || r.skip_auth().is_none() {
        return rpc_reply_header(xid, ACCEPT_PROC_UNAVAIL).buf;
    }

    world_rt
        .mount_registry()
        .nfs_ops_served
        .fetch_add(1, Ordering::Relaxed);

    if prog == MOUNT_PROG && vers == MOUNT_VERS3 {
        return handle_mount_v3(xid, proc_num, &mut r, world_rt);
    }
    if prog == NFS_PROG && vers == NFS_VERS3 {
        return handle_nfs_v3(xid, proc_num, &mut r, world_rt);
    }
    rpc_reply_header(xid, ACCEPT_PROG_UNAVAIL).buf
}

fn handle_mount_v3(
    xid: u32,
    proc_num: u32,
    r: &mut XdrReader<'_>,
    world_rt: &WorldRuntime,
) -> Vec<u8> {
    match proc_num {
        0 => rpc_reply_header(xid, ACCEPT_SUCCESS).buf, // NULL
        1 => {
            // MOUNTPROC3_MNT
            let mut w = rpc_reply_header(xid, ACCEPT_SUCCESS);
            let Some(raw_dir) = r.string() else {
                w.u32(NFS3ERR_INVAL);
                return w.buf;
            };
            let trimmed = raw_dir.trim().trim_matches('/');
            let world = if trimmed.is_empty() { "main" } else { trimmed };
            if !world_rt.has_world(world) {
                w.u32(NFS3ERR_NOENT);
                return w.buf;
            }
            let fh = world_rt.mount_registry().encode_fh(world, "/");
            if let Ok(mut mc) = world_rt.mount_registry().mounted_clients.write() {
                *mc.entry(world.to_string()).or_insert(0) += 1;
            }
            w.u32(NFS3_OK);
            w.opaque(&fh);
            w.u32(1); // 1 auth flavor
            w.u32(0); // AUTH_NONE
            w.buf
        }
        2 => {
            // DUMP -> empty list
            let mut w = rpc_reply_header(xid, ACCEPT_SUCCESS);
            w.bool(false);
            w.buf
        }
        3 | 4 => {
            // UMNT / UMNTALL
            if proc_num == 3
                && let Some(raw_dir) = r.string()
            {
                let wname = raw_dir.trim().trim_matches('/');
                if let Ok(mut mc) = world_rt.mount_registry().mounted_clients.write() {
                    mc.remove(if wname.is_empty() { "main" } else { wname });
                }
            }
            rpc_reply_header(xid, ACCEPT_SUCCESS).buf
        }
        5 => {
            // EXPORT
            let mut w = rpc_reply_header(xid, ACCEPT_SUCCESS);
            for world in world_rt.list_active_worlds() {
                w.bool(true);
                w.str(&format!("/{world}"));
                w.bool(false); // groups =everyone
            }
            w.bool(false);
            w.buf
        }
        _ => rpc_reply_header(xid, ACCEPT_PROC_UNAVAIL).buf,
    }
}

#[derive(Clone)]
struct VfsNodeAttr {
    is_dir: bool,
    size: u64,
    fileid: u64,
    fsid: u64,
    mtime_ms: u64,
}

fn write_fattr3(w: &mut XdrWriter, a: &VfsNodeAttr) {
    w.u32(if a.is_dir { NF3DIR } else { NF3REG });
    w.u32(if a.is_dir { 0o0755 } else { 0o0644 });
    w.u32(if a.is_dir { 2 } else { 1 }); // nlink
    w.u32(501); // uid
    w.u32(20); // gid
    w.u64(a.size);
    w.u64((a.size + 4095) & !4095);
    w.u32(0); // specdata1
    w.u32(0); // specdata2
    w.u64(a.fsid);
    w.u64(a.fileid);
    let secs = (a.mtime_ms / 1000) as u32;
    let nsecs = ((a.mtime_ms % 1000) * 1_000_000) as u32;
    for _ in 0..3 {
        w.u32(secs);
        w.u32(nsecs);
    }
}

fn write_post_op_attr(w: &mut XdrWriter, attr: Option<&VfsNodeAttr>) {
    match attr {
        Some(a) => {
            w.bool(true);
            write_fattr3(w, a);
        }
        None => w.bool(false),
    }
}

fn write_wcc_data(w: &mut XdrWriter, after: Option<&VfsNodeAttr>) {
    w.bool(false); // pre_op_attr
    write_post_op_attr(w, after);
}

fn stat_world_node(world_rt: &WorldRuntime, world: &str, norm_path: &str) -> Option<VfsNodeAttr> {
    let fsid = world_hash64(world);
    let fileid = world_rt.mount_registry().inode_for(world, norm_path);
    if norm_path == "/" || world_rt.mount_registry().has_explicit_dir(world, norm_path) {
        return Some(VfsNodeAttr {
            is_dir: true,
            size: 4096,
            fileid,
            fsid,
            mtime_ms: now_ms(),
        });
    }
    if world_rt.lore().is_path_in_view(world, norm_path)
        && let Some((logical_size, mtime_ms)) = world_rt.stat_effective_file(world, norm_path)
    {
        return Some(VfsNodeAttr {
            is_dir: false,
            size: logical_size,
            fileid,
            fsid,
            mtime_ms,
        });
    }
    // Check if `norm_path` is an implicit parent directory of any effective VFS/Lore/Link/Layer file or explicit subdir
    let prefix = format!("{norm_path}/");
    if world_rt
        .list_effective_paths(world, true)
        .iter()
        .any(|p| p.starts_with(&prefix))
    {
        return Some(VfsNodeAttr {
            is_dir: true,
            size: 4096,
            fileid,
            fsid,
            mtime_ms: now_ms(),
        });
    }
    if world_rt
        .mount_registry()
        .explicit_dirs_for(world)
        .iter()
        .any(|d| d.starts_with(&prefix))
    {
        return Some(VfsNodeAttr {
            is_dir: true,
            size: 4096,
            fileid,
            fsid,
            mtime_ms: now_ms(),
        });
    }
    None
}

fn join_vfs_child(dir_path: &str, name: &str) -> Result<String, u32> {
    if name.is_empty() || name.contains('/') || name == "." || name == ".." {
        return Err(NFS3ERR_INVAL);
    }
    let joined = if dir_path == "/" {
        format!("/{name}")
    } else {
        format!("{dir_path}/{name}")
    };
    normalize_vfs_path(&joined).map_err(|_| NFS3ERR_INVAL)
}

fn check_nfs_cap(world_rt: &WorldRuntime, world: &str, path: &str) -> Result<String, u32> {
    // Allow traversing ancestor directories (e.g. `/` when `/src` is allowed) so `LOOKUP` can reach `/src`!
    let norm = normalize_vfs_path(path).map_err(|_| NFS3ERR_INVAL)?;
    if world_rt.check_vfs_capability(world, &norm).is_ok() {
        return Ok(norm);
    }
    if let Some(pol) = world_rt.capability_policy(world) {
        let is_ancestor_of_allowed = pol.allowed_vfs_prefixes.iter().any(|raw_p| {
            normalize_vfs_path(raw_p).is_ok_and(|p| {
                norm == "/"
                    || p.strip_prefix(&norm)
                        .is_some_and(|rest| rest.starts_with('/'))
            })
        });
        if is_ancestor_of_allowed
            && stat_world_node(world_rt, world, &norm).is_some_and(|a| a.is_dir)
        {
            return Ok(norm);
        }
    }
    Err(NFS3ERR_ACCES)
}

fn list_direct_children(
    world_rt: &WorldRuntime,
    world: &str,
    dir_path: &str,
) -> Vec<(String, String)> {
    let mut children: BTreeMap<String, String> = BTreeMap::new();
    let prefix = if dir_path == "/" {
        "/".to_string()
    } else {
        format!("{dir_path}/")
    };

    for epath in world_rt.list_effective_paths(world, true) {
        if let Some(rest) = epath.strip_prefix(&prefix)
            && !rest.is_empty()
        {
            let name = rest.split('/').next().unwrap_or("");
            if !name.is_empty() {
                let full = if dir_path == "/" {
                    format!("/{name}")
                } else {
                    format!("{dir_path}/{name}")
                };
                if check_nfs_cap(world_rt, world, &full).is_ok() {
                    children.entry(name.to_string()).or_insert(full);
                }
            }
        }
    }

    for d in world_rt.mount_registry().explicit_dirs_for(world) {
        if let Some(rest) = d.strip_prefix(&prefix)
            && !rest.is_empty()
        {
            let name = rest.split('/').next().unwrap_or("");
            if !name.is_empty() {
                let full = if dir_path == "/" {
                    format!("/{name}")
                } else {
                    format!("{dir_path}/{name}")
                };
                if check_nfs_cap(world_rt, world, &full).is_ok() {
                    children.entry(name.to_string()).or_insert(full);
                }
            }
        }
    }

    children.into_iter().collect()
}

fn handle_nfs_v3(
    xid: u32,
    proc_num: u32,
    r: &mut XdrReader<'_>,
    world_rt: &WorldRuntime,
) -> Vec<u8> {
    let mut w = rpc_reply_header(xid, ACCEPT_SUCCESS);
    match proc_num {
        0 => w.buf, // NULL
        1 => {
            // GETATTR
            let Some(fh) = r.opaque() else {
                w.u32(NFS3ERR_INVAL);
                return w.buf;
            };
            let Some((world, _, path)) = world_rt.mount_registry().decode_fh(fh) else {
                w.u32(NFS3ERR_STALE);
                return w.buf;
            };
            if let Err(code) = check_nfs_cap(world_rt, &world, &path) {
                w.u32(code);
                return w.buf;
            }
            match stat_world_node(world_rt, &world, &path) {
                Some(attr) => {
                    w.u32(NFS3_OK);
                    write_fattr3(&mut w, &attr);
                }
                None => w.u32(NFS3ERR_NOENT),
            }
            w.buf
        }
        2 => {
            // SETATTR (`sattr3`: mode, uid, gid, size, atime, mtime)
            let Some(fh) = r.opaque() else {
                w.u32(NFS3ERR_INVAL);
                return w.buf;
            };
            let Some((world, _, path)) = world_rt.mount_registry().decode_fh(fh) else {
                w.u32(NFS3ERR_STALE);
                w.bool(false);
                w.bool(false);
                return w.buf;
            };
            // Parse sattr3 optional fields to detect size truncation
            if let Some(set_mode) = r.u32()
                && set_mode != 0
            {
                let _ = r.u32();
            }
            if let Some(set_uid) = r.u32()
                && set_uid != 0
            {
                let _ = r.u32();
            }
            if let Some(set_gid) = r.u32()
                && set_gid != 0
            {
                let _ = r.u32();
            }
            let mut new_size_opt = None;
            if let Some(set_size) = r.u32()
                && set_size != 0
            {
                new_size_opt = r.u64();
            }
            if let Some(ns) = new_size_opt {
                if world_rt.check_vfs_capability(&world, &path).is_err() {
                    w.u32(NFS3ERR_ACCES);
                    write_wcc_data(&mut w, None);
                    return w.buf;
                }
                let mut cur = world_rt
                    .read_vfs_bytes(&world, &path)
                    .ok()
                    .flatten()
                    .unwrap_or_default();
                cur.resize(ns as usize, 0);
                if world_rt
                    .write_vfs_bytes(&world, &path, &cur, "nfsv3")
                    .is_err()
                {
                    w.u32(NFS3ERR_ACCES);
                    write_wcc_data(&mut w, None);
                    return w.buf;
                }
            }
            let after = stat_world_node(world_rt, &world, &path);
            w.u32(NFS3_OK);
            write_wcc_data(&mut w, after.as_ref());
            w.buf
        }
        3 => {
            // LOOKUP
            let Some(dir_fh) = r.opaque() else {
                w.u32(NFS3ERR_INVAL);
                return w.buf;
            };
            let Some(name) = r.string() else {
                w.u32(NFS3ERR_INVAL);
                return w.buf;
            };
            let Some((world, _, dir_path)) = world_rt.mount_registry().decode_fh(dir_fh) else {
                w.u32(NFS3ERR_STALE);
                w.bool(false);
                return w.buf;
            };
            let dir_attr = stat_world_node(world_rt, &world, &dir_path);
            let child_path = if name == "." {
                dir_path.clone()
            } else if name == ".." {
                FsPath::new(&dir_path)
                    .parent()
                    .and_then(|p| p.to_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("/")
                    .to_string()
            } else {
                match join_vfs_child(&dir_path, &name) {
                    Ok(p) => p,
                    Err(code) => {
                        w.u32(code);
                        write_post_op_attr(&mut w, dir_attr.as_ref());
                        return w.buf;
                    }
                }
            };
            if let Err(code) = check_nfs_cap(world_rt, &world, &child_path) {
                w.u32(code);
                write_post_op_attr(&mut w, dir_attr.as_ref());
                return w.buf;
            }
            match stat_world_node(world_rt, &world, &child_path) {
                Some(cattr) => {
                    let cfh = world_rt.mount_registry().encode_fh(&world, &child_path);
                    w.u32(NFS3_OK);
                    w.opaque(&cfh);
                    write_post_op_attr(&mut w, Some(&cattr));
                    write_post_op_attr(&mut w, dir_attr.as_ref());
                }
                None => {
                    w.u32(NFS3ERR_NOENT);
                    write_post_op_attr(&mut w, dir_attr.as_ref());
                }
            }
            w.buf
        }
        4 => {
            // ACCESS
            let Some(fh) = r.opaque() else {
                w.u32(NFS3ERR_INVAL);
                return w.buf;
            };
            let req_access = r.u32().unwrap_or(0x3F);
            let Some((world, _, path)) = world_rt.mount_registry().decode_fh(fh) else {
                w.u32(NFS3ERR_STALE);
                w.bool(false);
                return w.buf;
            };
            let attr = stat_world_node(world_rt, &world, &path);
            if check_nfs_cap(world_rt, &world, &path).is_err() {
                w.u32(NFS3ERR_ACCES);
                write_post_op_attr(&mut w, None);
                return w.buf;
            }
            // If only ancestor traversal is allowed, grant READ/LOOKUP (`0x03`) only
            let granted = if world_rt.check_vfs_capability(&world, &path).is_ok() {
                req_access
            } else {
                req_access & 0x03
            };
            w.u32(NFS3_OK);
            write_post_op_attr(&mut w, attr.as_ref());
            w.u32(granted);
            w.buf
        }
        6 => {
            // READ ($O(\log N)$ sparse fragment range read — never materializes untouched MB/GB or zero holes!)
            let Some(fh) = r.opaque() else {
                w.u32(NFS3ERR_INVAL);
                return w.buf;
            };
            let offset = r.u64().unwrap_or(0);
            let count = r.u32().unwrap_or(65536) as usize;
            let Some((world, _, path)) = world_rt.mount_registry().decode_fh(fh) else {
                w.u32(NFS3ERR_STALE);
                w.bool(false);
                return w.buf;
            };
            if world_rt.check_vfs_capability(&world, &path).is_err() {
                w.u32(NFS3ERR_ACCES);
                w.bool(false);
                return w.buf;
            }
            match world_rt.read_effective_range(&world, &path, offset, count) {
                Ok(Some((slice, total_size))) => {
                    let attr = stat_world_node(world_rt, &world, &path);
                    let eof = offset.saturating_add(slice.len() as u64) >= total_size;
                    w.u32(NFS3_OK);
                    write_post_op_attr(&mut w, attr.as_ref());
                    w.u32(slice.len() as u32);
                    w.bool(eof);
                    w.opaque(&slice);
                }
                Ok(None) => {
                    let code = if stat_world_node(world_rt, &world, &path).is_some_and(|a| a.is_dir)
                    {
                        NFS3ERR_ISDIR
                    } else {
                        NFS3ERR_NOENT
                    };
                    w.u32(code);
                    w.bool(false);
                }
                Err(_) => {
                    w.u32(NFS3ERR_ACCES);
                    w.bool(false);
                }
            }
            w.buf
        }
        7 => {
            // WRITE
            let Some(fh) = r.opaque() else {
                w.u32(NFS3ERR_INVAL);
                return w.buf;
            };
            let offset = r.u64().unwrap_or(0) as usize;
            let _count = r.u32().unwrap_or(0);
            let _stable = r.u32().unwrap_or(FILE_SYNC);
            let Some(data) = r.opaque() else {
                w.u32(NFS3ERR_INVAL);
                w.bool(false);
                w.bool(false);
                return w.buf;
            };
            let Some((world, _, path)) = world_rt.mount_registry().decode_fh(fh) else {
                w.u32(NFS3ERR_STALE);
                w.bool(false);
                w.bool(false);
                return w.buf;
            };
            if world_rt.check_vfs_capability(&world, &path).is_err() {
                w.u32(NFS3ERR_ACCES);
                write_wcc_data(&mut w, None);
                return w.buf;
            }
            let mut cur = world_rt
                .read_vfs_bytes(&world, &path)
                .ok()
                .flatten()
                .unwrap_or_default();
            let end = offset.saturating_add(data.len());
            if cur.len() < end {
                cur.resize(end, 0);
            }
            cur[offset..end].copy_from_slice(data);
            match world_rt.write_vfs_bytes(&world, &path, &cur, "nfsv3") {
                Ok(_) => {
                    let after = stat_world_node(world_rt, &world, &path);
                    w.u32(NFS3_OK);
                    write_wcc_data(&mut w, after.as_ref());
                    w.u32(data.len() as u32);
                    w.u32(FILE_SYNC);
                    w.fixed(&[0x4A, 0x44, 0x42, 0x33, 0, 0, 0, 1]); // writeverf3
                }
                Err(_) => {
                    w.u32(NFS3ERR_ACCES);
                    write_wcc_data(&mut w, None);
                }
            }
            w.buf
        }
        8 => {
            // CREATE
            let Some(dir_fh) = r.opaque() else {
                w.u32(NFS3ERR_INVAL);
                return w.buf;
            };
            let Some(name) = r.string() else {
                w.u32(NFS3ERR_INVAL);
                return w.buf;
            };
            let create_mode = r.u32().unwrap_or(0);
            let Some((world, _, dir_path)) = world_rt.mount_registry().decode_fh(dir_fh) else {
                w.u32(NFS3ERR_STALE);
                write_wcc_data(&mut w, None);
                return w.buf;
            };
            let Ok(child_path) = join_vfs_child(&dir_path, &name) else {
                w.u32(NFS3ERR_INVAL);
                write_wcc_data(&mut w, None);
                return w.buf;
            };
            if world_rt.check_vfs_capability(&world, &child_path).is_err() {
                w.u32(NFS3ERR_ACCES);
                write_wcc_data(&mut w, None);
                return w.buf;
            }
            if create_mode == 1
                && world_rt
                    .agentfs()
                    .stat_file(&world, &child_path)
                    .ok()
                    .flatten()
                    .is_some()
            {
                w.u32(NFS3ERR_EXIST);
                write_wcc_data(
                    &mut w,
                    stat_world_node(world_rt, &world, &dir_path).as_ref(),
                );
                return w.buf;
            }
            match world_rt.write_vfs_bytes(&world, &child_path, &[], "nfsv3") {
                Ok(_) => {
                    let cfh = world_rt.mount_registry().encode_fh(&world, &child_path);
                    let cattr = stat_world_node(world_rt, &world, &child_path);
                    let dattr = stat_world_node(world_rt, &world, &dir_path);
                    w.u32(NFS3_OK);
                    w.bool(true);
                    w.opaque(&cfh);
                    write_post_op_attr(&mut w, cattr.as_ref());
                    write_wcc_data(&mut w, dattr.as_ref());
                }
                Err(_) => {
                    w.u32(NFS3ERR_ACCES);
                    write_wcc_data(&mut w, None);
                }
            }
            w.buf
        }
        9 => {
            // MKDIR
            let Some(dir_fh) = r.opaque() else {
                w.u32(NFS3ERR_INVAL);
                return w.buf;
            };
            let Some(name) = r.string() else {
                w.u32(NFS3ERR_INVAL);
                return w.buf;
            };
            let Some((world, _, dir_path)) = world_rt.mount_registry().decode_fh(dir_fh) else {
                w.u32(NFS3ERR_STALE);
                write_wcc_data(&mut w, None);
                return w.buf;
            };
            let Ok(child_path) = join_vfs_child(&dir_path, &name) else {
                w.u32(NFS3ERR_INVAL);
                write_wcc_data(&mut w, None);
                return w.buf;
            };
            if world_rt.check_vfs_capability(&world, &child_path).is_err() {
                w.u32(NFS3ERR_ACCES);
                write_wcc_data(&mut w, None);
                return w.buf;
            }
            world_rt
                .mount_registry()
                .add_explicit_dir(&world, &child_path);
            let cfh = world_rt.mount_registry().encode_fh(&world, &child_path);
            let cattr = stat_world_node(world_rt, &world, &child_path);
            let dattr = stat_world_node(world_rt, &world, &dir_path);
            w.u32(NFS3_OK);
            w.bool(true);
            w.opaque(&cfh);
            write_post_op_attr(&mut w, cattr.as_ref());
            write_wcc_data(&mut w, dattr.as_ref());
            w.buf
        }
        12 => {
            // REMOVE
            let Some(dir_fh) = r.opaque() else {
                w.u32(NFS3ERR_INVAL);
                return w.buf;
            };
            let Some(name) = r.string() else {
                w.u32(NFS3ERR_INVAL);
                return w.buf;
            };
            let Some((world, _, dir_path)) = world_rt.mount_registry().decode_fh(dir_fh) else {
                w.u32(NFS3ERR_STALE);
                write_wcc_data(&mut w, None);
                return w.buf;
            };
            let Ok(child_path) = join_vfs_child(&dir_path, &name) else {
                w.u32(NFS3ERR_INVAL);
                write_wcc_data(&mut w, None);
                return w.buf;
            };
            match world_rt.delete_vfs_file(&world, &child_path) {
                Ok(true) => {
                    let dattr = stat_world_node(world_rt, &world, &dir_path);
                    w.u32(NFS3_OK);
                    write_wcc_data(&mut w, dattr.as_ref());
                }
                Ok(false) => {
                    w.u32(NFS3ERR_NOENT);
                    write_wcc_data(
                        &mut w,
                        stat_world_node(world_rt, &world, &dir_path).as_ref(),
                    );
                }
                Err(_) => {
                    w.u32(NFS3ERR_ACCES);
                    write_wcc_data(&mut w, None);
                }
            }
            w.buf
        }
        13 => {
            // RMDIR
            let Some(dir_fh) = r.opaque() else {
                w.u32(NFS3ERR_INVAL);
                return w.buf;
            };
            let Some(name) = r.string() else {
                w.u32(NFS3ERR_INVAL);
                return w.buf;
            };
            let Some((world, _, dir_path)) = world_rt.mount_registry().decode_fh(dir_fh) else {
                w.u32(NFS3ERR_STALE);
                write_wcc_data(&mut w, None);
                return w.buf;
            };
            let Ok(child_path) = join_vfs_child(&dir_path, &name) else {
                w.u32(NFS3ERR_INVAL);
                write_wcc_data(&mut w, None);
                return w.buf;
            };
            if world_rt.check_vfs_capability(&world, &child_path).is_err() {
                w.u32(NFS3ERR_ACCES);
                write_wcc_data(&mut w, None);
                return w.buf;
            }
            if !list_direct_children(world_rt, &world, &child_path).is_empty() {
                w.u32(NFS3ERR_NOTEMPTY);
                write_wcc_data(
                    &mut w,
                    stat_world_node(world_rt, &world, &dir_path).as_ref(),
                );
                return w.buf;
            }
            let _ = world_rt
                .mount_registry()
                .remove_explicit_dir(&world, &child_path);
            w.u32(NFS3_OK);
            write_wcc_data(
                &mut w,
                stat_world_node(world_rt, &world, &dir_path).as_ref(),
            );
            w.buf
        }
        14 => {
            // RENAME
            let (Some(from_fh), Some(from_name), Some(to_fh), Some(to_name)) =
                (r.opaque(), r.string(), r.opaque(), r.string())
            else {
                w.u32(NFS3ERR_INVAL);
                return w.buf;
            };
            let (Some((w1, _, d1)), Some((w2, _, d2))) = (
                world_rt.mount_registry().decode_fh(from_fh),
                world_rt.mount_registry().decode_fh(to_fh),
            ) else {
                w.u32(NFS3ERR_STALE);
                write_wcc_data(&mut w, None);
                write_wcc_data(&mut w, None);
                return w.buf;
            };
            if w1 != w2 {
                w.u32(NFS3ERR_INVAL);
                write_wcc_data(&mut w, None);
                write_wcc_data(&mut w, None);
                return w.buf;
            }
            let (Ok(src), Ok(dst)) = (
                join_vfs_child(&d1, &from_name),
                join_vfs_child(&d2, &to_name),
            ) else {
                w.u32(NFS3ERR_INVAL);
                write_wcc_data(&mut w, None);
                write_wcc_data(&mut w, None);
                return w.buf;
            };
            if world_rt.check_vfs_capability(&w1, &src).is_err()
                || world_rt.check_vfs_capability(&w1, &dst).is_err()
            {
                w.u32(NFS3ERR_ACCES);
                write_wcc_data(&mut w, None);
                write_wcc_data(&mut w, None);
                return w.buf;
            }
            match world_rt.read_vfs_bytes(&w1, &src) {
                Ok(Some(bytes)) => {
                    if world_rt.write_vfs_bytes(&w1, &dst, &bytes, "nfsv3").is_ok() {
                        let _ = world_rt.delete_vfs_file(&w1, &src);
                        world_rt.mount_registry().update_inode_path(&w1, &src, &dst);
                        w.u32(NFS3_OK);
                        write_wcc_data(&mut w, stat_world_node(world_rt, &w1, &d1).as_ref());
                        write_wcc_data(&mut w, stat_world_node(world_rt, &w1, &d2).as_ref());
                    } else {
                        w.u32(NFS3ERR_IO);
                        write_wcc_data(&mut w, None);
                        write_wcc_data(&mut w, None);
                    }
                }
                _ => {
                    w.u32(NFS3ERR_NOENT);
                    write_wcc_data(&mut w, None);
                    write_wcc_data(&mut w, None);
                }
            }
            w.buf
        }
        16 | 17 => {
            // READDIR (16) & READDIRPLUS (17)
            let is_plus = proc_num == 17;
            let Some(dir_fh) = r.opaque() else {
                w.u32(NFS3ERR_INVAL);
                return w.buf;
            };
            let cookie = r.u64().unwrap_or(0) as usize;
            let _cookieverf = r.u64();
            let _dircount = r.u32();
            if is_plus {
                let _maxcount = r.u32();
            }
            let Some((world, _, dir_path)) = world_rt.mount_registry().decode_fh(dir_fh) else {
                w.u32(NFS3ERR_STALE);
                w.bool(false);
                return w.buf;
            };
            if let Err(code) = check_nfs_cap(world_rt, &world, &dir_path) {
                w.u32(code);
                w.bool(false);
                return w.buf;
            }
            let Some(dattr) = stat_world_node(world_rt, &world, &dir_path) else {
                w.u32(NFS3ERR_NOENT);
                w.bool(false);
                return w.buf;
            };
            if !dattr.is_dir {
                w.u32(NFS3ERR_NOTDIR);
                write_post_op_attr(&mut w, Some(&dattr));
                return w.buf;
            }

            let parent_path = FsPath::new(&dir_path)
                .parent()
                .and_then(|p| p.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("/")
                .to_string();
            let mut entries = vec![
                (".".to_string(), dir_path.clone()),
                ("..".to_string(), parent_path),
            ];
            entries.extend(list_direct_children(world_rt, &world, &dir_path));

            w.u32(NFS3_OK);
            write_post_op_attr(&mut w, Some(&dattr));
            w.fixed(&[0u8; 8]); // cookieverf3
            for (idx, (ename, epath)) in entries.iter().enumerate() {
                let entry_cookie = idx + 1;
                if entry_cookie <= cookie {
                    continue;
                }
                let ino = world_rt.mount_registry().inode_for(&world, epath);
                w.bool(true); // next entry present
                w.u64(ino);
                w.str(ename);
                w.u64(entry_cookie as u64);
                if is_plus {
                    let cattr = stat_world_node(world_rt, &world, epath);
                    write_post_op_attr(&mut w, cattr.as_ref());
                    let cfh = world_rt.mount_registry().encode_fh(&world, epath);
                    w.bool(true);
                    w.opaque(&cfh);
                }
            }
            w.bool(false); // end of entries
            w.bool(true); // eof = true
            w.buf
        }
        18 => {
            // FSSTAT
            let Some(fh) = r.opaque() else {
                w.u32(NFS3ERR_INVAL);
                return w.buf;
            };
            let Some((world, _, path)) = world_rt.mount_registry().decode_fh(fh) else {
                w.u32(NFS3ERR_STALE);
                w.bool(false);
                return w.buf;
            };
            let attr = stat_world_node(world_rt, &world, &path);
            w.u32(NFS3_OK);
            write_post_op_attr(&mut w, attr.as_ref());
            let total: u64 = 64 * 1024 * 1024 * 1024;
            w.u64(total); // tbytes
            w.u64(total); // fbytes
            w.u64(total); // abytes
            w.u64(1_000_000); // tfiles
            w.u64(999_000); // ffiles
            w.u64(999_000); // afiles
            w.u32(0); // invarsec
            w.buf
        }
        19 => {
            // FSINFO
            let Some(fh) = r.opaque() else {
                w.u32(NFS3ERR_INVAL);
                return w.buf;
            };
            let Some((world, _, path)) = world_rt.mount_registry().decode_fh(fh) else {
                w.u32(NFS3ERR_STALE);
                w.bool(false);
                return w.buf;
            };
            let attr = stat_world_node(world_rt, &world, &path);
            w.u32(NFS3_OK);
            write_post_op_attr(&mut w, attr.as_ref());
            w.u32(65536); // rtmax
            w.u32(65536); // rtpref
            w.u32(4096); // rtmult
            w.u32(65536); // wtmax
            w.u32(65536); // wtpref
            w.u32(4096); // wtmult
            w.u32(8192); // dtpref
            w.u64(16 * 1024 * 1024 * 1024); // maxfilesize
            w.u32(0); // time_delta.seconds
            w.u32(1_000_000); // time_delta.nseconds
            w.u32(0x0008 | 0x0010); // FSF3_HOMOGENEOUS | FSF3_CANSETTIME
            w.buf
        }
        20 => {
            // PATHCONF
            let Some(fh) = r.opaque() else {
                w.u32(NFS3ERR_INVAL);
                return w.buf;
            };
            let Some((world, _, path)) = world_rt.mount_registry().decode_fh(fh) else {
                w.u32(NFS3ERR_STALE);
                w.bool(false);
                return w.buf;
            };
            let attr = stat_world_node(world_rt, &world, &path);
            w.u32(NFS3_OK);
            write_post_op_attr(&mut w, attr.as_ref());
            w.u32(1); // linkmax
            w.u32(255); // name_max
            w.bool(true); // no_trunc
            w.bool(false); // chown_restricted
            w.bool(false); // case_insensitive
            w.bool(true); // case_preserving
            w.buf
        }
        21 => {
            // COMMIT
            let Some(fh) = r.opaque() else {
                w.u32(NFS3ERR_INVAL);
                return w.buf;
            };
            let Some((world, _, path)) = world_rt.mount_registry().decode_fh(fh) else {
                w.u32(NFS3ERR_STALE);
                write_wcc_data(&mut w, None);
                return w.buf;
            };
            let after = stat_world_node(world_rt, &world, &path);
            w.u32(NFS3_OK);
            write_wcc_data(&mut w, after.as_ref());
            w.fixed(&[0x4A, 0x44, 0x42, 0x33, 0, 0, 0, 1]);
            w.buf
        }
        _ => rpc_reply_header(xid, ACCEPT_PROC_UNAVAIL).buf,
    }
}

// ============================================================================
// Built-in Unprivileged `NFSv3` + `MOUNTv3` TCP Wire Client (`WorldNfsClient`)
// ============================================================================

/// Authentic ONC-RPC v2 + XDR TCP client exercising `MOUNTv3` and `NFSv3` (`RFC 1813`) over loopback.
pub struct WorldNfsClient {
    stream: TcpStream,
    next_xid: u32,
}

impl WorldNfsClient {
    pub async fn connect(port: u16) -> Result<Self, String> {
        let stream = TcpStream::connect(("127.0.0.1", port))
            .await
            .map_err(|e| format!("NFSv3 client connect failed: {e}"))?;
        let _ = stream.set_nodelay(true);
        Ok(Self {
            stream,
            next_xid: 1,
        })
    }

    async fn rpc_call(
        &mut self,
        prog: u32,
        vers: u32,
        proc_num: u32,
        args: &[u8],
    ) -> Result<Vec<u8>, String> {
        let xid = self.next_xid;
        self.next_xid = self.next_xid.wrapping_add(1);
        let mut call = XdrWriter::with_capacity(64 + args.len());
        call.u32(xid);
        call.u32(RPC_CALL);
        call.u32(2); // rpcvers = 2
        call.u32(prog);
        call.u32(vers);
        call.u32(proc_num);
        call.u32(0); // cred AUTH_NONE
        call.opaque(&[]);
        call.u32(0); // verf AUTH_NONE
        call.opaque(&[]);
        call.buf.extend_from_slice(args);

        let rec_hdr = 0x8000_0000u32 | (call.buf.len() as u32);
        let mut pkt = Vec::with_capacity(4 + call.buf.len());
        pkt.extend_from_slice(&rec_hdr.to_be_bytes());
        pkt.extend_from_slice(&call.buf);
        self.stream
            .write_all(&pkt)
            .await
            .map_err(|e| format!("NFSv3 write failed: {e}"))?;

        let mut reply = Vec::new();
        loop {
            let mut rm = [0u8; 4];
            self.stream
                .read_exact(&mut rm)
                .await
                .map_err(|e| format!("NFSv3 read hdr failed: {e}"))?;
            let h = u32::from_be_bytes(rm);
            let last = (h & 0x8000_0000) != 0;
            let len = (h & 0x7FFF_FFFF) as usize;
            let cur = reply.len();
            reply.resize(cur + len, 0);
            self.stream
                .read_exact(&mut reply[cur..])
                .await
                .map_err(|e| format!("NFSv3 read body failed: {e}"))?;
            if last {
                break;
            }
        }

        let mut r = XdrReader::new(&reply);
        let rxid = r.u32().ok_or("short RPC reply xid")?;
        if rxid != xid {
            return Err(format!("RPC xid mismatch: got {rxid}, expected {xid}"));
        }
        let _mtype = r.u32().ok_or("short mtype")?;
        let rstat = r.u32().ok_or("short reply_stat")?;
        if rstat != MSG_ACCEPTED {
            return Err(format!("RPC rejected: {rstat}"));
        }
        r.skip_auth().ok_or("short verf")?;
        let astat = r.u32().ok_or("short accept_stat")?;
        if astat != ACCEPT_SUCCESS {
            return Err(format!("RPC accept error: {astat}"));
        }
        Ok(reply[r.pos..].to_vec())
    }

    pub async fn mount(&mut self, world: &str) -> Result<(u32, Vec<u8>), String> {
        let mut a = XdrWriter::with_capacity(32);
        a.str(&format!("/{world}"));
        let body = self.rpc_call(MOUNT_PROG, MOUNT_VERS3, 1, &a.buf).await?;
        let mut r = XdrReader::new(&body);
        let status = r.u32().ok_or("short MNT status")?;
        if status != NFS3_OK {
            return Ok((status, Vec::new()));
        }
        let fh = r.opaque().ok_or("short MNT fh")?.to_vec();
        Ok((NFS3_OK, fh))
    }

    pub async fn lookup(&mut self, dir_fh: &[u8], name: &str) -> Result<(u32, Vec<u8>), String> {
        let mut a = XdrWriter::with_capacity(64);
        a.opaque(dir_fh);
        a.str(name);
        let body = self.rpc_call(NFS_PROG, NFS_VERS3, 3, &a.buf).await?;
        let mut r = XdrReader::new(&body);
        let status = r.u32().ok_or("short LOOKUP status")?;
        if status != NFS3_OK {
            return Ok((status, Vec::new()));
        }
        let fh = r.opaque().ok_or("short LOOKUP fh")?.to_vec();
        Ok((NFS3_OK, fh))
    }

    pub async fn read_file(
        &mut self,
        fh: &[u8],
        offset: u64,
        count: u32,
    ) -> Result<(u32, Vec<u8>), String> {
        let mut a = XdrWriter::with_capacity(64);
        a.opaque(fh);
        a.u64(offset);
        a.u32(count);
        let body = self.rpc_call(NFS_PROG, NFS_VERS3, 6, &a.buf).await?;
        let mut r = XdrReader::new(&body);
        let status = r.u32().ok_or("short READ status")?;
        if status != NFS3_OK {
            return Ok((status, Vec::new()));
        }
        // Skip post_op_attr (`bool` + optional `fattr3` = 21 u32s = 84 bytes)
        let has_attr = r.u32().ok_or("short READ attr flag")?;
        if has_attr != 0 {
            r.pos = r.pos.saturating_add(84);
        }
        let _cnt = r.u32().ok_or("short READ count")?;
        let _eof = r.u32().ok_or("short READ eof")?;
        let data = r.opaque().ok_or("short READ data")?.to_vec();
        Ok((NFS3_OK, data))
    }

    pub async fn create_and_write(
        &mut self,
        dir_fh: &[u8],
        name: &str,
        data: &[u8],
    ) -> Result<(u32, Vec<u8>), String> {
        let mut ca = XdrWriter::with_capacity(80);
        ca.opaque(dir_fh);
        ca.str(name);
        ca.u32(0); // UNCHECKED
        // sattr3 all-unset (`6` zero bools)
        for _ in 0..6 {
            ca.u32(0);
        }
        let cbody = self.rpc_call(NFS_PROG, NFS_VERS3, 8, &ca.buf).await?;
        let mut cr = XdrReader::new(&cbody);
        let cstat = cr.u32().ok_or("short CREATE status")?;
        if cstat != NFS3_OK {
            return Ok((cstat, Vec::new()));
        }
        let has_fh = cr.u32().ok_or("short post_op_fh3")?;
        if has_fh == 0 {
            return Err("CREATE missing post_op_fh3".into());
        }
        let fh = cr.opaque().ok_or("short CREATE fh")?.to_vec();

        let mut wa = XdrWriter::with_capacity(64 + data.len());
        wa.opaque(&fh);
        wa.u64(0);
        wa.u32(data.len() as u32);
        wa.u32(FILE_SYNC);
        wa.opaque(data);
        let wbody = self.rpc_call(NFS_PROG, NFS_VERS3, 7, &wa.buf).await?;
        let mut wr = XdrReader::new(&wbody);
        let wstat = wr.u32().ok_or("short WRITE status")?;
        Ok((wstat, fh))
    }

    pub async fn readdir_names(&mut self, dir_fh: &[u8]) -> Result<(u32, Vec<String>), String> {
        let mut a = XdrWriter::with_capacity(64);
        a.opaque(dir_fh);
        a.u64(0); // cookie
        a.u64(0); // cookieverf
        a.u32(8192); // count
        let body = self.rpc_call(NFS_PROG, NFS_VERS3, 16, &a.buf).await?;
        let mut r = XdrReader::new(&body);
        let status = r.u32().ok_or("short READDIR status")?;
        if status != NFS3_OK {
            return Ok((status, Vec::new()));
        }
        let has_attr = r.u32().ok_or("short attr flag")?;
        if has_attr != 0 {
            r.pos = r.pos.saturating_add(84);
        }
        let _verf = r.u64().ok_or("short verf")?;
        let mut names = Vec::new();
        while let Some(present) = r.u32() {
            if present == 0 {
                break;
            }
            let _ino = r.u64().ok_or("short ino")?;
            let nm = r.string().ok_or("short name")?;
            let _ck = r.u64().ok_or("short cookie")?;
            names.push(nm);
        }
        Ok((NFS3_OK, names))
    }
}

// ============================================================================
// Capability-Scoped `WORLD EXEC` Zero-Ambient-Authority POSIX / `WASI` Runner
// ============================================================================

#[derive(Debug, Clone, Deserialize)]
pub struct WorldExecReq {
    pub program: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub actor: Option<String>,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldExecReceipt {
    pub world: String,
    pub runtime_mode: String,
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub duration_ms: f64,
    pub files_projected: usize,
    pub files_created: Vec<String>,
    pub files_modified: Vec<String>,
    pub files_deleted: Vec<String>,
    pub new_vfs_root: String,
    #[serde(default)]
    pub wasm_cache_hit: bool,
    #[serde(default)]
    pub host_sql_ops: usize,
    #[serde(default)]
    pub host_ledger_ops: usize,
    #[serde(default)]
    pub host_outbox_ops: usize,
    #[serde(default)]
    pub snapshot_id: Option<String>,
    #[serde(default)]
    pub resumed_from_snapshot: bool,
}

struct EphemeralSandboxDir(std::path::PathBuf);

impl Drop for EphemeralSandboxDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Project capability-permitted VFS files of `world` into an isolated ephemeral directory with
/// stripped ambient environment (`env_clear()`), execute `req`, and fold any mutated/created/deleted
/// files atomically back into `world`'s Copy-on-Write `JouleAgentFs` + `JouleSpace` `OpLog`.
pub fn exec_in_world(
    world_rt: &WorldRuntime,
    world: &str,
    req: &WorldExecReq,
) -> Result<WorldExecReceipt, QueryErrorResponse> {
    exec_in_world_with_executor(world_rt, None, world, req)
}

/// Like [`exec_in_world`], additionally binding an optional [`crate::query::QueryExecutor`] so
/// in-process `.wasm` modules can invoke `jouledb_env` transactional SQL & `FinancialLedger` syscalls
/// directly against `world`'s isolated CoW branch!
pub fn exec_in_world_with_executor(
    world_rt: &WorldRuntime,
    executor: Option<&dyn crate::query::QueryExecutor>,
    world: &str,
    req: &WorldExecReq,
) -> Result<WorldExecReceipt, QueryErrorResponse> {
    if !world_rt.has_world(world) {
        return Err(QueryErrorResponse::execution_error(&format!(
            "world '{world}' not found"
        )));
    }
    let t0 = Instant::now();
    world_rt
        .mount_registry()
        .exec_runs
        .fetch_add(1, Ordering::Relaxed);

    // Deterministic in-process WASI / `.wasm` execution if `program == "wasi"` or `.wasm` binary
    if req.program.eq_ignore_ascii_case("wasi") || req.program.ends_with(".wasm") {
        let wasm_vfs_path = if req.program.eq_ignore_ascii_case("wasi") {
            req.args.first().map(String::as_str).unwrap_or("/app.wasm")
        } else {
            req.program.as_str()
        };
        let norm_wasm = world_rt.check_vfs_capability(world, wasm_vfs_path)?;
        let bytes = world_rt.read_vfs_bytes(world, &norm_wasm)?.ok_or_else(|| {
            QueryErrorResponse::execution_error(&format!(
                "WASI module '{norm_wasm}' not found in world '{world}'"
            ))
        })?;
        return crate::wasi_vm::execute_wasi_module_with_executor(
            world_rt, executor, world, &norm_wasm, &bytes, req, t0,
        );
    }

    let tmp_root = std::env::temp_dir().join(format!(
        "jouledb-world-exec-{}-{}",
        world.replace(|c: char| !c.is_ascii_alphanumeric(), "_"),
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&tmp_root)
        .map_err(|e| QueryErrorResponse::execution_error(&format!("sandbox mkdir failed: {e}")))?;
    let guard = EphemeralSandboxDir(tmp_root.clone());
    let tmp_sub = guard.0.join(".jdb_tmp");
    let _ = std::fs::create_dir_all(&tmp_sub);

    // 1. Project ONLY capability-permitted & `.lore/view`-visible effective files (including `WorldLayer`s and `WorldLink`s!) into `guard.0`
    let mut pre_hashes: BTreeMap<String, blake3::Hash> = BTreeMap::new();
    for eff_path in world_rt.list_effective_paths(world, true) {
        if world_rt.check_vfs_capability(world, &eff_path).is_err() {
            continue;
        }
        if let Some((sz, _)) = world_rt.stat_effective_file(world, &eff_path)
            && sz <= 64 * 1024 * 1024
            && let Some(bytes) = world_rt.read_vfs_bytes(world, &eff_path)?
        {
            let rel = eff_path.trim_start_matches('/');
            if rel.is_empty() || rel.contains("..") {
                continue;
            }
            let host_p = guard.0.join(rel);
            if let Some(par) = host_p.parent() {
                let _ = std::fs::create_dir_all(par);
            }
            std::fs::write(&host_p, &bytes).map_err(|e| {
                QueryErrorResponse::execution_error(&format!("sandbox project failed: {e}"))
            })?;
            pre_hashes.insert(eff_path, blake3::hash(&bytes));
        }
    }
    let files_projected = pre_hashes.len();

    let rel_cwd = req
        .cwd
        .as_deref()
        .unwrap_or("/")
        .trim()
        .trim_start_matches('/');
    if rel_cwd.contains("..") {
        return Err(QueryErrorResponse::execution_error(
            "WORLD EXEC cwd cannot contain '..'",
        ));
    }
    let work_dir = if rel_cwd.is_empty() {
        guard.0.clone()
    } else {
        let p = guard.0.join(rel_cwd);
        let _ = std::fs::create_dir_all(&p);
        p
    };

    // 2. Spawn process with ZERO ambient authority (`env_clear()` — no host AWS/SSH/GitHub/HOME leakage!)
    let mut cmd = std::process::Command::new(&req.program);
    cmd.args(&req.args)
        .current_dir(&work_dir)
        .env_clear()
        .env(
            "PATH",
            std::env::var("PATH")
                .unwrap_or_else(|_| "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin".into()),
        )
        .env("HOME", &guard.0)
        .env("TMPDIR", &tmp_sub)
        .env("LANG", "C.UTF-8")
        .env("JOULEDB_WORLD", world)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());

    if let Some(pol) = world_rt.capability_policy(world) {
        for (idx, handle) in pol.sealed_secret_handles.iter().enumerate() {
            let val = format!("sealed://{handle}");
            cmd.env(format!("JOULEDB_SEALED_SECRET_{idx}"), &val);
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
                cmd.env(format!("JOULEDB_SEALED_SECRET_{sanitized}"), &val);
            }
        }
    }

    let mut child = cmd.spawn().map_err(|e| {
        QueryErrorResponse::execution_error(&format!(
            "WORLD EXEC failed to spawn '{}': {e}",
            req.program
        ))
    })?;

    let timeout = Duration::from_millis(req.timeout_ms.unwrap_or(15_000).clamp(50, 120_000));
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(QueryErrorResponse {
                        code: "57014".into(),
                        message: format!(
                            "WORLD EXEC timed out after {} ms on world '{world}'",
                            timeout.as_millis()
                        ),
                        line: None,
                        column: None,
                    });
                }
                std::thread::sleep(Duration::from_micros(400));
            }
            Err(e) => {
                return Err(QueryErrorResponse::execution_error(&format!(
                    "WORLD EXEC wait error: {e}"
                )));
            }
        }
    }

    let out = child.wait_with_output().map_err(|e| {
        QueryErrorResponse::execution_error(&format!("WORLD EXEC output error: {e}"))
    })?;
    let exit_code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();

    // 3. Walk `guard.0` (excluding `.jdb_tmp`) and fold created/modified/deleted files into `world` VFS!
    let actor = req.actor.as_deref().unwrap_or("world-exec");
    let mut post_files: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    collect_sandbox_files(&guard.0, &guard.0, &mut post_files);

    let mut files_created = Vec::new();
    let mut files_modified = Vec::new();
    let mut files_deleted = Vec::new();

    for (vpath, bytes) in &post_files {
        let new_h = blake3::hash(bytes);
        match pre_hashes.get(vpath) {
            None => {
                if world_rt.write_vfs_bytes(world, vpath, bytes, actor).is_ok() {
                    files_created.push(vpath.clone());
                }
            }
            Some(old_h) if *old_h != new_h => {
                if world_rt.write_vfs_bytes(world, vpath, bytes, actor).is_ok() {
                    files_modified.push(vpath.clone());
                }
            }
            _ => {}
        }
    }

    for old_path in pre_hashes.keys() {
        if !post_files.contains_key(old_path) && world_rt.delete_vfs_file(world, old_path).is_ok() {
            files_deleted.push(old_path.clone());
        }
    }

    let new_vfs_root = world_rt.vfs_root_hex(world)?;
    Ok(WorldExecReceipt {
        world: world.to_string(),
        runtime_mode: "posix-cow-overlay(zero-ambient-env)".to_string(),
        exit_code,
        stdout,
        stderr,
        duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
        files_projected,
        files_created,
        files_modified,
        files_deleted,
        new_vfs_root,
        wasm_cache_hit: false,
        host_sql_ops: 0,
        host_ledger_ops: 0,
        host_outbox_ops: 0,
        snapshot_id: None,
        resumed_from_snapshot: false,
    })
}

/// Execute `wasm_path` inside `world` and capture a content-addressed `BLAKE3` Wasm snapshot
/// (`snap-<hex>`) either at an in-guest `jdb_snapshot_yield` point or upon clean completion.
pub fn snapshot_in_world(
    world_rt: &WorldRuntime,
    executor: Option<&dyn crate::query::QueryExecutor>,
    world: &str,
    wasm_path: &str,
    tag: String,
    args: Vec<String>,
    timeout_ms: Option<u64>,
) -> Result<WorldExecReceipt, QueryErrorResponse> {
    if !world_rt.has_world(world) {
        return Err(QueryErrorResponse::execution_error(&format!(
            "world '{world}' not found"
        )));
    }
    let t0 = Instant::now();
    world_rt
        .mount_registry()
        .exec_runs
        .fetch_add(1, Ordering::Relaxed);
    let norm_wasm = world_rt.check_vfs_capability(world, wasm_path)?;
    let bytes = world_rt.read_vfs_bytes(world, &norm_wasm)?.ok_or_else(|| {
        QueryErrorResponse::execution_error(&format!(
            "WASI module '{norm_wasm}' not found in world '{world}'"
        ))
    })?;
    let req = WorldExecReq {
        program: norm_wasm.clone(),
        args,
        cwd: Some("/".into()),
        actor: Some("wasm-snapshot".into()),
        timeout_ms,
    };
    let opts = crate::wasi_vm::WasiSnapshotExecOpts {
        resume_snapshot_id: None,
        capture_snapshot_tag: Some(tag),
        entrypoint: None,
    };
    crate::wasi_vm::execute_wasi_module_with_snapshot_opts(
        world_rt, executor, world, &norm_wasm, &bytes, &req, &opts, t0,
    )
}

/// Resume a previously captured content-addressed Wasm snapshot (`snapshot_id`) inside `world`
/// (which may be the original world or any child `FORK WORLD` CoW branch!).
#[allow(clippy::too_many_arguments)]
pub fn resume_snapshot_in_world(
    world_rt: &WorldRuntime,
    executor: Option<&dyn crate::query::QueryExecutor>,
    world: &str,
    snapshot_id: &str,
    entrypoint: Option<String>,
    capture_snapshot_tag: Option<String>,
    args: Vec<String>,
    timeout_ms: Option<u64>,
) -> Result<WorldExecReceipt, QueryErrorResponse> {
    if !world_rt.has_world(world) {
        return Err(QueryErrorResponse::execution_error(&format!(
            "world '{world}' not found"
        )));
    }
    let snap = world_rt.get_wasm_snapshot(snapshot_id).ok_or_else(|| {
        QueryErrorResponse::execution_error(&format!("Wasm snapshot '{snapshot_id}' not found"))
    })?;
    let t0 = Instant::now();
    world_rt
        .mount_registry()
        .exec_runs
        .fetch_add(1, Ordering::Relaxed);
    let norm_wasm = world_rt.check_vfs_capability(world, &snap.wasm_path)?;
    let bytes = match world_rt.read_vfs_bytes(world, &norm_wasm)? {
        Some(b) => b,
        None => world_rt
            .read_vfs_bytes(&snap.world, &norm_wasm)?
            .ok_or_else(|| {
                QueryErrorResponse::execution_error(&format!(
                    "WASI module '{norm_wasm}' not found in world '{world}'"
                ))
            })?,
    };
    let req = WorldExecReq {
        program: norm_wasm.clone(),
        args,
        cwd: Some("/".into()),
        actor: Some("wasm-resume".into()),
        timeout_ms,
    };
    let opts = crate::wasi_vm::WasiSnapshotExecOpts {
        resume_snapshot_id: Some(snapshot_id.to_string()),
        capture_snapshot_tag,
        entrypoint,
    };
    crate::wasi_vm::execute_wasi_module_with_snapshot_opts(
        world_rt, executor, world, &norm_wasm, &bytes, &req, &opts, t0,
    )
}

fn collect_sandbox_files(root: &FsPath, cur: &FsPath, out: &mut BTreeMap<String, Vec<u8>>) {
    let Ok(rd) = std::fs::read_dir(cur) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == ".jdb_tmp")
        {
            continue;
        }
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_dir() {
            collect_sandbox_files(root, &p, out);
        } else if ft.is_file()
            && let Ok(rel) = p.strip_prefix(root)
            && let Some(rel_s) = rel.to_str()
            && let Ok(norm) = normalize_vfs_path(&format!("/{}", rel_s.replace('\\', "/")))
            && let Ok(bytes) = std::fs::read(&p)
        {
            out.insert(norm, bytes);
        }
    }
}

// ============================================================================
// `RFC 4918 WebDAV` + REST Mount / Exec Router (`/dav/worlds/*` & `/api/v1/worlds/*`)
// ============================================================================

#[derive(Debug, Deserialize)]
struct StartNfsHttpReq {
    #[serde(default)]
    port: u16,
}

#[derive(Debug, Deserialize)]
struct SnapshotWorldHttpReq {
    wasm_path: String,
    #[serde(default)]
    tag: Option<String>,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default)]
    timeout_ms: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct ResumeWorldSnapshotHttpReq {
    #[serde(default)]
    entrypoint: Option<String>,
    #[serde(default)]
    tag: Option<String>,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default)]
    timeout_ms: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct DiffSnapshotsHttpQuery {
    a: String,
    b: String,
}

#[derive(Debug, Default, Deserialize)]
struct VerifySnapshotHttpReq {
    #[serde(default)]
    replay: bool,
    #[serde(default)]
    entrypoint: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct FanoutSnapshotHttpReq {
    #[serde(default)]
    count: Option<usize>,
    #[serde(default)]
    base_world: Option<String>,
    #[serde(default)]
    branch_prefix: Option<String>,
    #[serde(default)]
    branch_args: Option<Vec<Vec<String>>>,
    #[serde(default)]
    entrypoint: Option<String>,
    #[serde(default)]
    merge_into: Option<String>,
    #[serde(default)]
    cleanup_branches: Option<bool>,
    #[serde(default)]
    timeout_ms: Option<u64>,
}

#[derive(Debug, Default, Deserialize)]
struct PruneSnapshotsHttpReq {
    #[serde(default)]
    world: Option<String>,
    #[serde(default)]
    keep_latest: Option<usize>,
}

#[derive(Debug, Default, Deserialize)]
struct TournamentSnapshotHttpReq {
    score_sql: String,
    #[serde(default)]
    direction: Option<String>,
    #[serde(default)]
    max_energy_uj: Option<u64>,
    #[serde(default)]
    count: Option<usize>,
    #[serde(default)]
    base_world: Option<String>,
    #[serde(default)]
    branch_prefix: Option<String>,
    #[serde(default)]
    branch_args: Option<Vec<Vec<String>>>,
    #[serde(default)]
    entrypoint: Option<String>,
    #[serde(default)]
    merge_into: Option<String>,
    #[serde(default)]
    cleanup_branches: Option<bool>,
    #[serde(default)]
    keep_winner: Option<bool>,
    #[serde(default)]
    timeout_ms: Option<u64>,
}

pub fn world_mount_router(state: WorldHttpState) -> Router {
    Router::new()
        .route(
            "/api/v1/worlds/snapshots/diff",
            get(
                |State(st): State<WorldHttpState>,
                 Query(q): Query<DiffSnapshotsHttpQuery>| async move {
                    match st.world_rt.diff_wasm_snapshots(&q.a, &q.b) {
                        Ok(diff) => (
                            StatusCode::OK,
                            Json(serde_json::json!({ "ok": true, "diff": diff })),
                        )
                            .into_response(),
                        Err(e) => (
                            StatusCode::BAD_REQUEST,
                            Json(serde_json::json!({
                                "ok": false,
                                "code": e.code,
                                "error": e.message,
                            })),
                        )
                            .into_response(),
                    }
                },
            ),
        )
        .route(
            "/api/v1/worlds/snapshots/prune",
            post(
                |State(st): State<WorldHttpState>,
                 body: Option<Json<PruneSnapshotsHttpReq>>| async move {
                    let req = body.map(|Json(r)| r).unwrap_or_default();
                    let rep = st
                        .world_rt
                        .prune_wasm_snapshots(req.world.as_deref(), req.keep_latest.unwrap_or(8));
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({ "ok": true, "prune": rep })),
                    )
                        .into_response()
                },
            ),
        )
        .route(
            "/api/v1/worlds/snapshots/{snapshot_id}/fanout",
            post(
                |State(st): State<WorldHttpState>,
                 Path(snapshot_id): Path<String>,
                 body: Option<Json<FanoutSnapshotHttpReq>>| async move {
                    let req = body.map(|Json(r)| r).unwrap_or_default();
                    let args_matrix = match req.branch_args {
                        Some(m) => m,
                        None => {
                            let k = req.count.unwrap_or(4);
                            (0..k).map(|bi| vec![bi.to_string()]).collect()
                        }
                    };
                    let cleanup = req.cleanup_branches.unwrap_or(true);
                    let rt = st.world_rt.clone();
                    let ex = st.executor.clone();
                    let res = tokio::task::spawn_blocking(move || {
                        rt.fanout_wasm_snapshot(
                            Some(&*ex),
                            &snapshot_id,
                            req.base_world,
                            req.branch_prefix,
                            args_matrix,
                            req.entrypoint,
                            req.merge_into,
                            cleanup,
                            req.timeout_ms,
                        )
                    })
                    .await
                    .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))
                    .and_then(|r| r);
                    match res {
                        Ok(fanout) => (
                            StatusCode::OK,
                            Json(serde_json::json!({ "ok": true, "fanout": fanout })),
                        )
                            .into_response(),
                        Err(e) => (
                            StatusCode::BAD_REQUEST,
                            Json(serde_json::json!({
                                "ok": false,
                                "code": e.code,
                                "error": e.message,
                            })),
                        )
                            .into_response(),
                    }
                },
            ),
        )
        .route(
            "/api/v1/worlds/snapshots/{snapshot_id}/tournament",
            post(
                |State(st): State<WorldHttpState>,
                 Path(snapshot_id): Path<String>,
                 Json(req): Json<TournamentSnapshotHttpReq>| async move {
                    let args_matrix = match req.branch_args {
                        Some(m) => m,
                        None => {
                            let k = req.count.unwrap_or(4);
                            (0..k).map(|bi| vec![bi.to_string()]).collect()
                        }
                    };
                    let dir = match req
                        .direction
                        .as_deref()
                        .map(|s| s.trim().to_ascii_uppercase())
                        .as_deref()
                    {
                        Some("MINIMIZE" | "MIN") => {
                            crate::world_commit::WorldTournamentDirection::Minimize
                        }
                        _ => crate::world_commit::WorldTournamentDirection::Maximize,
                    };
                    let keep_win = req.keep_winner.unwrap_or(false);
                    let cleanup = req.cleanup_branches.unwrap_or(!keep_win);
                    let rt = st.world_rt.clone();
                    let ex = st.executor.clone();
                    let res = tokio::task::spawn_blocking(move || {
                        rt.tournament_wasm_snapshot(
                            Some(&*ex),
                            &snapshot_id,
                            &req.score_sql,
                            dir,
                            req.max_energy_uj,
                            req.base_world,
                            req.branch_prefix,
                            args_matrix,
                            req.entrypoint,
                            req.merge_into,
                            cleanup,
                            keep_win,
                            req.timeout_ms,
                        )
                    })
                    .await
                    .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))
                    .and_then(|r| r);
                    match res {
                        Ok(tournament) => (
                            StatusCode::OK,
                            Json(serde_json::json!({ "ok": true, "tournament": tournament })),
                        )
                            .into_response(),
                        Err(e) => (
                            StatusCode::BAD_REQUEST,
                            Json(serde_json::json!({
                                "ok": false,
                                "code": e.code,
                                "error": e.message,
                            })),
                        )
                            .into_response(),
                    }
                },
            ),
        )
        .route(
            "/api/v1/worlds/tournaments",
            get(|State(st): State<WorldHttpState>| async move {
                let tournaments = st.world_rt.list_world_tournaments();
                (
                    StatusCode::OK,
                    Json(serde_json::json!({ "ok": true, "tournaments": tournaments })),
                )
                    .into_response()
            }),
        )
        .route(
            "/api/v1/worlds/snapshots/{snapshot_id}/verify",
            post(
                |State(st): State<WorldHttpState>,
                 Path(snapshot_id): Path<String>,
                 body: Option<Json<VerifySnapshotHttpReq>>| async move {
                    let req = body.map(|Json(r)| r).unwrap_or_default();
                    let rt = st.world_rt.clone();
                    let ex = st.executor.clone();
                    let res = tokio::task::spawn_blocking(move || {
                        rt.verify_wasm_snapshot(
                            Some(&*ex),
                            &snapshot_id,
                            req.replay,
                            req.entrypoint,
                        )
                    })
                    .await
                    .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))
                    .and_then(|r| r);
                    match res {
                        Ok(verification) => (
                            StatusCode::OK,
                            Json(serde_json::json!({
                                "ok": true,
                                "verification": verification,
                            })),
                        )
                            .into_response(),
                        Err(e) => (
                            StatusCode::BAD_REQUEST,
                            Json(serde_json::json!({
                                "ok": false,
                                "code": e.code,
                                "error": e.message,
                            })),
                        )
                            .into_response(),
                    }
                },
            ),
        )
        .route(
            "/api/v1/worlds/{world}/snapshots",
            get(
                |State(st): State<WorldHttpState>, Path(world): Path<String>| async move {
                    let snaps = st.world_rt.list_wasm_snapshots(Some(&world));
                    (
                        StatusCode::OK,
                        Json(serde_json::json!({
                            "ok": true,
                            "world": world,
                            "snapshots": snaps,
                        })),
                    )
                        .into_response()
                },
            )
            .post(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 Json(req): Json<SnapshotWorldHttpReq>| async move {
                    let rt = st.world_rt.clone();
                    let ex = st.executor.clone();
                    let w_cl = world.clone();
                    let res = tokio::task::spawn_blocking(move || {
                        snapshot_in_world(
                            &rt,
                            Some(&*ex),
                            &w_cl,
                            &req.wasm_path,
                            req.tag.unwrap_or_else(|| "http-snapshot".into()),
                            req.args,
                            req.timeout_ms,
                        )
                    })
                    .await
                    .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))
                    .and_then(|r| r);
                    match res {
                        Ok(receipt) => {
                            let snap_meta = receipt
                                .snapshot_id
                                .as_deref()
                                .and_then(|sid| st.world_rt.get_wasm_snapshot(sid))
                                .map(|r| r.summary());
                            (
                                StatusCode::OK,
                                Json(serde_json::json!({
                                    "ok": true,
                                    "snapshot_id": receipt.snapshot_id,
                                    "snapshot": snap_meta,
                                    "receipt": receipt,
                                })),
                            )
                                .into_response()
                        }
                        Err(e) => {
                            let sc = if e.code == "42501" {
                                StatusCode::FORBIDDEN
                            } else {
                                StatusCode::BAD_REQUEST
                            };
                            (
                                sc,
                                Json(serde_json::json!({
                                    "ok": false,
                                    "code": e.code,
                                    "error": e.message,
                                })),
                            )
                                .into_response()
                        }
                    }
                },
            ),
        )
        .route(
            "/api/v1/worlds/{world}/snapshots/{snapshot_id}/resume",
            post(
                |State(st): State<WorldHttpState>,
                 Path((world, snapshot_id)): Path<(String, String)>,
                 Json(req): Json<ResumeWorldSnapshotHttpReq>| async move {
                    let rt = st.world_rt.clone();
                    let ex = st.executor.clone();
                    let res = tokio::task::spawn_blocking(move || {
                        resume_snapshot_in_world(
                            &rt,
                            Some(&*ex),
                            &world,
                            &snapshot_id,
                            req.entrypoint,
                            req.tag,
                            req.args,
                            req.timeout_ms,
                        )
                    })
                    .await
                    .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))
                    .and_then(|r| r);
                    match res {
                        Ok(receipt) => (
                            StatusCode::OK,
                            Json(serde_json::json!({ "ok": true, "receipt": receipt })),
                        )
                            .into_response(),
                        Err(e) => {
                            let sc = if e.code == "42501" {
                                StatusCode::FORBIDDEN
                            } else {
                                StatusCode::BAD_REQUEST
                            };
                            (
                                sc,
                                Json(serde_json::json!({
                                    "ok": false,
                                    "code": e.code,
                                    "error": e.message,
                                })),
                            )
                                .into_response()
                        }
                    }
                },
            ),
        )
        .route(
            "/api/v1/worlds/nfs/start",
            post(
                |State(st): State<WorldHttpState>,
                 Json(req): Json<StartNfsHttpReq>| async move {
                    match ensure_world_nfs_server(st.world_rt.clone(), req.port).await {
                        Ok(info) => (
                            StatusCode::OK,
                            Json(serde_json::json!({ "ok": true, "nfs": info })),
                        )
                            .into_response(),
                        Err(e) => (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            Json(serde_json::json!({ "ok": false, "error": e })),
                        )
                            .into_response(),
                    }
                },
            ),
        )
        .route(
            "/api/v1/worlds/mounts",
            get(|State(st): State<WorldHttpState>| async move {
                let worlds = st.world_rt.list_active_worlds();
                let (cols, rows) = st.world_rt.mount_registry().virtual_table_mounts(&worlds);
                (
                    StatusCode::OK,
                    Json(serde_json::json!({
                        "ok": true,
                        "nfs_port": st.world_rt.mount_registry().active_nfs_port(),
                        "columns": cols,
                        "rows": rows,
                    })),
                )
                    .into_response()
            }),
        )
        .route(
            "/api/v1/worlds/{world}/exec",
            post(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 Json(req): Json<WorldExecReq>| async move {
                    let rt = st.world_rt.clone();
                    let ex = st.executor.clone();
                    let res = tokio::task::spawn_blocking(move || {
                        exec_in_world_with_executor(&rt, Some(&*ex), &world, &req)
                    })
                    .await
                    .map_err(|e| QueryErrorResponse::execution_error(&e.to_string()))
                    .and_then(|r| r);
                    match res {
                        Ok(receipt) => (
                            StatusCode::OK,
                            Json(serde_json::json!({ "ok": true, "receipt": receipt })),
                        )
                            .into_response(),
                        Err(e) => {
                            let sc = if e.code == "42501" {
                                StatusCode::FORBIDDEN
                            } else {
                                StatusCode::BAD_REQUEST
                            };
                            (
                                sc,
                                Json(serde_json::json!({
                                    "ok": false,
                                    "code": e.code,
                                    "error": e.message
                                })),
                            )
                                .into_response()
                        }
                    }
                },
            ),
        )
        .route(
            "/dav/worlds/{world}",
            any(
                |State(st): State<WorldHttpState>,
                 Path(world): Path<String>,
                 method: Method,
                 headers: HeaderMap,
                 body: axum::body::Bytes| async move {
                    handle_webdav_request(&st.world_rt, &world, "/", method, &headers, body)
                },
            ),
        )
        .route(
            "/dav/worlds/{world}/{*path}",
            any(
                |State(st): State<WorldHttpState>,
                 Path((world, path)): Path<(String, String)>,
                 method: Method,
                 headers: HeaderMap,
                 body: axum::body::Bytes| async move {
                    let vfs_p = format!("/{}", path.trim_start_matches('/'));
                    handle_webdav_request(&st.world_rt, &world, &vfs_p, method, &headers, body)
                },
            )
            .layer(axum::extract::DefaultBodyLimit::max(256 * 1024 * 1024)),
        )
        .with_state(state)
}

fn dav_headers(resp: &mut Response, world: &str) {
    let h = resp.headers_mut();
    if let Ok(v) = header::HeaderValue::from_str("1, 2") {
        h.insert("DAV", v);
    }
    if let Ok(v) = header::HeaderValue::from_str(
        "OPTIONS, GET, HEAD, PUT, DELETE, MKCOL, PROPFIND, COPY, MOVE",
    ) {
        h.insert(header::ALLOW, v);
    }
    if let Ok(v) = header::HeaderValue::from_str(world) {
        h.insert("X-JouleDB-World", v);
    }
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn parse_dav_destination_vfs_path(dest_hdr: &str, world: &str) -> Option<String> {
    let prefix = format!("/dav/worlds/{world}");
    let idx = dest_hdr.find(&prefix)?;
    let tail = &dest_hdr[idx + prefix.len()..];
    let clean = if tail.is_empty() { "/" } else { tail };
    normalize_vfs_path(clean).ok()
}

fn handle_webdav_request(
    world_rt: &WorldRuntime,
    world: &str,
    raw_path: &str,
    method: Method,
    headers: &HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    world_rt
        .mount_registry()
        .webdav_ops_served
        .fetch_add(1, Ordering::Relaxed);

    if !world_rt.has_world(world) {
        return StatusCode::NOT_FOUND.into_response();
    }
    let m_str = method.as_str();
    if m_str == "OPTIONS" {
        let mut resp = StatusCode::OK.into_response();
        dav_headers(&mut resp, world);
        return resp;
    }

    let Ok(norm_path) = normalize_vfs_path(raw_path) else {
        return StatusCode::BAD_REQUEST.into_response();
    };

    if m_str == "PROPFIND" {
        if check_nfs_cap(world_rt, world, &norm_path).is_err() {
            return StatusCode::FORBIDDEN.into_response();
        }
        let Some(root_attr) = stat_world_node(world_rt, world, &norm_path) else {
            return StatusCode::NOT_FOUND.into_response();
        };
        let depth = headers
            .get("Depth")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("1");

        let mut items = vec![(norm_path.clone(), root_attr.clone())];
        if root_attr.is_dir && depth != "0" {
            for (_, child_full) in list_direct_children(world_rt, world, &norm_path) {
                if let Some(ca) = stat_world_node(world_rt, world, &child_full) {
                    items.push((child_full, ca));
                }
            }
        }

        let mut xml = String::from(
            "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<D:multistatus xmlns:D=\"DAV:\">\n",
        );
        for (p, attr) in items {
            let href = if p == "/" {
                format!("/dav/worlds/{world}/")
            } else if attr.is_dir {
                format!("/dav/worlds/{world}{p}/")
            } else {
                format!("/dav/worlds/{world}{p}")
            };
            let disp = FsPath::new(&p)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(world);
            let rtype = if attr.is_dir { "<D:collection/>" } else { "" };
            xml.push_str(&format!(
                "  <D:response>\n    <D:href>{}</D:href>\n    <D:propstat>\n      <D:prop>\n        <D:displayname>{}</D:displayname>\n        <D:resourcetype>{}</D:resourcetype>\n        <D:getcontentlength>{}</D:getcontentlength>\n      </D:prop>\n      <D:status>HTTP/1.1 200 OK</D:status>\n    </D:propstat>\n  </D:response>\n",
                xml_escape(&href),
                xml_escape(disp),
                rtype,
                attr.size
            ));
        }
        xml.push_str("</D:multistatus>\n");
        let mut resp = Response::builder()
            .status(StatusCode::MULTI_STATUS)
            .header(header::CONTENT_TYPE, "application/xml; charset=utf-8")
            .body(Body::from(xml))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
        dav_headers(&mut resp, world);
        return resp;
    }

    match m_str {
        "GET" | "HEAD" => {
            if world_rt.check_vfs_capability(world, &norm_path).is_err() {
                return StatusCode::FORBIDDEN.into_response();
            }
            let Some((total_size, _)) = world_rt.stat_effective_file(world, &norm_path) else {
                return StatusCode::NOT_FOUND.into_response();
            };
            if m_str == "HEAD" {
                let mut resp = Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_LENGTH, total_size.to_string())
                    .header(header::ACCEPT_RANGES, "bytes")
                    .body(Body::empty())
                    .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
                dav_headers(&mut resp, world);
                return resp;
            }
            // RFC 9110 `Range: bytes=start-end` -> $O(\log N)$ sparse range read (`206 Partial Content`)!
            if let Some(range_hdr) = headers.get(header::RANGE).and_then(|v| v.to_str().ok())
                && let Some(spec) = range_hdr.trim().strip_prefix("bytes=")
                && let Some((s_str, e_str)) = spec.split_once('-')
                && let Ok(r_start) = s_str.trim().parse::<u64>()
            {
                if r_start >= total_size {
                    return Response::builder()
                        .status(StatusCode::RANGE_NOT_SATISFIABLE)
                        .header(header::CONTENT_RANGE, format!("bytes */{total_size}"))
                        .body(Body::empty())
                        .unwrap_or_else(|_| StatusCode::RANGE_NOT_SATISFIABLE.into_response());
                }
                let r_end = if e_str.trim().is_empty() {
                    total_size - 1
                } else {
                    e_str
                        .trim()
                        .parse::<u64>()
                        .unwrap_or(total_size - 1)
                        .min(total_size - 1)
                };
                if r_end >= r_start {
                    let req_len = (r_end - r_start + 1) as usize;
                    return match world_rt.read_effective_range(world, &norm_path, r_start, req_len)
                    {
                        Ok(Some((slice, _))) => {
                            let actual_end = r_start + slice.len().saturating_sub(1) as u64;
                            let mut resp = Response::builder()
                                .status(StatusCode::PARTIAL_CONTENT)
                                .header(header::ACCEPT_RANGES, "bytes")
                                .header(
                                    header::CONTENT_RANGE,
                                    format!("bytes {r_start}-{actual_end}/{total_size}"),
                                )
                                .header(header::CONTENT_LENGTH, slice.len().to_string())
                                .body(Body::from(slice))
                                .unwrap_or_else(|_| {
                                    StatusCode::INTERNAL_SERVER_ERROR.into_response()
                                });
                            dav_headers(&mut resp, world);
                            resp
                        }
                        Ok(None) => StatusCode::NOT_FOUND.into_response(),
                        Err(_) => StatusCode::FORBIDDEN.into_response(),
                    };
                }
            }
            match world_rt.read_vfs_bytes(world, &norm_path) {
                Ok(Some(bytes)) => {
                    let etag = format!("\"{}\"", &blake3::hash(&bytes).to_hex()[..16]);
                    let len = bytes.len();
                    let mut resp = Response::builder()
                        .status(StatusCode::OK)
                        .header(header::ACCEPT_RANGES, "bytes")
                        .header(header::CONTENT_LENGTH, len.to_string())
                        .header(header::ETAG, etag)
                        .body(Body::from(bytes))
                        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
                    dav_headers(&mut resp, world);
                    resp
                }
                Ok(None) => StatusCode::NOT_FOUND.into_response(),
                Err(_) => StatusCode::FORBIDDEN.into_response(),
            }
        }
        "PUT" => {
            if world_rt.check_vfs_capability(world, &norm_path).is_err() {
                return StatusCode::FORBIDDEN.into_response();
            }
            let existed = world_rt
                .agentfs()
                .stat_file(world, &norm_path)
                .ok()
                .flatten()
                .is_some();
            match world_rt.write_vfs_bytes(world, &norm_path, &body, "webdav") {
                Ok(_) => {
                    let mut resp = if existed {
                        StatusCode::NO_CONTENT.into_response()
                    } else {
                        StatusCode::CREATED.into_response()
                    };
                    dav_headers(&mut resp, world);
                    resp
                }
                Err(_) => StatusCode::FORBIDDEN.into_response(),
            }
        }
        "DELETE" => {
            if world_rt.check_vfs_capability(world, &norm_path).is_err() {
                return StatusCode::FORBIDDEN.into_response();
            }
            match world_rt.delete_vfs_file(world, &norm_path) {
                Ok(true) => StatusCode::NO_CONTENT.into_response(),
                Ok(false) => {
                    if world_rt
                        .mount_registry()
                        .remove_explicit_dir(world, &norm_path)
                    {
                        StatusCode::NO_CONTENT.into_response()
                    } else {
                        StatusCode::NOT_FOUND.into_response()
                    }
                }
                Err(_) => StatusCode::FORBIDDEN.into_response(),
            }
        }
        "MKCOL" => {
            if world_rt.check_vfs_capability(world, &norm_path).is_err() {
                return StatusCode::FORBIDDEN.into_response();
            }
            world_rt
                .mount_registry()
                .add_explicit_dir(world, &norm_path);
            let mut resp = StatusCode::CREATED.into_response();
            dav_headers(&mut resp, world);
            resp
        }
        "COPY" | "MOVE" => {
            let Some(dest_raw) = headers.get("Destination").and_then(|v| v.to_str().ok()) else {
                return StatusCode::BAD_REQUEST.into_response();
            };
            let Some(dst_path) = parse_dav_destination_vfs_path(dest_raw, world) else {
                return StatusCode::BAD_GATEWAY.into_response();
            };
            if world_rt.check_vfs_capability(world, &norm_path).is_err()
                || world_rt.check_vfs_capability(world, &dst_path).is_err()
            {
                return StatusCode::FORBIDDEN.into_response();
            }
            let Ok(Some(bytes)) = world_rt.read_vfs_bytes(world, &norm_path) else {
                return StatusCode::NOT_FOUND.into_response();
            };
            let existed = world_rt
                .agentfs()
                .stat_file(world, &dst_path)
                .ok()
                .flatten()
                .is_some();
            if world_rt
                .write_vfs_bytes(world, &dst_path, &bytes, "webdav")
                .is_err()
            {
                return StatusCode::FORBIDDEN.into_response();
            }
            if m_str == "MOVE" {
                let _ = world_rt.delete_vfs_file(world, &norm_path);
            }
            if existed {
                StatusCode::NO_CONTENT.into_response()
            } else {
                StatusCode::CREATED.into_response()
            }
        }
        _ => StatusCode::METHOD_NOT_ALLOWED.into_response(),
    }
}
