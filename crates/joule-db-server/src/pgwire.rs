//! PostgreSQL Wire Protocol v3 Implementation
//!
//! Enables JouleDB to accept connections from any PostgreSQL-compatible client
//! (psql, pgAdmin, JDBC, libpq, SQLAlchemy, Prisma, etc.).
//!
//! ## Protocol Overview
//!
//! PostgreSQL wire protocol v3 uses length-prefixed messages:
//!
//! ```text
//! Frontend (client) → Backend (server):
//!   Startup: [Length(4)] [Version(4)] [key=val\0 pairs] [\0]
//!   Query:   ['Q'] [Length(4)] [sql\0]
//!   Parse:   ['P'] [Length(4)] [name\0] [sql\0] [param_count(2)] [oid...]
//!   Bind:    ['B'] [Length(4)] [portal\0] [stmt\0] [formats] [values] [result_formats]
//!   Execute: ['E'] [Length(4)] [portal\0] [max_rows(4)]
//!   Sync:    ['S'] [Length(4=4)]
//!
//! Backend (server) → Frontend (client):
//!   AuthOk:          ['R'] [Length(4)] [0(4)]
//!   ParameterStatus: ['S'] [Length(4)] [key\0] [value\0]
//!   ReadyForQuery:   ['Z'] [Length(4)] [status(1)]  // 'I'=idle, 'T'=in_tx, 'E'=error
//!   RowDescription:  ['T'] [Length(4)] [num_fields(2)] [field...]
//!   DataRow:         ['D'] [Length(4)] [num_cols(2)] [col_len(4) col_data...]
//!   CommandComplete: ['C'] [Length(4)] [tag\0]
//!   ErrorResponse:   ['E'] [Length(4)] [field_type(1) value\0]... [\0]
//! ```

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader, BufWriter};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Notify, Semaphore};

use crate::query::{QueryErrorResponse, QueryExecutor, QueryRequest, QueryResponse};

// Protocol version 3.0
const PROTOCOL_VERSION_3: i32 = 196608; // (3 << 16) | 0
// Maximum PgWire message body size (256 MB) — prevents OOM from malicious clients
const MAX_PGWIRE_MESSAGE_SIZE: usize = 256 * 1024 * 1024;
// Idle connection timeout — drop connections with no activity (5 minutes)
const IDLE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);
// SSL request magic number
const SSL_REQUEST: i32 = 80877103;
// GSSAPI encryption request magic number (PostgreSQL 12+ libpq default on macOS/Kerberos)
const GSSENC_REQUEST: i32 = 80877104;
// Cancel request magic number
const CANCEL_REQUEST: i32 = 80877102;

/// PostgreSQL wire protocol server configuration
#[derive(Clone)]
pub struct PgWireConfig {
    /// Bind address (e.g., "0.0.0.0:5433")
    pub bind_addr: String,
    /// Maximum concurrent connections
    pub max_connections: usize,
    /// Connection timeout in seconds
    pub connection_timeout_secs: u64,
    /// Server version string reported to clients
    pub server_version: String,
    /// Whether authentication is required
    pub auth_enabled: bool,
    /// Password for cleartext authentication (when auth_enabled, fallback)
    pub auth_password: Option<String>,
    /// RBAC manager for per-user SCRAM-SHA-256 authentication
    pub rbac_manager: Option<std::sync::Arc<crate::rbac::RBACManager>>,
    /// Query timeout in milliseconds (0 = no timeout)
    pub query_timeout_ms: u64,
    /// TLS acceptor for SSL connections (behind `tls` feature flag)
    #[cfg(feature = "tls")]
    pub tls_acceptor: Option<tokio_rustls::TlsAcceptor>,
    /// Require TLS — reject plaintext connections
    #[cfg(feature = "tls")]
    pub require_tls: bool,
}

impl std::fmt::Debug for PgWireConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PgWireConfig")
            .field("bind_addr", &self.bind_addr)
            .field("max_connections", &self.max_connections)
            .field("auth_enabled", &self.auth_enabled)
            .field("auth_password", &self.auth_password.as_ref().map(|_| "***"))
            .finish()
    }
}

impl Default for PgWireConfig {
    fn default() -> Self {
        Self {
            bind_addr: "0.0.0.0:5433".to_string(),
            max_connections: 256,
            connection_timeout_secs: 300,
            server_version: concat!("16.0.0 JouleDB ", env!("CARGO_PKG_VERSION")).to_string(),
            auth_enabled: false,
            auth_password: None,
            rbac_manager: None,
            query_timeout_ms: 0,
            #[cfg(feature = "tls")]
            tls_acceptor: None,
            #[cfg(feature = "tls")]
            require_tls: false,
        }
    }
}

/// Statistics for the pgwire server
#[derive(Debug, Default)]
pub struct PgWireStats {
    pub connections_accepted: AtomicU64,
    pub connections_active: AtomicU64,
    pub queries_executed: AtomicU64,
    pub bytes_received: AtomicU64,
    pub bytes_sent: AtomicU64,
    pub errors: AtomicU64,
}

impl PgWireStats {
    pub fn snapshot(&self) -> PgWireStatsSnapshot {
        PgWireStatsSnapshot {
            connections_accepted: self.connections_accepted.load(Ordering::Relaxed),
            connections_active: self.connections_active.load(Ordering::Relaxed),
            queries_executed: self.queries_executed.load(Ordering::Relaxed),
            bytes_received: self.bytes_received.load(Ordering::Relaxed),
            bytes_sent: self.bytes_sent.load(Ordering::Relaxed),
            errors: self.errors.load(Ordering::Relaxed),
        }
    }
}

#[derive(Debug, Clone)]
pub struct PgWireStatsSnapshot {
    pub connections_accepted: u64,
    pub connections_active: u64,
    pub queries_executed: u64,
    pub bytes_received: u64,
    pub bytes_sent: u64,
    pub errors: u64,
}

/// PostgreSQL wire protocol server
pub struct PgWireServer {
    config: PgWireConfig,
    executor: Arc<dyn QueryExecutor>,
    stats: Arc<PgWireStats>,
    shutdown: Arc<Notify>,
    connection_semaphore: Arc<Semaphore>,
}

impl PgWireServer {
    pub fn new<E: QueryExecutor + 'static>(config: PgWireConfig, executor: Arc<E>) -> Self {
        let max_connections = config.max_connections;
        Self {
            config,
            executor: executor as Arc<dyn QueryExecutor>,
            stats: Arc::new(PgWireStats::default()),
            shutdown: Arc::new(Notify::new()),
            connection_semaphore: Arc::new(Semaphore::new(max_connections)),
        }
    }

    pub fn from_dyn(config: PgWireConfig, executor: Arc<dyn QueryExecutor>) -> Self {
        let max_connections = config.max_connections;
        Self {
            config,
            executor,
            stats: Arc::new(PgWireStats::default()),
            shutdown: Arc::new(Notify::new()),
            connection_semaphore: Arc::new(Semaphore::new(max_connections)),
        }
    }

    pub fn stats(&self) -> &Arc<PgWireStats> {
        &self.stats
    }

    /// Signal the server to shut down
    pub fn shutdown(&self) {
        self.shutdown.notify_waiters();
    }

    /// Run the pgwire server
    pub async fn run(&self) -> Result<(), PgWireError> {
        let listener = TcpListener::bind(&self.config.bind_addr)
            .await
            .map_err(|e| PgWireError::Io(e.to_string()))?;

        tracing::info!("PgWire server listening on {}", self.config.bind_addr);

        loop {
            tokio::select! {
                accept_result = listener.accept() => {
                    match accept_result {
                        Ok((stream, addr)) => {
                            self.stats.connections_accepted.fetch_add(1, Ordering::Relaxed);

                            let permit = match self.connection_semaphore.clone().try_acquire_owned() {
                                Ok(permit) => permit,
                                Err(_) => {
                                    tracing::warn!("Max connections reached, rejecting {}", addr);
                                    continue;
                                }
                            };

                            self.stats.connections_active.fetch_add(1, Ordering::Relaxed);
                            let executor = self.executor.clone();
                            let stats = self.stats.clone();
                            let config = self.config.clone();

                            tokio::spawn(async move {
                                if let Err(e) = handle_connection(stream, executor, &config, &stats).await {
                                    tracing::debug!("Connection error from {}: {}", addr, e);
                                    stats.errors.fetch_add(1, Ordering::Relaxed);
                                }
                                stats.connections_active.fetch_sub(1, Ordering::Relaxed);
                                drop(permit);
                            });
                        }
                        Err(e) => {
                            tracing::error!("Accept error: {}", e);
                        }
                    }
                }
                _ = self.shutdown.notified() => {
                    tracing::info!("PgWire server shutting down");
                    break;
                }
            }
        }

        Ok(())
    }
}

/// Handle a single client connection through the full protocol lifecycle
async fn handle_connection(
    mut stream: TcpStream,
    executor: Arc<dyn QueryExecutor>,
    config: &PgWireConfig,
    stats: &PgWireStats,
) -> Result<(), PgWireError> {
    stream.set_nodelay(true).ok();

    // Phase 0: Check for GSSAPI / SSL negotiation requests before splitting the stream
    // Read first 8 bytes: length(4) + version/code(4). Clients (e.g. libpq) may send
    // GSSENCRequest (80877104) followed by SSLRequest (80877103) before StartupMessage.
    let mut initial = [0u8; 8];
    let mut version = 0i32;
    for _ in 0..3 {
        stream
            .read_exact(&mut initial)
            .await
            .map_err(|e| PgWireError::Io(e.to_string()))?;
        version = i32::from_be_bytes([initial[4], initial[5], initial[6], initial[7]]);
        if version == GSSENC_REQUEST {
            stream
                .write_all(&[b'N'])
                .await
                .map_err(|e| PgWireError::Io(e.to_string()))?;
            stream
                .flush()
                .await
                .map_err(|e| PgWireError::Io(e.to_string()))?;
            continue;
        }
        break;
    }

    if version == SSL_REQUEST {
        #[cfg(feature = "tls")]
        if let Some(ref tls_acceptor) = config.tls_acceptor {
            // Accept SSL: send 'S', then do TLS handshake
            stream
                .write_all(&[b'S'])
                .await
                .map_err(|e| PgWireError::Io(e.to_string()))?;
            stream
                .flush()
                .await
                .map_err(|e| PgWireError::Io(e.to_string()))?;

            let tls_stream = tls_acceptor
                .accept(stream)
                .await
                .map_err(|e| PgWireError::Io(format!("TLS handshake failed: {}", e)))?;

            let (tls_reader, tls_writer) = tokio::io::split(tls_stream);
            return handle_connection_inner(
                BufReader::with_capacity(65_536, tls_reader),
                BufWriter::with_capacity(65_536, tls_writer),
                executor,
                config,
                stats,
                None,
            )
            .await;
        }

        // No TLS configured: decline SSL, read real startup
        stream
            .write_all(&[b'N'])
            .await
            .map_err(|e| PgWireError::Io(e.to_string()))?;
        stream
            .flush()
            .await
            .map_err(|e| PgWireError::Io(e.to_string()))?;

        // Client will send a new startup message
        let (reader, writer) = stream.into_split();
        return handle_connection_inner(
            BufReader::with_capacity(65_536, reader),
            BufWriter::with_capacity(65_536, writer),
            executor,
            config,
            stats,
            None,
        )
        .await;
    }

    // Not an SSL request — it's a regular startup message
    // If TLS is required, reject plaintext connections
    #[cfg(feature = "tls")]
    if config.require_tls {
        tracing::warn!("PgWire: Rejecting plaintext connection (require_tls=true)");
        // Send an error response and close
        let (_, mut writer) = stream.into_split();
        let error_msg = "SSL required: plaintext connections are not allowed";
        if let Err(e) = write_error_response(&mut writer, "FATAL", error_msg).await {
            tracing::error!("PgWire: Failed to send TLS-required error: {}", e);
        }
        return Err(PgWireError::Protocol(
            "TLS required but client connected without SSL".into(),
        ));
    }

    // Pass the already-read 8 bytes as prefix
    let (reader, writer) = stream.into_split();
    handle_connection_inner(
        BufReader::with_capacity(65_536, reader),
        BufWriter::with_capacity(65_536, writer),
        executor,
        config,
        stats,
        Some(initial),
    )
    .await
}

/// Inner connection handler, generic over stream type
async fn handle_connection_inner<R, W>(
    mut reader: BufReader<R>,
    mut writer: W,
    executor: Arc<dyn QueryExecutor>,
    config: &PgWireConfig,
    stats: &PgWireStats,
    startup_prefix: Option<[u8; 8]>,
) -> Result<(), PgWireError>
where
    R: tokio::io::AsyncRead + Unpin,
    W: tokio::io::AsyncWrite + Unpin,
{
    // Phase 1: Startup handshake
    let params =
        startup_handshake_with_prefix(&mut reader, &mut writer, config, startup_prefix).await?;

    // Phase 2: Main query loop with connection state
    let user_id = params
        .get("user")
        .cloned()
        .unwrap_or_else(|| "anonymous".to_string());
    let mut conn_state = ConnectionState::with_user(user_id.clone(), config.auth_enabled);

    // Load actual roles from RBAC if available
    if let Some(ref rbac) = config.rbac_manager {
        if let Ok(user) = rbac.get_user(&user_id) {
            conn_state.roles = user.roles.iter().cloned().collect();
        }
    }

    // Per PostgreSQL Frontend/Backend Protocol §55.2.3: when an error occurs
    // during an Extended Query Protocol message (`P`/`B`/`D`/`E`), discard
    // subsequent pipelined extended messages until the next `Sync` (`S`).
    let mut discard_until_sync = false;
    // Reusable per-connection frame buffer (`0` heap allocs across `Q`/`P`/`B`/`D`/`E`/`S`/`C`/`H`!)
    let mut frame_buf: Vec<u8> = Vec::with_capacity(512);

    loop {
        if frame_buf.capacity() > 65_536 {
            frame_buf.shrink_to(1024);
        }
        // Zero-timer, zero-async fast path when pipelined messages are already buffered in RAM!
        // Skips 16+ `tokio::time::timeout` timer-wheel registrations + `clock_gettime` syscalls
        // per Extended Pipeline transaction (`P`/`B`/`D`/`E`x4 + `S`).
        let (msg_type, length) = {
            let rbuf = reader.buffer();
            if rbuf.len() >= 5 {
                let mt = rbuf[0];
                let len = i32::from_be_bytes([rbuf[1], rbuf[2], rbuf[3], rbuf[4]]) as usize;
                AsyncBufReadExt::consume(&mut reader, 5);
                (mt, len)
            } else {
                let mt =
                    match tokio::time::timeout(IDLE_TIMEOUT, AsyncReadExt::read_u8(&mut reader))
                        .await
                    {
                        Ok(Ok(b)) => b,
                        Ok(Err(_)) => break, // Client disconnected
                        Err(_) => break,     // Idle timeout — reclaim connection slot
                    };
                let len = AsyncReadExt::read_i32(&mut reader)
                    .await
                    .map_err(|e| PgWireError::Io(e.to_string()))?
                    as usize;
                (mt, len)
            }
        };

        if length < 4 {
            return Err(PgWireError::Protocol("Invalid message length".into()));
        }

        let body_len = length - 4;

        // Reject oversized messages to prevent OOM from malicious clients
        if body_len > MAX_PGWIRE_MESSAGE_SIZE {
            write_error_response(
                &mut writer,
                "08P01",
                &format!(
                    "Message too large: {} bytes (max {})",
                    body_len, MAX_PGWIRE_MESSAGE_SIZE
                ),
            )
            .await?;
            return Err(PgWireError::Protocol(format!(
                "Message size {} exceeds maximum {}",
                body_len, MAX_PGWIRE_MESSAGE_SIZE
            )));
        }

        if discard_until_sync && matches!(msg_type, b'P' | b'B' | b'D' | b'E' | b'C' | b'H') {
            if body_len > 0 {
                read_frame_body(&mut reader, &mut frame_buf, body_len).await?;
            }
            stats
                .bytes_received
                .fetch_add(body_len as u64 + 5, Ordering::Relaxed);
            continue;
        }

        match msg_type {
            b'Q' => {
                discard_until_sync = false;
                // Simple Query
                read_frame_body(&mut reader, &mut frame_buf, body_len).await?;
                stats
                    .bytes_received
                    .fetch_add(body_len as u64 + 5, Ordering::Relaxed);

                // Strip null terminator & trim without intermediate String allocs when UTF-8
                let raw_slice = &frame_buf[..frame_buf.len().saturating_sub(1)];
                let sql: std::borrow::Cow<'_, str> = match std::str::from_utf8(raw_slice) {
                    Ok(s) => std::borrow::Cow::Borrowed(s.trim()),
                    Err(_) => std::borrow::Cow::Owned(
                        String::from_utf8_lossy(raw_slice).trim().to_string(),
                    ),
                };

                if sql.is_empty() {
                    write_empty_query_response(&mut writer).await?;
                } else if let Some(copy) = parse_copy(&sql) {
                    let timeout = (config.query_timeout_ms > 0).then_some(config.query_timeout_ms);
                    handle_copy(
                        copy,
                        &mut reader,
                        &mut writer,
                        &executor,
                        &mut conn_state,
                        timeout,
                    )
                    .await?;
                } else {
                    let timeout = if config.query_timeout_ms > 0 {
                        Some(config.query_timeout_ms)
                    } else {
                        None
                    };
                    execute_and_write(
                        &sql,
                        &executor,
                        &mut writer,
                        stats,
                        &mut conn_state,
                        timeout,
                    )
                    .await?;
                }

                // ReadyForQuery with current transaction status
                write_ready_for_query(&mut writer, conn_state.transaction_status).await?;
                let rbuf = reader.buffer();
                let next_complete = if rbuf.len() >= 5 {
                    let nlen = u32::from_be_bytes([rbuf[1], rbuf[2], rbuf[3], rbuf[4]]) as usize;
                    nlen >= 4 && rbuf.len() >= 1 + nlen
                } else {
                    false
                };
                if !next_complete {
                    writer
                        .flush()
                        .await
                        .map_err(|e| PgWireError::Io(e.to_string()))?;
                }
            }

            b'P' => {
                // Parse (Extended Query) — zero-alloc fast slot for unnamed statements (`""`)!
                read_frame_body(&mut reader, &mut frame_buf, body_len).await?;
                let body = &frame_buf[..];
                stats
                    .bytes_received
                    .fetch_add(body_len as u64 + 5, Ordering::Relaxed);

                let (stmt_name_cow, offset) = extract_cstring_cow(body, 0);
                let (sql_cow, offset2) = extract_cstring_cow(body, offset);
                let param_count = if offset2 + 2 <= body.len() {
                    i16::from_be_bytes([body[offset2], body[offset2 + 1]]) as usize
                } else {
                    0
                };

                let mut has_custom_oid = false;
                for k in 0..param_count {
                    let o = offset2 + 2 + k * 4;
                    if o + 4 > body.len() {
                        break;
                    }
                    let declared_oid =
                        i32::from_be_bytes([body[o], body[o + 1], body[o + 2], body[o + 3]]);
                    if declared_oid != 0 {
                        has_custom_oid = true;
                        break;
                    }
                }

                let plan: Arc<CachedDescribePlan> =
                    if let Some(cached) = conn_state.describe_cache.get(sql_cow.as_ref()) {
                        Arc::clone(cached)
                    } else {
                        let d = executor
                            .describe_query(sql_cow.as_ref())
                            .unwrap_or_else(|| (Vec::new(), None));
                        let built = Arc::new(build_cached_describe_plan(sql_cow.as_ref(), d.0, d.1));
                        if conn_state.describe_cache.len() >= 256 {
                            conn_state.describe_cache.clear();
                        }
                        conn_state
                            .describe_cache
                            .insert(sql_cow.as_ref().to_string(), Arc::clone(&built));
                        built
                    };

                if stmt_name_cow.is_empty() && !has_custom_oid && param_count <= plan.total_params {
                    conn_state.unnamed_stmt = Some(UnnamedPreparedSlot {
                        plan,
                        custom_oids: None,
                        total_params_override: None,
                    });
                } else {
                    let mut oids = Vec::with_capacity(param_count);
                    for k in 0..param_count {
                        let o = offset2 + 2 + k * 4;
                        if o + 4 > body.len() {
                            break;
                        }
                        oids.push(i32::from_be_bytes([
                            body[o],
                            body[o + 1],
                            body[o + 2],
                            body[o + 3],
                        ]));
                    }
                    let total_params = param_count.max(oids.len()).max(plan.total_params);
                    if oids.len() < total_params {
                        oids.resize(total_params, 0);
                    }
                    for k in 0..total_params {
                        if oids[k] == 0
                            && let Some(&inferred) = plan.param_oids.get(k)
                            && inferred != 0
                        {
                            oids[k] = inferred;
                        }
                    }
                    if stmt_name_cow.is_empty() {
                        conn_state.unnamed_stmt = Some(UnnamedPreparedSlot {
                            plan,
                            custom_oids: Some(Arc::from(oids)),
                            total_params_override: Some(total_params),
                        });
                    } else {
                        let cache_name = stmt_name_cow.into_owned();
                        conn_state.param_oids.insert(cache_name.clone(), oids.clone());
                        conn_state.select_cols.insert(
                            cache_name.clone(),
                            plan.select_cols.as_ref().map(|a| a.to_vec()),
                        );
                        conn_state.named_stmts.insert(
                            cache_name.clone(),
                            UnnamedPreparedSlot {
                                plan,
                                custom_oids: if has_custom_oid {
                                    Some(Arc::from(oids))
                                } else {
                                    None
                                },
                                total_params_override: Some(total_params),
                            },
                        );
                        conn_state.prepared_statements.insert(
                            cache_name,
                            sql_cow.into_owned(),
                            total_params,
                        );
                    }
                }

                // Send ParseComplete ('1') in 1 slice write (`0` allocs)
                writer
                    .write_all(b"1\x00\x00\x00\x04")
                    .await
                    .map_err(|e| PgWireError::Io(e.to_string()))?;
            }

            b'B' => {
                // Bind — zero-alloc fast slot when binding unnamed portal `""` + unnamed statement `""`!
                read_frame_body(&mut reader, &mut frame_buf, body_len).await?;
                let body = &frame_buf[..];
                stats
                    .bytes_received
                    .fetch_add(body_len as u64 + 5, Ordering::Relaxed);

                let (portal_cow, offset) = extract_cstring_cow(body, 0);
                let (stmt_cow, mut offset) = extract_cstring_cow(body, offset);

                // Parameter format codes (0 text, 1 binary; one code applies to all)
                let mut fmt_count = 0usize;
                let mut single_param_fmt: i16 = 0;
                let mut param_formats: Vec<i16> = Vec::new();
                if offset + 2 <= body.len() {
                    let n = i16::from_be_bytes([body[offset], body[offset + 1]]) as usize;
                    offset += 2;
                    let skip = n.saturating_mul(2);
                    if offset + skip > body.len() {
                        discard_until_sync = true;
                        write_error_response(
                            &mut writer,
                            "08P01",
                            "Malformed Bind message: format codes exceed message length",
                        )
                        .await?;
                        continue;
                    }
                    fmt_count = n;
                    if n == 1 {
                        single_param_fmt = i16::from_be_bytes([body[offset], body[offset + 1]]);
                    } else if n > 1 {
                        param_formats.reserve(n);
                        for k in 0..n {
                            param_formats.push(i16::from_be_bytes([
                                body[offset + 2 * k],
                                body[offset + 2 * k + 1],
                            ]));
                        }
                    }
                    offset += skip;
                }

                let stmt_oids_ref: &[i32] = if stmt_cow.is_empty() {
                    conn_state
                        .unnamed_stmt
                        .as_ref()
                        .map(|u| {
                            u.custom_oids
                                .as_deref()
                                .unwrap_or(u.plan.param_oids.as_ref())
                        })
                        .or_else(|| conn_state.param_oids.get("").map(Vec::as_slice))
                        .unwrap_or(&[])
                } else {
                    conn_state
                        .named_stmts
                        .get(stmt_cow.as_ref())
                        .map(|u| {
                            u.custom_oids
                                .as_deref()
                                .unwrap_or(u.plan.param_oids.as_ref())
                        })
                        .or_else(|| {
                            conn_state
                                .param_oids
                                .get(stmt_cow.as_ref())
                                .map(Vec::as_slice)
                        })
                        .unwrap_or(&[])
                };

                // Parse parameter values
                let num_params = if offset + 2 <= body.len() {
                    let n = i16::from_be_bytes([body[offset], body[offset + 1]]) as usize;
                    offset += 2;
                    n
                } else {
                    0
                };
                let mut params = if num_params > 0 {
                    Vec::with_capacity(num_params)
                } else {
                    Vec::new()
                };

                for _ in 0..num_params {
                    if offset + 4 > body.len() {
                        break;
                    }
                    let param_len = i32::from_be_bytes([
                        body[offset],
                        body[offset + 1],
                        body[offset + 2],
                        body[offset + 3],
                    ]);
                    offset += 4;
                    if param_len == -1 {
                        params.push(serde_json::Value::Null);
                    } else if param_len < 0 {
                        break;
                    } else {
                        let param_len = param_len as usize;
                        if offset + param_len <= body.len() {
                            let k = params.len();
                            let fmt = match fmt_count {
                                0 => 0,
                                1 => single_param_fmt,
                                _ => param_formats.get(k).copied().unwrap_or(0),
                            };
                            let oid = stmt_oids_ref.get(k).copied().unwrap_or(0);
                            params.push(decode_param(&body[offset..offset + param_len], fmt, oid));
                            offset += param_len;
                        }
                    }
                }

                // Result-column format codes (`0` alloc when all-text `[]` or `[0]`!)
                let mut result_formats: Vec<i16> = Vec::new();
                if offset + 2 <= body.len() {
                    let n = i16::from_be_bytes([body[offset], body[offset + 1]]) as usize;
                    offset += 2;
                    if n == 1 && offset + 2 <= body.len() {
                        let f0 = i16::from_be_bytes([body[offset], body[offset + 1]]);
                        if f0 != 0 {
                            result_formats.push(f0);
                        }
                    } else if n > 1 {
                        let mut any_nonzero = false;
                        for k in 0..n {
                            if offset + 2 * k + 2 > body.len() {
                                break;
                            }
                            if i16::from_be_bytes([body[offset + 2 * k], body[offset + 2 * k + 1]])
                                != 0
                            {
                                any_nonzero = true;
                                break;
                            }
                        }
                        if any_nonzero {
                            result_formats.reserve(n);
                            for k in 0..n {
                                if offset + 2 * k + 2 > body.len() {
                                    break;
                                }
                                result_formats.push(i16::from_be_bytes([
                                    body[offset + 2 * k],
                                    body[offset + 2 * k + 1],
                                ]));
                            }
                        }
                    }
                }

                // Zero-alloc fast path whenever binding the unnamed portal `""` — covers BOTH
                // unnamed statements `""` AND named prepared statements (`_pg3_0` in `psycopg3` `prepare=True`)!
                if portal_cow.is_empty() {
                    let resolved_plan = if stmt_cow.is_empty() {
                        conn_state.unnamed_stmt.as_ref().map(|u| Arc::clone(&u.plan))
                    } else {
                        conn_state
                            .named_stmts
                            .get(stmt_cow.as_ref())
                            .map(|u| Arc::clone(&u.plan))
                    };
                    if let Some(plan) = resolved_plan {
                        conn_state.unnamed_portal = Some(UnnamedPortalSlot {
                            plan,
                            params,
                            result_formats,
                            described: None,
                            described_oids_override: None,
                        });
                        writer
                            .write_all(b"2\x00\x00\x00\x04")
                            .await
                            .map_err(|e| PgWireError::Io(e.to_string()))?;
                        continue;
                    }
                }

                // Fallback: named portal or named prepared statement
                let stmt_name = stmt_cow.into_owned();
                let portal_name = portal_cow.into_owned();
                if stmt_name.is_empty()
                    && let Some(ref ustmt) = conn_state.unnamed_stmt
                {
                    conn_state.portals.insert(
                        portal_name,
                        Portal {
                            statement_name: String::new(),
                            sql: ustmt.plan.sql_arc.as_ref().to_string(),
                            params,
                            result_formats,
                            described: None,
                            described_oids: ustmt.plan.col_oids.as_ref().map(|a| a.to_vec()),
                        },
                    );
                    writer
                        .write_all(b"2\x00\x00\x00\x04")
                        .await
                        .map_err(|e| PgWireError::Io(e.to_string()))?;
                } else if let Some(stmt) = conn_state.prepared_statements.get(&stmt_name) {
                    let sql = stmt.sql.clone();
                    let stmt_oids = conn_state
                        .select_cols
                        .get(&stmt_name)
                        .and_then(|opt| opt.as_ref().map(|v| v.iter().map(|(_, o)| *o).collect()));
                    if portal_name.is_empty() {
                        conn_state.unnamed_portal = None;
                    }
                    conn_state.portals.insert(
                        portal_name,
                        Portal {
                            statement_name: stmt_name,
                            sql,
                            params,
                            result_formats,
                            described: None,
                            described_oids: stmt_oids,
                        },
                    );
                    writer
                        .write_all(b"2\x00\x00\x00\x04")
                        .await
                        .map_err(|e| PgWireError::Io(e.to_string()))?;
                } else {
                    discard_until_sync = true;
                    write_error_response(
                        &mut writer,
                        "26000",
                        &format!("prepared statement \"{}\" does not exist", stmt_name),
                    )
                    .await?;
                }
            }

            b'D' => {
                // Describe
                read_frame_body(&mut reader, &mut frame_buf, body_len).await?;
                let body = &frame_buf[..];
                stats
                    .bytes_received
                    .fetch_add(body_len as u64 + 5, Ordering::Relaxed);

                if !body.is_empty() {
                    let describe_type = body[0]; // 'S' = statement, 'P' = portal
                    let (name_cow, _) = extract_cstring_cow(body, 1);

                    if describe_type != b'S'
                        && name_cow.is_empty()
                        && conn_state.unnamed_portal.is_some()
                    {
                        // Zero-allocation Describe fast path for unnamed portal `""`!
                        let fast_action = {
                            if let Some(ref up) = conn_state.unnamed_portal {
                                let all_bin = !up.result_formats.is_empty()
                                    && up.result_formats.iter().all(|&f| f == 1)
                                    && up
                                        .plan
                                        .select_cols
                                        .as_ref()
                                        .is_some_and(|tc| {
                                            up.result_formats.len() == 1
                                                || up.result_formats.len() == tc.len()
                                        });
                                if !up.plan.returns_rows {
                                    Some((None, None, None))
                                } else if up.result_formats.is_empty()
                                    && let Some(ref frame) = up.plan.prebuilt_text_row_desc
                                {
                                    Some((Some(Arc::clone(frame)), None, None))
                                } else if all_bin
                                    && let Some(ref bframe) = up.plan.prebuilt_bin_row_desc
                                {
                                    Some((Some(Arc::clone(bframe)), None, None))
                                } else if let Some(ref typed_cols) = up.plan.select_cols {
                                    Some((
                                        None,
                                        Some((Arc::clone(typed_cols), up.result_formats.clone())),
                                        None,
                                    ))
                                } else {
                                    let bsql = if up.params.is_empty() {
                                        up.plan.sql_arc.as_ref().to_string()
                                    } else {
                                        substitute_params(&up.plan.sql_arc, &up.params)
                                    };
                                    Some((None, None, Some((bsql, up.result_formats.clone()))))
                                }
                            } else {
                                None
                            }
                        };
                        if let Some(act) = fast_action {
                            match act {
                                (None, None, None) => {
                                    writer
                                        .write_all(b"n\x00\x00\x00\x04")
                                        .await
                                        .map_err(|e| PgWireError::Io(e.to_string()))?;
                                }
                                (Some(frame), None, None) => {
                                    writer
                                        .write_all(&frame)
                                        .await
                                        .map_err(|e| PgWireError::Io(e.to_string()))?;
                                }
                                (None, Some((typed_cols, formats)), None) => {
                                    let cnames: Vec<String> =
                                        typed_cols.iter().map(|(c, _)| c.clone()).collect();
                                    let coids: Vec<i32> =
                                        typed_cols.iter().map(|(_, o)| *o).collect();
                                    write_row_description_fmt(
                                        &mut writer,
                                        &cnames,
                                        &coids,
                                        &formats,
                                    )
                                    .await?;
                                    if let Some(ref mut up) = conn_state.unnamed_portal {
                                        up.described_oids_override = Some(coids);
                                    }
                                }
                                (None, None, Some((bsql, formats))) => {
                                    let timeout = (config.query_timeout_ms > 0)
                                        .then_some(config.query_timeout_ms);
                                    let res =
                                        run_statement(&bsql, &executor, &mut conn_state, timeout);
                                    let mut dyn_oids = None;
                                    match &res {
                                        Ok(r) => {
                                            let oids =
                                                column_oids(&r.rows, r.columns.len(), &formats);
                                            write_row_description_fmt(
                                                &mut writer,
                                                &r.columns,
                                                &oids,
                                                &formats,
                                            )
                                            .await?;
                                            dyn_oids = Some(oids);
                                        }
                                        Err(_) => write_message(&mut writer, b'n', &[]).await?,
                                    }
                                    if let Some(ref mut up) = conn_state.unnamed_portal {
                                        up.described = Some(res);
                                        if dyn_oids.is_some() {
                                            up.described_oids_override = dyn_oids;
                                        }
                                    }
                                }
                                _ => {}
                            }
                            continue;
                        }
                    }

                    if describe_type == b'S' {
                        let cached_stmt = if name_cow.is_empty() {
                            conn_state.unnamed_stmt.as_ref()
                        } else {
                            conn_state.named_stmts.get(name_cow.as_ref())
                        };
                        if let Some(ustmt) = cached_stmt {
                            let param_count = ustmt
                                .total_params_override
                                .unwrap_or(ustmt.plan.total_params);
                            let oids_slice = ustmt
                                .custom_oids
                                .as_deref()
                                .unwrap_or(ustmt.plan.param_oids.as_ref());
                            let mut pd = Vec::with_capacity(2 + param_count * 4);
                            pd.extend_from_slice(&(param_count as i16).to_be_bytes());
                            for k in 0..param_count {
                                let oid =
                                    oids_slice.get(k).copied().filter(|o| *o != 0).unwrap_or(25);
                                pd.extend_from_slice(&oid.to_be_bytes());
                            }
                            write_message(&mut writer, b't', &pd).await?;
                            if let Some(ref frame) = ustmt.plan.prebuilt_text_row_desc {
                                writer
                                    .write_all(frame)
                                    .await
                                    .map_err(|e| PgWireError::Io(e.to_string()))?;
                            } else if !ustmt.plan.returns_rows {
                                writer
                                    .write_all(b"n\x00\x00\x00\x04")
                                    .await
                                    .map_err(|e| PgWireError::Io(e.to_string()))?;
                            } else if let Some(columns) =
                                extract_select_columns(&ustmt.plan.sql_arc)
                            {
                                write_row_description(&mut writer, &columns).await?;
                            } else {
                                writer
                                    .write_all(b"n\x00\x00\x00\x04")
                                    .await
                                    .map_err(|e| PgWireError::Io(e.to_string()))?;
                            }
                            continue;
                        }
                        let name = name_cow.into_owned();
                        // Describe Statement — send ParameterDescription + RowDescription
                        let param_count = conn_state
                            .prepared_statements
                            .get(&name)
                            .map(|s| s.param_count.max(count_placeholders(&s.sql)))
                            .unwrap_or(0);
                        let declared = conn_state
                            .param_oids
                            .get(&name)
                            .cloned()
                            .unwrap_or_default();
                        let mut pd = Vec::new();
                        pd.extend_from_slice(&(param_count as i16).to_be_bytes());
                        for k in 0..param_count {
                            let oid = declared.get(k).copied().filter(|o| *o != 0).unwrap_or(25);
                            pd.extend_from_slice(&oid.to_be_bytes());
                        }
                        write_message(&mut writer, b't', &pd).await?;
                        if let Some(Some(typed_cols)) = conn_state.select_cols.get(&name) {
                            let cnames: Vec<String> =
                                typed_cols.iter().map(|(c, _)| c.clone()).collect();
                            let coids: Vec<i32> = typed_cols.iter().map(|(_, o)| *o).collect();
                            write_row_description_fmt(&mut writer, &cnames, &coids, &[]).await?;
                        } else if matches!(conn_state.select_cols.get(&name), Some(None))
                            && conn_state
                                .prepared_statements
                                .get(&name)
                                .is_some_and(|s| !returns_rows(&s.sql))
                        {
                            write_message(&mut writer, b'n', &[]).await?;
                        } else {
                            let cols = conn_state
                                .prepared_statements
                                .get(&name)
                                .and_then(|s| extract_select_columns(&s.sql));
                            if let Some(columns) = cols {
                                write_row_description(&mut writer, &columns).await?;
                            } else {
                                write_message(&mut writer, b'n', &[]).await?;
                            }
                        }
                    } else {
                        let name = name_cow.into_owned();
                        let row_portal = conn_state.portals.get(&name).and_then(|p| {
                            returns_rows(&p.sql).then(|| {
                                let static_cols = conn_state
                                    .select_cols
                                    .get(&p.statement_name)
                                    .and_then(|opt| opt.clone());
                                (
                                    p.statement_name.clone(),
                                    p.sql.clone(),
                                    p.result_formats.clone(),
                                    static_cols,
                                )
                            })
                        });
                        match row_portal {
                            Some((stmt_key, raw_sql, formats, pre_static)) => {
                                let static_cols = pre_static.or_else(|| {
                                    let desc =
                                        executor.describe_query(&raw_sql).and_then(|(_, sc)| sc);
                                    if desc.is_some() && !stmt_key.is_empty() {
                                        conn_state
                                            .select_cols
                                            .insert(stmt_key.clone(), desc.clone());
                                    }
                                    desc
                                });
                                if let Some(typed_cols) = static_cols {
                                    let cnames: Vec<String> =
                                        typed_cols.iter().map(|(c, _)| c.clone()).collect();
                                    let coids: Vec<i32> =
                                        typed_cols.iter().map(|(_, o)| *o).collect();
                                    write_row_description_fmt(
                                        &mut writer,
                                        &cnames,
                                        &coids,
                                        &formats,
                                    )
                                    .await?;
                                    if let Some(p) = conn_state.portals.get_mut(&name) {
                                        p.described_oids = Some(coids);
                                    }
                                } else {
                                    let sql = conn_state
                                        .portals
                                        .get(&name)
                                        .map(bound_sql)
                                        .unwrap_or(raw_sql);
                                    let timeout = (config.query_timeout_ms > 0)
                                        .then_some(config.query_timeout_ms);
                                    let res =
                                        run_statement(&sql, &executor, &mut conn_state, timeout);
                                    let mut dyn_oids = None;
                                    match &res {
                                        Ok(r) => {
                                            let oids =
                                                column_oids(&r.rows, r.columns.len(), &formats);
                                            write_row_description_fmt(
                                                &mut writer,
                                                &r.columns,
                                                &oids,
                                                &formats,
                                            )
                                            .await?;
                                            dyn_oids = Some(oids);
                                        }
                                        Err(_) => write_message(&mut writer, b'n', &[]).await?,
                                    }
                                    if let Some(p) = conn_state.portals.get_mut(&name) {
                                        p.described = Some(res);
                                        if dyn_oids.is_some() {
                                            p.described_oids = dyn_oids;
                                        }
                                    }
                                }
                            }
                            None => {
                                writer
                                    .write_all(b"n\x00\x00\x00\x04")
                                    .await
                                    .map_err(|e| PgWireError::Io(e.to_string()))?;
                            }
                        }
                    }
                } else {
                    write_message(&mut writer, b'n', &[]).await?;
                }
            }

            b'E' => {
                // Execute — zero-alloc unnamed portal `""` fast path!
                read_frame_body(&mut reader, &mut frame_buf, body_len).await?;
                stats
                    .bytes_received
                    .fetch_add(body_len as u64 + 5, Ordering::Relaxed);

                let (portal_cow, max_rows_off) = extract_cstring_cow(&frame_buf, 0);
                let max_rows = if max_rows_off + 4 <= frame_buf.len() {
                    i32::from_be_bytes([
                        frame_buf[max_rows_off],
                        frame_buf[max_rows_off + 1],
                        frame_buf[max_rows_off + 2],
                        frame_buf[max_rows_off + 3],
                    ])
                } else {
                    0
                };

                if portal_cow.is_empty() && conn_state.unnamed_portal.is_some() {
                    let up = if max_rows == 0 {
                        conn_state.unnamed_portal.take()
                    } else {
                        conn_state
                            .unnamed_portal
                            .as_mut()
                            .map(|p| UnnamedPortalSlot {
                                plan: p.plan.clone(),
                                params: p.params.clone(),
                                result_formats: p.result_formats.clone(),
                                described: p.described.take(),
                                described_oids_override: p.described_oids_override.clone(),
                            })
                    };
                    if let Some(up) = up {
                        let timeout =
                            (config.query_timeout_ms > 0).then_some(config.query_timeout_ms);
                        let sql_str: &str = up.plan.sql_arc.as_ref();
                        let is_copy_prefix = sql_str
                            .trim_start()
                            .get(..5)
                            .is_some_and(|p| p.eq_ignore_ascii_case("COPY "));
                        if is_copy_prefix {
                            let sql = substitute_params(sql_str, &up.params);
                            if let Some(copy) = parse_copy(&sql) {
                                handle_copy(
                                    copy,
                                    &mut reader,
                                    &mut writer,
                                    &executor,
                                    &mut conn_state,
                                    timeout,
                                )
                                .await?;
                                continue;
                            }
                        }
                        stats.queries_executed.fetch_add(1, Ordering::Relaxed);
                        let res = match up.described {
                            Some(r) => r,
                            None if up.params.is_empty() => {
                                run_statement_async(sql_str, &executor, &mut conn_state, timeout)
                                    .await
                            }
                            None => run_statement_with_args_owned(
                                sql_str,
                                up.params,
                                &executor,
                                &mut conn_state,
                                timeout,
                            ),
                        };
                        if res.is_err() {
                            discard_until_sync = true;
                        }
                        let oids_ref: Option<&[i32]> = up
                            .described_oids_override
                            .as_deref()
                            .or_else(|| up.plan.col_oids.as_deref());
                        write_statement_result(
                            sql_str,
                            res,
                            &mut writer,
                            stats,
                            &mut conn_state,
                            false,
                            &up.result_formats,
                            oids_ref,
                        )
                        .await?;
                        continue;
                    }
                }

                let portal_name = portal_cow.into_owned();
                // Named portal or fallback unnamed portal in `conn_state.portals`
                let taken_or_cloned = if portal_name.is_empty() && max_rows == 0 {
                    conn_state.portals.remove("").map(|p| {
                        (
                            p.sql,
                            p.params,
                            p.result_formats,
                            p.described,
                            p.described_oids,
                        )
                    })
                } else {
                    conn_state.portals.get_mut(&portal_name).map(|p| {
                        (
                            p.sql.clone(),
                            p.params.clone(),
                            p.result_formats.clone(),
                            p.described.take(),
                            p.described_oids.clone(),
                        )
                    })
                };

                if let Some((raw_sql, portal_params, formats, cached, portal_oids)) =
                    taken_or_cloned
                {
                    let timeout = if config.query_timeout_ms > 0 {
                        Some(config.query_timeout_ms)
                    } else {
                        None
                    };
                    let is_copy_prefix = raw_sql
                        .trim_start()
                        .get(..5)
                        .is_some_and(|p| p.eq_ignore_ascii_case("COPY "));
                    if is_copy_prefix {
                        let sql = substitute_params(&raw_sql, &portal_params);
                        if let Some(copy) = parse_copy(&sql) {
                            handle_copy(
                                copy,
                                &mut reader,
                                &mut writer,
                                &executor,
                                &mut conn_state,
                                timeout,
                            )
                            .await?;
                            continue;
                        }
                    }
                    stats.queries_executed.fetch_add(1, Ordering::Relaxed);
                    let mut cmd_tag_lead = [0u8; 32];
                    let raw_trim = raw_sql.trim_start().as_bytes();
                    let clen = raw_trim.len().min(cmd_tag_lead.len());
                    cmd_tag_lead[..clen].copy_from_slice(&raw_trim[..clen]);
                    let cmd_tag_hint = std::str::from_utf8(&cmd_tag_lead[..clen]).unwrap_or("");
                    let res = match cached {
                        Some(r) => r,
                        None if portal_params.is_empty() => {
                            run_statement_async(&raw_sql, &executor, &mut conn_state, timeout).await
                        }
                        None => run_statement_owned_sql_and_args(
                            raw_sql,
                            portal_params,
                            &executor,
                            &mut conn_state,
                            timeout,
                        ),
                    };
                    if res.is_err() {
                        discard_until_sync = true;
                    }
                    write_statement_result(
                        cmd_tag_hint,
                        res,
                        &mut writer,
                        stats,
                        &mut conn_state,
                        false,
                        &formats,
                        portal_oids.as_deref(),
                    )
                    .await?;
                } else {
                    discard_until_sync = true;
                    write_error_response(
                        &mut writer,
                        "34000",
                        &format!("portal \"{}\" does not exist", portal_name),
                    )
                    .await?;
                }
            }

            b'S' => {
                // Sync — marks end of extended query protocol message group
                discard_until_sync = false;
                if body_len > 0 {
                    read_frame_body(&mut reader, &mut frame_buf, body_len).await?;
                }
                stats
                    .bytes_received
                    .fetch_add(body_len as u64 + 5, Ordering::Relaxed);

                if conn_state.transaction_status == b'E' && !conn_state.in_explicit_transaction {
                    conn_state.transaction_status = b'I';
                }
                write_ready_for_query(&mut writer, conn_state.transaction_status).await?;
                let rbuf = reader.buffer();
                let next_complete = if rbuf.len() >= 5 {
                    let nlen = u32::from_be_bytes([rbuf[1], rbuf[2], rbuf[3], rbuf[4]]) as usize;
                    nlen >= 4 && rbuf.len() >= 1 + nlen
                } else {
                    false
                };
                if !next_complete {
                    writer
                        .flush()
                        .await
                        .map_err(|e| PgWireError::Io(e.to_string()))?;
                }
            }

            b'C' => {
                // Close — destroy a prepared statement or portal
                read_frame_body(&mut reader, &mut frame_buf, body_len).await?;
                if !frame_buf.is_empty() {
                    let close_type = frame_buf[0];
                    let (cname, _) = extract_cstring_cow(&frame_buf, 1);
                    if close_type == b'S' {
                        if cname.is_empty() {
                            conn_state.unnamed_stmt = None;
                        } else {
                            conn_state.named_stmts.remove(cname.as_ref());
                        }
                        conn_state.prepared_statements.remove(cname.as_ref());
                        conn_state.param_oids.remove(cname.as_ref());
                        conn_state.select_cols.remove(cname.as_ref());
                    } else if close_type == b'P' {
                        if cname.is_empty() {
                            conn_state.unnamed_portal = None;
                        }
                        conn_state.portals.remove(cname.as_ref());
                    }
                }
                stats
                    .bytes_received
                    .fetch_add(body_len as u64 + 5, Ordering::Relaxed);
                // Send CloseComplete ('3')
                writer
                    .write_all(b"3\x00\x00\x00\x04")
                    .await
                    .map_err(|e| PgWireError::Io(e.to_string()))?;
            }

            b'H' => {
                if body_len > 0 {
                    read_frame_body(&mut reader, &mut frame_buf, body_len).await?;
                }
                stats
                    .bytes_received
                    .fetch_add(body_len as u64 + 5, Ordering::Relaxed);
                if reader.buffer().is_empty() {
                    writer
                        .flush()
                        .await
                        .map_err(|e| PgWireError::Io(e.to_string()))?;
                }
            }

            b'X' => {
                // Terminate
                break;
            }

            other => {
                // Skip unknown messages
                if body_len > 0 {
                    read_frame_body(&mut reader, &mut frame_buf, body_len).await?;
                }
                tracing::debug!("Unknown message type: {}", other as char);
            }
        }
    }

    Ok(())
}

/// Perform the startup handshake
async fn startup_handshake<R, W>(
    reader: &mut R,
    writer: &mut W,
    config: &PgWireConfig,
) -> Result<HashMap<String, String>, PgWireError>
where
    R: AsyncReadExt + Unpin,
    W: AsyncWriteExt + Unpin,
{
    // Read startup message length
    let length = reader
        .read_i32()
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))? as usize;

    if length < 8 || length > 10000 {
        return Err(PgWireError::Protocol(
            "Invalid startup message length".into(),
        ));
    }

    // Read version
    let version = reader
        .read_i32()
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;

    // Handle SSL or GSSAPI encryption negotiation request
    if version == SSL_REQUEST || version == GSSENC_REQUEST {
        // Decline SSL/GSSAPI (send 'N')
        writer
            .write_u8(b'N')
            .await
            .map_err(|e| PgWireError::Io(e.to_string()))?;
        writer
            .flush()
            .await
            .map_err(|e| PgWireError::Io(e.to_string()))?;

        // Now read the real startup message
        return Box::pin(startup_handshake(reader, writer, config)).await;
    }

    // Handle cancel request — per PostgreSQL protocol, cancel requests arrive on
    // a separate temporary connection that should be silently closed after processing.
    if version == CANCEL_REQUEST {
        let mut _body = vec![0u8; length - 8];
        reader
            .read_exact(&mut _body)
            .await
            .map_err(|e| PgWireError::Io(e.to_string()))?;
        // Silently close the connection (cancel requests don't get responses)
        return Ok(HashMap::new());
    }

    if version != PROTOCOL_VERSION_3 {
        return Err(PgWireError::Protocol(format!(
            "Unsupported protocol version: {}.{}",
            version >> 16,
            version & 0xFFFF
        )));
    }

    // Read startup parameters (key=val\0 pairs, terminated by \0)
    let remaining = length - 8;
    let mut body = vec![0u8; remaining];
    reader
        .read_exact(&mut body)
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;

    let mut params = HashMap::new();
    let mut i = 0;
    while i < body.len() {
        if body[i] == 0 {
            break;
        }
        // Read key
        let key_start = i;
        while i < body.len() && body[i] != 0 {
            i += 1;
        }
        let key = String::from_utf8_lossy(&body[key_start..i]).to_string();
        i += 1; // skip null

        // Read value
        let val_start = i;
        while i < body.len() && body[i] != 0 {
            i += 1;
        }
        let val = String::from_utf8_lossy(&body[val_start..i]).to_string();
        i += 1; // skip null

        params.insert(key, val);
    }

    // Authentication phase
    if config.auth_enabled {
        let username = params.get("user").cloned().unwrap_or_default();

        // Try SCRAM-SHA-256 first if RBAC manager has credentials for this user
        let scram_creds = config
            .rbac_manager
            .as_ref()
            .and_then(|rbac| get_user_scram_credentials(rbac, &username));

        if let Some(ref creds) = scram_creds {
            // SCRAM-SHA-256 authentication
            do_scram_auth(reader, writer, creds).await?;
        } else if let Some(ref expected_password) = config.auth_password {
            // Fallback: cleartext password authentication
            // Send AuthenticationCleartextPassword (R message, type=3)
            let mut auth_cleartext = Vec::with_capacity(8);
            auth_cleartext.extend_from_slice(&8i32.to_be_bytes()); // length
            auth_cleartext.extend_from_slice(&3i32.to_be_bytes()); // auth type 3 = cleartext
            writer
                .write_u8(b'R')
                .await
                .map_err(|e| PgWireError::Io(e.to_string()))?;
            writer
                .write_all(&auth_cleartext)
                .await
                .map_err(|e| PgWireError::Io(e.to_string()))?;
            writer
                .flush()
                .await
                .map_err(|e| PgWireError::Io(e.to_string()))?;

            // Read PasswordMessage: 'p' + length(4) + password\0
            let msg_type = reader
                .read_u8()
                .await
                .map_err(|e| PgWireError::Io(e.to_string()))?;
            if msg_type != b'p' {
                write_error_response(writer, "28P01", "Expected password message").await?;
                return Err(PgWireError::Auth("Expected password message".into()));
            }
            let pw_length = reader
                .read_i32()
                .await
                .map_err(|e| PgWireError::Io(e.to_string()))? as usize;
            if pw_length < 5 || pw_length > 1024 {
                write_error_response(writer, "28P01", "Invalid password message length").await?;
                return Err(PgWireError::Auth("Invalid password message length".into()));
            }
            let mut pw_body = vec![0u8; pw_length - 4];
            reader
                .read_exact(&mut pw_body)
                .await
                .map_err(|e| PgWireError::Io(e.to_string()))?;
            // Strip null terminator
            let password =
                String::from_utf8_lossy(&pw_body[..pw_body.len().saturating_sub(1)]).to_string();

            if password != *expected_password || expected_password.is_empty() {
                write_error_response(writer, "28P01", "password authentication failed").await?;
                writer
                    .flush()
                    .await
                    .map_err(|e| PgWireError::Io(e.to_string()))?;
                return Err(PgWireError::Auth("password authentication failed".into()));
            }
        } else {
            // Auth enabled but no password configured and no SCRAM credentials — reject
            write_error_response(
                writer,
                "28P01",
                "authentication required but no password configured",
            )
            .await?;
            writer
                .flush()
                .await
                .map_err(|e| PgWireError::Io(e.to_string()))?;
            return Err(PgWireError::Auth("no password configured".into()));
        }
    }

    // Send AuthenticationOk
    let mut auth_ok = Vec::with_capacity(8);
    auth_ok.extend_from_slice(&8i32.to_be_bytes()); // length
    auth_ok.extend_from_slice(&0i32.to_be_bytes()); // auth type 0 = ok
    writer
        .write_u8(b'R')
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;
    writer
        .write_all(&auth_ok)
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;

    // Send ParameterStatus messages
    let status_params = [
        ("server_version", config.server_version.as_str()),
        ("server_encoding", "UTF8"),
        ("client_encoding", "UTF8"),
        ("DateStyle", "ISO, MDY"),
        ("integer_datetimes", "on"),
        ("standard_conforming_strings", "on"),
    ];

    for (key, value) in &status_params {
        write_parameter_status(writer, key, value).await?;
    }

    // Send BackendKeyData (process_id, secret_key)
    let mut key_data = Vec::with_capacity(12);
    key_data.extend_from_slice(&12i32.to_be_bytes()); // length
    key_data.extend_from_slice(&std::process::id().to_be_bytes()); // process_id
    key_data.extend_from_slice(&0i32.to_be_bytes()); // secret_key
    writer
        .write_u8(b'K')
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;
    writer
        .write_all(&key_data)
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;

    // Send ReadyForQuery (Idle)
    write_ready_for_query(writer, b'I').await?;
    writer
        .flush()
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;

    Ok(params)
}

/// Perform startup handshake with optional pre-read prefix bytes.
///
/// When calling from `handle_connection`, the first 8 bytes (length + version)
/// may have already been read to detect SSL requests. Those bytes are passed
/// as `prefix` so we can reconstruct the startup message.
async fn startup_handshake_with_prefix<R, W>(
    reader: &mut R,
    writer: &mut W,
    config: &PgWireConfig,
    prefix: Option<[u8; 8]>,
) -> Result<HashMap<String, String>, PgWireError>
where
    R: AsyncReadExt + Unpin,
    W: AsyncWriteExt + Unpin,
{
    if let Some(initial) = prefix {
        // We already have the first 8 bytes — reconstruct length and version
        let length = i32::from_be_bytes([initial[0], initial[1], initial[2], initial[3]]) as usize;
        let version = i32::from_be_bytes([initial[4], initial[5], initial[6], initial[7]]);

        if length < 8 || length > 10000 {
            return Err(PgWireError::Protocol(
                "Invalid startup message length".into(),
            ));
        }

        if version == CANCEL_REQUEST {
            let mut _body = vec![0u8; length - 8];
            reader
                .read_exact(&mut _body)
                .await
                .map_err(|e| PgWireError::Io(e.to_string()))?;
            // Silently close — cancel requests don't get responses
            return Ok(HashMap::new());
        }

        if version != PROTOCOL_VERSION_3 {
            return Err(PgWireError::Protocol(format!(
                "Unsupported protocol version: {}.{}",
                version >> 16,
                version & 0xFFFF
            )));
        }

        // Read remaining startup body after the 8 bytes we already have
        let remaining = length - 8;
        let mut body = vec![0u8; remaining];
        reader
            .read_exact(&mut body)
            .await
            .map_err(|e| PgWireError::Io(e.to_string()))?;

        // Parse params from body
        let mut params = HashMap::new();
        let mut i = 0;
        while i < body.len() {
            if body[i] == 0 {
                break;
            }
            let key_start = i;
            while i < body.len() && body[i] != 0 {
                i += 1;
            }
            let key = String::from_utf8_lossy(&body[key_start..i]).to_string();
            i += 1;
            let val_start = i;
            while i < body.len() && body[i] != 0 {
                i += 1;
            }
            let val = String::from_utf8_lossy(&body[val_start..i]).to_string();
            i += 1;
            params.insert(key, val);
        }

        // Run auth + send AuthOk + ParameterStatus + ReadyForQuery
        do_auth_and_ready(reader, writer, config, params).await
    } else {
        // No prefix — read from scratch (TLS path already read SSL request)
        startup_handshake(reader, writer, config).await
    }
}

/// Shared auth + parameter status + ready-for-query logic
async fn do_auth_and_ready<R, W>(
    reader: &mut R,
    writer: &mut W,
    config: &PgWireConfig,
    params: HashMap<String, String>,
) -> Result<HashMap<String, String>, PgWireError>
where
    R: AsyncReadExt + Unpin,
    W: AsyncWriteExt + Unpin,
{
    // Authentication phase
    if config.auth_enabled {
        let username = params.get("user").cloned().unwrap_or_default();

        // Try SCRAM-SHA-256 first if RBAC manager has credentials for this user
        let scram_creds = config
            .rbac_manager
            .as_ref()
            .and_then(|rbac| get_user_scram_credentials(rbac, &username));

        if let Some(ref creds) = scram_creds {
            // SCRAM-SHA-256 authentication
            do_scram_auth(reader, writer, creds).await?;
        } else if let Some(ref expected_password) = config.auth_password {
            // Fallback: cleartext password authentication
            let mut auth_cleartext = Vec::with_capacity(8);
            auth_cleartext.extend_from_slice(&8i32.to_be_bytes());
            auth_cleartext.extend_from_slice(&3i32.to_be_bytes());
            writer
                .write_u8(b'R')
                .await
                .map_err(|e| PgWireError::Io(e.to_string()))?;
            writer
                .write_all(&auth_cleartext)
                .await
                .map_err(|e| PgWireError::Io(e.to_string()))?;
            writer
                .flush()
                .await
                .map_err(|e| PgWireError::Io(e.to_string()))?;

            let msg_type = reader
                .read_u8()
                .await
                .map_err(|e| PgWireError::Io(e.to_string()))?;
            if msg_type != b'p' {
                write_error_response(writer, "28P01", "Expected password message").await?;
                return Err(PgWireError::Auth("Expected password message".into()));
            }
            let pw_length = reader
                .read_i32()
                .await
                .map_err(|e| PgWireError::Io(e.to_string()))? as usize;
            if pw_length < 5 || pw_length > 1024 {
                write_error_response(writer, "28P01", "Invalid password message length").await?;
                return Err(PgWireError::Auth("Invalid password message length".into()));
            }
            let mut pw_body = vec![0u8; pw_length - 4];
            reader
                .read_exact(&mut pw_body)
                .await
                .map_err(|e| PgWireError::Io(e.to_string()))?;
            let password =
                String::from_utf8_lossy(&pw_body[..pw_body.len().saturating_sub(1)]).to_string();

            if password != *expected_password || expected_password.is_empty() {
                write_error_response(writer, "28P01", "password authentication failed").await?;
                writer
                    .flush()
                    .await
                    .map_err(|e| PgWireError::Io(e.to_string()))?;
                return Err(PgWireError::Auth("password authentication failed".into()));
            }
        } else {
            write_error_response(
                writer,
                "28P01",
                "authentication required but no password configured",
            )
            .await?;
            writer
                .flush()
                .await
                .map_err(|e| PgWireError::Io(e.to_string()))?;
            return Err(PgWireError::Auth("no password configured".into()));
        }
    }

    // Send AuthenticationOk
    let mut auth_ok = Vec::with_capacity(8);
    auth_ok.extend_from_slice(&8i32.to_be_bytes());
    auth_ok.extend_from_slice(&0i32.to_be_bytes());
    writer
        .write_u8(b'R')
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;
    writer
        .write_all(&auth_ok)
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;

    // Send ParameterStatus messages
    let status_params = [
        ("server_version", config.server_version.as_str()),
        ("server_encoding", "UTF8"),
        ("client_encoding", "UTF8"),
        ("DateStyle", "ISO, MDY"),
        ("integer_datetimes", "on"),
        ("standard_conforming_strings", "on"),
    ];
    for (key, value) in &status_params {
        write_parameter_status(writer, key, value).await?;
    }

    // Send BackendKeyData
    let mut key_data = Vec::with_capacity(12);
    key_data.extend_from_slice(&12i32.to_be_bytes());
    key_data.extend_from_slice(&std::process::id().to_be_bytes());
    key_data.extend_from_slice(&0i32.to_be_bytes());
    writer
        .write_u8(b'K')
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;
    writer
        .write_all(&key_data)
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;

    // Send ReadyForQuery (Idle)
    write_ready_for_query(writer, b'I').await?;
    writer
        .flush()
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;

    Ok(params)
}

fn is_tx_begin(sql: &str) -> bool {
    let t = sql.trim_start().as_bytes();
    (t.len() >= 5 && t[..5].eq_ignore_ascii_case(b"BEGIN"))
        || (t.len() >= 17 && t[..17].eq_ignore_ascii_case(b"START TRANSACTION"))
}

fn is_tx_end(sql: &str) -> bool {
    let t = sql.trim_start().as_bytes();
    (t.len() >= 6 && t[..6].eq_ignore_ascii_case(b"COMMIT"))
        || (t.len() >= 8 && t[..8].eq_ignore_ascii_case(b"ROLLBACK"))
        || (t.len() >= 3
            && t[..3].eq_ignore_ascii_case(b"END")
            && t.get(3)
                .is_none_or(|b| !b.is_ascii_alphanumeric() && *b != b'_'))
        || (t.len() >= 5
            && t[..5].eq_ignore_ascii_case(b"ABORT")
            && t.get(5)
                .is_none_or(|b| !b.is_ascii_alphanumeric() && *b != b'_'))
}

/// Returns `true` for sub-`5 µs` pure-RAM OLTP statements that never block on `fdatasync`
/// or multi-table analytical scans, avoiding `tokio::task::block_in_place` scheduler thrashing
/// across 16+ concurrent TCP connections (`COMMIT` and analytical scans still use `block_in_place`).
#[inline]
fn is_sub10us_oltp_ram_stmt(sql: &str, in_explicit_tx: bool) -> bool {
    let b = sql.trim_start().as_bytes();
    if is_tx_begin(sql) || (b.len() >= 8 && b[..8].eq_ignore_ascii_case(b"ROLLBACK")) {
        return true;
    }
    if in_explicit_tx {
        // In-transaction `INSERT INTO <table> ... VALUES (...)` stages solely in `tx.write_set` (~1 µs)
        if b.len() >= 12
            && b[..12].eq_ignore_ascii_case(b"INSERT INTO ")
            && contains_ascii_ci(b, b" values")
            && !contains_ascii_ci(b, b" select ")
        {
            return true;
        }
        // In-transaction point `UPDATE <table> SET ... WHERE <col> = ...` (~2 µs)
        if b.len() >= 7
            && b[..7].eq_ignore_ascii_case(b"UPDATE ")
            && contains_ascii_ci(b, b" where ")
            && b.contains(&b'=')
            && !contains_ascii_ci(b, b" select ")
        {
            return true;
        }
    }
    // Single-table equality `SELECT ... FROM <table> WHERE <col> = ...` (`eq_row_shards` / `eq_agg_shards` ~1 µs)
    if b.len() >= 7
        && b[..7].eq_ignore_ascii_case(b"SELECT ")
        && contains_ascii_ci(b, b" where ")
        && b.contains(&b'=')
        && !contains_ascii_ci(b, b" join ")
        && !contains_ascii_ci(b, b" group ")
        && !contains_ascii_ci(b, b" order ")
        && !contains_ascii_ci(b, b" union ")
        && !contains_ascii_ci(b, b" having ")
        && !contains_ascii_ci(b, b"(select")
        && !contains_ascii_ci(b, b" over")
        && !b.contains(&b',')
    // conservative: wait, `SELECT balance, branch_id` has `,`! Check `FROM` tail instead!
    {
        return true;
    }
    if b.len() >= 7
        && b[..7].eq_ignore_ascii_case(b"SELECT ")
        && contains_ascii_ci(b, b" where ")
        && b.contains(&b'=')
        && !contains_ascii_ci(b, b" join ")
        && !contains_ascii_ci(b, b" group ")
        && !contains_ascii_ci(b, b" order ")
        && !contains_ascii_ci(b, b" union ")
        && !contains_ascii_ci(b, b" having ")
        && !contains_ascii_ci(b, b"(select")
        && !contains_ascii_ci(b, b" over")
    {
        // Ensure no comma-join in `FROM a, b WHERE ...`
        if let Some(from_pos) = find_ascii_ci(b, b" from ") {
            let after_from = &b[from_pos + 6..];
            if let Some(where_rel) = find_ascii_ci(after_from, b" where ") {
                if !after_from[..where_rel].contains(&b',') {
                    return true;
                }
            }
        }
    }
    false
}

#[inline]
pub(crate) fn find_ascii_ci(haystack: &[u8], needle_lower: &[u8]) -> Option<usize> {
    if needle_lower.is_empty() || haystack.len() < needle_lower.len() {
        return None;
    }
    let end = haystack.len() - needle_lower.len();
    let mut i = 0;
    while i <= end {
        if haystack[i..i + needle_lower.len()].eq_ignore_ascii_case(needle_lower) {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Infer PostgreSQL type OIDs from the first row of data
fn infer_type_oids(columns: &[String], rows: &[Vec<serde_json::Value>]) -> Vec<i32> {
    if let Some(first_row) = rows.first() {
        first_row.iter().map(|v| value_to_pg_oid(v)).collect()
    } else {
        vec![25; columns.len()] // default to text for empty results
    }
}

/// Run one statement for this connection, carrying its MVCC session.
fn run_statement(
    sql: &str,
    executor: &Arc<dyn QueryExecutor>,
    conn_state: &mut ConnectionState,
    query_timeout_ms: Option<u64>,
) -> Result<QueryResponse, QueryErrorResponse> {
    run_statement_with_args_owned(sql, Vec::new(), executor, conn_state, query_timeout_ms)
}

#[allow(dead_code)]
fn run_statement_with_args(
    sql: &str,
    args: &[serde_json::Value],
    executor: &Arc<dyn QueryExecutor>,
    conn_state: &mut ConnectionState,
    query_timeout_ms: Option<u64>,
) -> Result<QueryResponse, QueryErrorResponse> {
    run_statement_with_args_owned(sql, args.to_vec(), executor, conn_state, query_timeout_ms)
}

fn run_statement_with_args_owned(
    sql: &str,
    args: Vec<serde_json::Value>,
    executor: &Arc<dyn QueryExecutor>,
    conn_state: &mut ConnectionState,
    query_timeout_ms: Option<u64>,
) -> Result<QueryResponse, QueryErrorResponse> {
    let t = crate::query::lat_trace().then(std::time::Instant::now);
    // Skip `tokio::task::block_in_place` scheduler migration on sub-5µs pure-RAM OLTP statements!
    let r = if !is_sub10us_oltp_ram_stmt(sql, conn_state.in_explicit_transaction)
        && tokio::runtime::Handle::try_current()
            .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread)
    {
        tokio::task::block_in_place(|| {
            run_statement_inner(sql, None, args, executor, conn_state, query_timeout_ms)
        })
    } else {
        run_statement_inner(sql, None, args, executor, conn_state, query_timeout_ms)
    };
    if let Some(t0) = t {
        eprintln!("lat pgwire run_statement={:?}", t0.elapsed());
    }
    r
}

fn run_statement_owned_sql_and_args(
    sql: String,
    args: Vec<serde_json::Value>,
    executor: &Arc<dyn QueryExecutor>,
    conn_state: &mut ConnectionState,
    query_timeout_ms: Option<u64>,
) -> Result<QueryResponse, QueryErrorResponse> {
    let t = crate::query::lat_trace().then(std::time::Instant::now);
    let r = if !is_sub10us_oltp_ram_stmt(&sql, conn_state.in_explicit_transaction)
        && tokio::runtime::Handle::try_current()
            .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread)
    {
        tokio::task::block_in_place(|| {
            let mut opt_owned = Some(sql);
            let s_ref = opt_owned.as_deref().unwrap_or("");
            // Borrow snapshot only when needed; pass owned String straight into QueryRequest!
            let s_copy_needed = s_ref.len();
            let _ = s_copy_needed;
            let owned = opt_owned.take().unwrap_or_default();
            run_statement_inner_owned(owned, args, executor, conn_state, query_timeout_ms)
        })
    } else {
        run_statement_inner_owned(sql, args, executor, conn_state, query_timeout_ms)
    };
    if let Some(t0) = t {
        eprintln!("lat pgwire run_statement={:?}", t0.elapsed());
    }
    r
}

fn run_statement_inner_owned(
    owned_sql: String,
    args: Vec<serde_json::Value>,
    executor: &Arc<dyn QueryExecutor>,
    conn_state: &mut ConnectionState,
    query_timeout_ms: Option<u64>,
) -> Result<QueryResponse, QueryErrorResponse> {
    if contains_ascii_ci(owned_sql.as_bytes(), b"pg_catalog.") {
        return run_statement_inner(
            &owned_sql,
            None,
            args,
            executor,
            conn_state,
            query_timeout_ms,
        );
    }
    // Pass temporary slice view for header checks while moving `owned_sql` into `QueryRequest` with 0 clone!
    // Safety-free: we only need a short copy of the 24-byte prefix for post-exec status update!
    let mut lead_buf = [0u8; 24];
    let trimmed = owned_sql.trim_start().as_bytes();
    let copy_len = trimmed.len().min(lead_buf.len());
    lead_buf[..copy_len].copy_from_slice(&trimmed[..copy_len]);
    let lead_str = std::str::from_utf8(&lead_buf[..copy_len]).unwrap_or("");
    let res = run_statement_inner(
        lead_str,
        Some(owned_sql),
        args,
        executor,
        conn_state,
        query_timeout_ms,
    );
    res
}

fn run_statement_inner(
    sql_hint: &str,
    preowned_clean_sql: Option<String>,
    args: Vec<serde_json::Value>,
    executor: &Arc<dyn QueryExecutor>,
    conn_state: &mut ConnectionState,
    query_timeout_ms: Option<u64>,
) -> Result<QueryResponse, QueryErrorResponse> {
    let sql = preowned_clean_sql.as_deref().unwrap_or(sql_hint);
    if args.is_empty()
        && let Some(r) = show_setting(sql)
    {
        return Ok(r);
    }
    if let Some(r) = type_info_lookup(sql) {
        return Ok(r);
    }
    {
        // Fast lead-byte check so 99.9% of `SELECT`/`INSERT`/`UPDATE`/`DELETE`/`BEGIN`/`COMMIT`
        // skip allocating `t.to_ascii_uppercase()` on every statement!
        let lead = sql.trim_start().as_bytes();
        let may_be_session_or_ddl = lead.first().is_some_and(|b| {
            matches!(
                b.to_ascii_uppercase(),
                b'C' | b'D' | b'A' | b'T' | b'S' | b'R'
            ) && !(lead.len() >= 7 && lead[..7].eq_ignore_ascii_case(b"SELECT "))
                && !(lead.len() >= 6 && lead[..6].eq_ignore_ascii_case(b"COMMIT"))
                && !(lead.len() >= 8 && lead[..8].eq_ignore_ascii_case(b"ROLLBACK"))
                && !(lead.len() >= 7 && lead[..7].eq_ignore_ascii_case(b"DELETE "))
        });
        if may_be_session_or_ddl {
            let t = sql.trim().trim_end_matches(';').trim();
            let u = t.to_ascii_uppercase();
            let mut w = u.split_whitespace();
            let first = w.next().unwrap_or("");
            if matches!(first, "CREATE" | "DROP" | "ALTER" | "TRUNCATE") {
                conn_state.describe_cache.clear();
                conn_state.select_cols.clear();
                conn_state.named_stmts.clear();
                conn_state.unnamed_stmt = None;
                conn_state.unnamed_portal = None;
            }
            if first == "DEALLOCATE" || u == "DISCARD ALL" {
                let name = t
                    .split_whitespace()
                    .last()
                    .unwrap_or("")
                    .trim_matches('"')
                    .to_string();
                if u == "DISCARD ALL" || name.eq_ignore_ascii_case("ALL") {
                    conn_state.prepared_statements = PreparedStatementCache::new(256);
                    conn_state.param_oids.clear();
                    conn_state.select_cols.clear();
                    conn_state.describe_cache.clear();
                    conn_state.named_stmts.clear();
                    conn_state.unnamed_stmt = None;
                    conn_state.unnamed_portal = None;
                    conn_state.active_branch = None;
                } else {
                    if name.is_empty() {
                        conn_state.unnamed_stmt = None;
                    } else {
                        conn_state.named_stmts.remove(&name);
                    }
                    conn_state.prepared_statements.remove(&name);
                    conn_state.param_oids.remove(&name);
                    conn_state.select_cols.remove(&name);
                }
                return Ok(empty_response());
            }
            if first == "SET" || first == "RESET" {
                if first == "RESET"
                    && (u.contains("SYNCHRONOUS_COMMIT") || u.contains("JOULEDB.SYNC_METHOD"))
                {
                    joule_db_local::storage::wal::SyncMethod::set_runtime(None);
                    return Ok(empty_response());
                }
                if first == "SET"
                    && (u.contains("SYNCHRONOUS_COMMIT") || u.contains("JOULEDB.SYNC_METHOD"))
                    && let Some((_, rhs)) = t.split_once('=')
                {
                    let val = rhs.trim().trim_matches('\'').trim_matches('"');
                    if val.eq_ignore_ascii_case("on")
                        || val.eq_ignore_ascii_case("true")
                        || val.eq_ignore_ascii_case("default")
                    {
                        joule_db_local::storage::wal::SyncMethod::set_runtime(None);
                    } else if let Some(parsed) =
                        joule_db_local::storage::wal::SyncMethod::parse(val)
                    {
                        joule_db_local::storage::wal::SyncMethod::set_runtime(Some(parsed));
                    }
                    return Ok(empty_response());
                }
                if u.contains("JOULEDB.") {
                    if first == "RESET" && u.contains("JOULEDB.BRANCH") {
                        conn_state.active_branch = None;
                        return Ok(empty_response());
                    }
                    if first == "SET"
                        && u.contains("JOULEDB.BRANCH")
                        && let Some((_, rhs)) = t.split_once('=')
                    {
                        let bname = rhs.trim().trim_matches('\'').trim_matches('"').to_string();
                        conn_state.active_branch =
                            if bname.eq_ignore_ascii_case("main") || bname.is_empty() {
                                None
                            } else {
                                Some(bname)
                            };
                        return Ok(empty_response());
                    }
                } else {
                    return Ok(empty_response());
                }
            }
        }
    }
    // RBAC: check write permission before executing
    crate::query::check_write_permission(&conn_state.user_id, &conn_state.roles, sql)?;
    let has_jouledb_guc =
        conn_state.has_custom_guardrails || contains_ascii_ci(sql.as_bytes(), b"jouledb.");
    let effective_session = conn_state
        .session_id
        .clone()
        .or_else(|| has_jouledb_guc.then(|| conn_state.conn_guard_key.clone()));
    if sql
        .trim_start()
        .get(..12)
        .is_some_and(|p| p.eq_ignore_ascii_case("SET JOULEDB."))
    {
        conn_state.has_custom_guardrails = true;
    }
    let tx_end = is_tx_end(sql);
    let tx_begin = is_tx_begin(sql);
    let mut tx_lead_buf = [0u8; 24];
    let t_bytes = sql.trim_start().as_bytes();
    let t_len = t_bytes.len().min(tx_lead_buf.len());
    tx_lead_buf[..t_len].copy_from_slice(&t_bytes[..t_len]);
    let tx_lead_str = std::str::from_utf8(&tx_lead_buf[..t_len]).unwrap_or("");

    let req_sql = match preowned_clean_sql {
        Some(owned) => owned,
        None => strip_pg_catalog(sql),
    };
    let request = QueryRequest {
        sql: req_sql,
        params: HashMap::new(),
        args,
        explain: false,
        limit: None,
        session_id: effective_session,
        query_timeout_ms,
        branch_id: conn_state.active_branch.clone(),
        tenant_id: None,
    };
    let result = if has_jouledb_guc {
        executor.execute(&request)
    } else {
        executor.execute_wire(&request)
    };
    if let Ok(ref resp) = result
        && resp.columns.len() == 1
        && resp.columns[0] == "active_branch"
        && let Some(serde_json::Value::String(bname)) = resp.rows.first().and_then(|r| r.first())
    {
        conn_state.active_branch = if bname.eq_ignore_ascii_case("main") {
            None
        } else {
            Some(bname.clone())
        };
    }
    if tx_end {
        // COMMIT/ROLLBACK end the session whether or not they succeeded.
        conn_state.session_id = None;
    }
    if let Ok(response) = &result {
        conn_state.update_transaction_status(tx_lead_str);
        if tx_begin && response.session_id.is_some() {
            conn_state.session_id = response.session_id.clone();
        }
    }
    result
}

/// Write a statement's result. `describe` sends the RowDescription (simple
/// protocol); the extended protocol already sent it from Describe.
async fn write_statement_result<W: AsyncWriteExt + Unpin>(
    sql: &str,
    result: Result<QueryResponse, QueryErrorResponse>,
    writer: &mut W,
    stats: &PgWireStats,
    conn_state: &mut ConnectionState,
    describe: bool,
    formats: &[i16],
    override_oids: Option<&[i32]>,
) -> Result<(), PgWireError> {
    match result {
        Ok(response) => {
            // Avoid `Vec<i32>` heap allocation when `override_oids` already matches or when
            // Extended-Protocol text-format (`!describe && formats.is_empty()`) needs no OIDs!
            let all_text = formats.iter().all(|&f| f == 0);
            let ncols = response.columns.len();
            let mut stack_oids = [25i32; 16];
            let dyn_oids_slot: Vec<i32>;
            let oids_slice: &[i32] = match override_oids {
                Some(ov) if ov.len() == ncols => ov,
                _ if !describe && all_text => &[],
                _ if ncols <= stack_oids.len() => {
                    fill_column_oids(&response.rows, ncols, formats, &mut stack_oids[..ncols]);
                    &stack_oids[..ncols]
                }
                _ => {
                    dyn_oids_slot = column_oids(&response.rows, ncols, formats);
                    &dyn_oids_slot
                }
            };
            if describe && (!response.columns.is_empty() || returns_rows(sql)) {
                write_row_description_fmt(writer, &response.columns, oids_slice, formats).await?;
            }
            if all_text {
                for row in &response.rows {
                    write_data_row(writer, row).await?;
                }
            } else {
                for row in &response.rows {
                    write_data_row_fmt(writer, row, oids_slice, formats).await?;
                }
            }
            write_command_complete_fast(writer, sql, &response).await?;
            let bytes_sent = response.rows.len() * response.columns.len() * 8; // estimate
            stats
                .bytes_sent
                .fetch_add(bytes_sent as u64, Ordering::Relaxed);
        }
        Err(err) => {
            conn_state.set_error_in_transaction();
            // Map internal error codes to PostgreSQL SQLSTATE codes
            let sqlstate = match err.code.as_str() {
                "QUERY_TIMEOUT" => "57014", // query_canceled
                other => other,
            };
            write_error_response(writer, sqlstate, &err.message).await?;
            stats.errors.fetch_add(1, Ordering::Relaxed);
        }
    }
    Ok(())
}

/// Execute a SQL query and write results to the PgWire stream (simple protocol)
async fn execute_and_write<W: AsyncWriteExt + Unpin>(
    sql: &str,
    executor: &Arc<dyn QueryExecutor>,
    writer: &mut W,
    stats: &PgWireStats,
    conn_state: &mut ConnectionState,
    query_timeout_ms: Option<u64>,
) -> Result<(), PgWireError> {
    stats.queries_executed.fetch_add(1, Ordering::Relaxed);
    let res = run_statement_async(sql, executor, conn_state, query_timeout_ms).await;
    write_statement_result(sql, res, writer, stats, conn_state, true, &[], None).await
}

async fn run_statement_async(
    sql: &str,
    executor: &Arc<dyn QueryExecutor>,
    conn_state: &mut ConnectionState,
    query_timeout_ms: Option<u64>,
) -> Result<QueryResponse, QueryErrorResponse> {
    let trimmed = sql.trim().trim_end_matches(';').trim();
    let is_commit_stmt = trimmed.eq_ignore_ascii_case("COMMIT")
        || trimmed.eq_ignore_ascii_case("COMMIT TRANSACTION")
        || trimmed.eq_ignore_ascii_case("COMMIT WORK")
        || trimmed.eq_ignore_ascii_case("END")
        || trimmed.eq_ignore_ascii_case("END TRANSACTION");
    if is_commit_stmt
        && conn_state.active_branch.is_none()
        && !conn_state.has_custom_guardrails
        && let Some(sid) = conn_state.session_id.as_deref()
    {
        crate::query::check_write_permission(&conn_state.user_id, &conn_state.roles, sql)?;
        if let Some(prep_res) = executor.try_commit_session_deferred(sid, query_timeout_ms) {
            conn_state.session_id = None;
            return match prep_res {
                Ok((resp, sync_handle)) => match sync_handle.wait_durable_async().await {
                    Ok(()) => {
                        conn_state.update_transaction_status(sql);
                        Ok(resp)
                    }
                    Err(e) => Err(QueryErrorResponse::execution_error(&e.to_string())),
                },
                Err(err) => Err(err),
            };
        }
    }
    run_statement(sql, executor, conn_state, query_timeout_ms)
}

/// `SHOW <setting>` for the session settings drivers read on connect
/// (SQLAlchemy, JDBC, BI tools). `SHOW TABLES`/`SHOW COLUMNS` go to the executor.
fn show_setting(sql: &str) -> Option<QueryResponse> {
    let t = sql.trim().trim_end_matches(';').trim();
    let mut w = t.split_whitespace();
    if !w.next()?.eq_ignore_ascii_case("SHOW") {
        return None;
    }
    let name = w.collect::<Vec<_>>().join(" ").to_ascii_lowercase();
    let value = match name.as_str() {
        "standard_conforming_strings" => "on",
        "transaction isolation level"
        | "transaction_isolation"
        | "default_transaction_isolation" => "repeatable read",
        "server_version" => "16.0",
        "server_version_num" => "160000",
        "server_encoding" | "client_encoding" => "UTF8",
        "datestyle" => "ISO, MDY",
        "timezone" => "UTC",
        "integer_datetimes" => "on",
        "search_path" => "\"$user\", public",
        "transaction_read_only" | "default_transaction_read_only" => "off",
        "synchronous_commit" | "jouledb.sync_method" => {
            joule_db_local::storage::wal::SyncMethod::current().as_pg_guc_str()
        }
        "max_identifier_length" => "63",
        "is_superuser" => "on",
        _ => return None,
    };
    Some(QueryResponse {
        columns: vec![name.replace(' ', "_")],
        rows: vec![vec![serde_json::json!(value)]],
        affected_rows: None,
        execution_time_ms: 0,
        truncated: false,
        warnings: Vec::new(),
        energy_joules: None,
        power_watts: None,
        device_target: None,
        algorithm_type: None,
        session_id: None,
        viz_hint: None,
        energy_receipt: None,
    })
}

/// psycopg's `TypeInfo.fetch` (SQLAlchemy runs it for hstore on connect) looks
/// up extension types by name with `'name'::regtype`. JouleDB has no extension
/// types, so it answers with zero rows, which psycopg reads as "not installed".
fn type_info_lookup(sql: &str) -> Option<QueryResponse> {
    let b = sql.as_bytes();
    if !(contains_ascii_ci(b, b"from pg_type")
        && (contains_ascii_ci(b, b"::regtype")
            || contains_ascii_ci(b, b"to_regtype")
            || contains_ascii_ci(b, b"pg_range")))
    {
        return None;
    }
    Some(QueryResponse {
        columns: ["name", "oid", "array_oid", "regtype", "delimiter"]
            .map(String::from)
            .to_vec(),
        rows: Vec::new(),
        affected_rows: None,
        execution_time_ms: 0,
        truncated: false,
        warnings: Vec::new(),
        energy_joules: None,
        power_watts: None,
        device_target: None,
        algorithm_type: None,
        session_id: None,
        viz_hint: None,
        energy_receipt: None,
    })
}

/// `pg_catalog.pg_class` -> `pg_class` (the catalog tables live unqualified),
/// skipping string literals.
#[inline]
pub(crate) fn contains_ascii_ci(haystack: &[u8], needle_lower: &[u8]) -> bool {
    if needle_lower.is_empty() {
        return true;
    }
    if haystack.len() < needle_lower.len() {
        return false;
    }
    let first = needle_lower[0];
    let first_up = first.to_ascii_uppercase();
    let end = haystack.len() - needle_lower.len();
    let mut i = 0;
    while i <= end {
        let b = haystack[i];
        if (b == first || b == first_up)
            && haystack[i..i + needle_lower.len()].eq_ignore_ascii_case(needle_lower)
        {
            return true;
        }
        i += 1;
    }
    false
}

pub(crate) fn strip_pg_catalog(sql: &str) -> String {
    const P: &str = "pg_catalog.";
    if !contains_ascii_ci(sql.as_bytes(), P.as_bytes()) {
        return sql.to_string();
    }
    let mut out = String::with_capacity(sql.len());
    let mut in_str = false;
    let mut i = 0;
    let b = sql.as_bytes();
    while i < b.len() {
        if b[i] == b'\'' {
            in_str = !in_str;
        }
        if !in_str
            && b.len() - i >= P.len()
            && b[i..i + P.len()].eq_ignore_ascii_case(P.as_bytes())
            && (i == 0
                || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_' || b[i - 1] == b'.'))
        {
            i += P.len();
            continue;
        }
        let ch = sql[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn empty_response() -> QueryResponse {
    QueryResponse {
        columns: Vec::new(),
        rows: Vec::new(),
        affected_rows: None,
        execution_time_ms: 0,
        truncated: false,
        warnings: Vec::new(),
        energy_joules: None,
        power_watts: None,
        device_target: None,
        algorithm_type: None,
        session_id: None,
        viz_hint: None,
        energy_receipt: None,
    }
}

#[inline]
fn first_sql_word_bytes(sql: &str) -> &[u8] {
    let b = sql
        .trim_start()
        .trim_start_matches('(')
        .trim_start()
        .as_bytes();
    let mut end = 0usize;
    while end < b.len() && (b[end].is_ascii_alphabetic() || b[end] == b'_') {
        end += 1;
    }
    &b[..end]
}

async fn write_command_complete_fast<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    sql: &str,
    response: &QueryResponse,
) -> Result<(), PgWireError> {
    let w = first_sql_word_bytes(sql);
    let n = response.affected_rows.unwrap_or(0);
    // Static pre-encoded wire frames `[b'C', len(4), tag...\0]` for 99.9% of OLTP statements (`0` allocs!)
    let static_frame: Option<&[u8]> =
        if w.eq_ignore_ascii_case(b"BEGIN") || w.eq_ignore_ascii_case(b"START") {
            Some(b"C\x00\x00\x00\nBEGIN\0")
        } else if w.eq_ignore_ascii_case(b"COMMIT") || w.eq_ignore_ascii_case(b"END") {
            Some(b"C\x00\x00\x00\x0bCOMMIT\0")
        } else if w.eq_ignore_ascii_case(b"ROLLBACK") || w.eq_ignore_ascii_case(b"ABORT") {
            Some(b"C\x00\x00\x00\rROLLBACK\0")
        } else if w.eq_ignore_ascii_case(b"UPDATE") && n == 1 {
            Some(b"C\x00\x00\x00\rUPDATE 1\0")
        } else if w.eq_ignore_ascii_case(b"INSERT") && n == 1 {
            Some(b"C\x00\x00\x00\x0fINSERT 0 1\0")
        } else if w.eq_ignore_ascii_case(b"SELECT") && response.rows.len() == 1 {
            Some(b"C\x00\x00\x00\rSELECT 1\0")
        } else if w.eq_ignore_ascii_case(b"SELECT") && response.rows.is_empty() {
            Some(b"C\x00\x00\x00\rSELECT 0\0")
        } else {
            None
        };
    if let Some(frame) = static_frame {
        return writer
            .write_all(frame)
            .await
            .map_err(|e| PgWireError::Io(e.to_string()));
    }
    write_command_complete(writer, &command_tag(sql, response)).await
}

fn command_tag(sql: &str, response: &QueryResponse) -> String {
    let w = first_sql_word_bytes(sql);
    let n = response.affected_rows.unwrap_or(0);
    if w.eq_ignore_ascii_case(b"INSERT") {
        format!("INSERT 0 {n}")
    } else if w.eq_ignore_ascii_case(b"UPDATE") {
        format!("UPDATE {n}")
    } else if w.eq_ignore_ascii_case(b"DELETE") {
        format!("DELETE {n}")
    } else if w.eq_ignore_ascii_case(b"BEGIN") || w.eq_ignore_ascii_case(b"START") {
        "BEGIN".into()
    } else if w.eq_ignore_ascii_case(b"COMMIT") || w.eq_ignore_ascii_case(b"END") {
        "COMMIT".into()
    } else if w.eq_ignore_ascii_case(b"ROLLBACK") || w.eq_ignore_ascii_case(b"ABORT") {
        "ROLLBACK".into()
    } else if w.eq_ignore_ascii_case(b"CREATE")
        || w.eq_ignore_ascii_case(b"DROP")
        || w.eq_ignore_ascii_case(b"ALTER")
    {
        let u = sql.trim_start().to_ascii_uppercase();
        let mut ws = u.split_whitespace();
        let word = ws.next().unwrap_or("CREATE");
        let obj = ws.next().unwrap_or("TABLE");
        format!("{word} {obj}")
    } else if w.eq_ignore_ascii_case(b"SET") {
        "SET".into()
    } else if w.eq_ignore_ascii_case(b"SHOW") {
        "SHOW".into()
    } else if w.eq_ignore_ascii_case(b"RESET") {
        "RESET".into()
    } else if w.eq_ignore_ascii_case(b"DEALLOCATE") {
        "DEALLOCATE".into()
    } else if w.eq_ignore_ascii_case(b"DISCARD") {
        "DISCARD ALL".into()
    } else {
        format!("SELECT {}", response.rows.len())
    }
}

// ============================================================================
// COPY (text and CSV, FROM STDIN and TO STDOUT)
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
struct CopySpec {
    /// Table name, or the inner query for `COPY (query) TO`
    target: String,
    is_query: bool,
    columns: Vec<String>,
    from_stdin: bool,
    csv: bool,
    header: bool,
    delimiter: char,
    null: String,
    /// Server-side Parquet / Arrow IPC file (`COPY t FROM|TO '/path'`)
    file: Option<(String, crate::file_formats::FileFormat)>,
}

/// Parse `COPY t [(a, b)] FROM STDIN | COPY t|(query) TO STDOUT [WITH] [(options)] | [CSV] [HEADER]`.
fn parse_copy(sql: &str) -> Option<CopySpec> {
    let t = sql.trim().trim_end_matches(';').trim();
    if !t.get(..5)?.eq_ignore_ascii_case("COPY ") {
        return None;
    }
    let mut rest = t[5..].trim_start();
    let (target, is_query) = if rest.starts_with('(') {
        let mut depth = 0i32;
        let mut end = None;
        for (i, c) in rest.char_indices() {
            match c {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        let e = end?;
        let q = rest[1..e].trim().to_string();
        rest = rest[e + 1..].trim_start();
        (q, true)
    } else {
        let e = rest
            .find(|c: char| c.is_whitespace() || c == '(')
            .unwrap_or(rest.len());
        let name = rest[..e].trim_matches('"').to_string();
        rest = rest[e..].trim_start();
        (name, false)
    };
    let mut columns = Vec::new();
    if !is_query && rest.starts_with('(') {
        let e = rest.find(')')?;
        columns = rest[1..e]
            .split(',')
            .map(|c| c.trim().trim_matches('"').to_string())
            .filter(|c| !c.is_empty())
            .collect();
        rest = rest[e + 1..].trim_start();
    }
    let upper = rest.to_ascii_uppercase();
    // Server-side Parquet / Arrow IPC files: `FROM|TO '<path>' [(FORMAT parquet)]`.
    // Text/CSV server files stay unsupported over the wire.
    for (kw, from) in [("FROM '", true), ("TO '", false)] {
        if upper.starts_with(kw) {
            let after = &rest[kw.len()..];
            let end = after.find('\'')?;
            let path = after[..end].to_string();
            let opts = after[end + 1..].to_ascii_lowercase();
            let fmt = ["parquet", "arrows", "arrow", "ipc", "feather"]
                .iter()
                .find(|f| {
                    opts.contains(&format!("format {f}")) || opts.contains(&format!("format '{f}'"))
                })
                .and_then(|f| crate::file_formats::FileFormat::from_name(f))
                .or_else(|| crate::file_formats::FileFormat::from_path(&path))?;
            if from && is_query {
                return None;
            }
            return Some(CopySpec {
                target,
                is_query,
                columns,
                from_stdin: from,
                csv: false,
                header: false,
                delimiter: ',',
                null: String::new(),
                file: Some((path, fmt)),
            });
        }
    }
    let from_stdin = if upper.starts_with("FROM STDIN") {
        true
    } else if upper.starts_with("TO STDOUT") {
        false
    } else {
        return None; // server-side text files are not supported over the wire
    };
    let opts = rest[if from_stdin { 10 } else { 9 }..].to_string();
    let ou = opts.to_ascii_uppercase();
    let csv = ou.contains("CSV");
    let header = ou.contains("HEADER") && !ou.contains("HEADER FALSE") && !ou.contains("HEADER 0");
    let quoted = |key: &str| -> Option<String> {
        let i = ou.find(key)?;
        let after = &opts[i + key.len()..];
        let a = after.find('\'')?;
        let b = after[a + 1..].find('\'')?;
        Some(after[a + 1..a + 1 + b].to_string())
    };
    let delimiter = quoted("DELIMITER")
        .and_then(|d| {
            if d == "\\t" {
                Some('\t')
            } else {
                d.chars().next()
            }
        })
        .unwrap_or(if csv { ',' } else { '\t' });
    let null = quoted("NULL").unwrap_or_else(|| if csv { String::new() } else { "\\N".into() });
    Some(CopySpec {
        target,
        is_query,
        columns,
        from_stdin,
        csv,
        header,
        delimiter,
        null,
        file: None,
    })
}

/// Resolve a COPY file path inside `JOULEDB_COPY_DIR`. Server-side file
/// COPY is off unless that directory is configured; relative paths are
/// taken inside it and absolute ones must stay under it (no `..` escape).
fn copy_file_path(path: &str, for_write: bool) -> Result<std::path::PathBuf, String> {
    let root = std::env::var_os("JOULEDB_COPY_DIR").ok_or_else(|| {
        "server-side COPY files are disabled; set JOULEDB_COPY_DIR to the directory COPY may read and write".to_string()
    })?;
    let root = std::fs::canonicalize(&root).map_err(|e| format!("JOULEDB_COPY_DIR: {e}"))?;
    let p = std::path::Path::new(path);
    if p.is_absolute() && !p.starts_with(&root) {
        return Err(format!("{path} is outside JOULEDB_COPY_DIR"));
    }
    let joined = if p.is_absolute() {
        p.to_path_buf()
    } else {
        root.join(p)
    };
    let check = if for_write {
        let parent = joined.parent().ok_or("bad path")?;
        std::fs::canonicalize(parent)
            .map_err(|e| format!("{}: {e}", parent.display()))?
            .join(joined.file_name().ok_or("bad path")?)
    } else {
        std::fs::canonicalize(&joined).map_err(|e| format!("{path}: {e}"))?
    };
    if !check.starts_with(&root) {
        return Err(format!("{path} is outside JOULEDB_COPY_DIR"));
    }
    Ok(check)
}

/// COPY to/from a server-side Parquet or Arrow IPC file.
fn copy_file(
    spec: &CopySpec,
    executor: &Arc<dyn QueryExecutor>,
    conn_state: &mut ConnectionState,
    timeout: Option<u64>,
) -> Result<usize, (String, String)> {
    let (path, fmt) = spec.file.clone().expect("file COPY");
    let bad = |m: String| ("58P01".to_string(), m);
    if spec.from_stdin {
        crate::query::check_write_permission(
            &conn_state.user_id,
            &conn_state.roles,
            &format!("INSERT INTO {} VALUES (1)", spec.target),
        )
        .map_err(|e| (e.code, e.message))?;
        let p = copy_file_path(&path, false).map_err(bad)?;
        let p_str = p.to_str().unwrap_or(&path);
        let t_read = std::time::Instant::now();
        if fmt == crate::file_formats::FileFormat::Parquet && conn_state.session_id.is_none() {
            let mut total_inserted = 0usize;
            let mut streamed = true;
            let mut chunk_err: Option<(String, String)> = None;
            crate::file_formats::for_each_parquet_batch_group_owned(
                p_str,
                16,
                |chunk, total_hint| match executor.bulk_insert_arrow_owned_with_hint(
                    &spec.target,
                    &spec.columns,
                    chunk,
                    total_hint,
                ) {
                    Some(Ok(n)) => {
                        total_inserted += n;
                        Ok(true)
                    }
                    Some(Err(e)) => {
                        chunk_err = Some((e.code, e.message));
                        Ok(false)
                    }
                    None if total_inserted == 0 => {
                        streamed = false;
                        Ok(false)
                    }
                    None => {
                        chunk_err = Some((
                            "22000".to_string(),
                            "Parquet row-group schema changed mid-stream".to_string(),
                        ));
                        Ok(false)
                    }
                },
            )
            .map_err(bad)?;
            if let Some(e) = chunk_err {
                return Err(e);
            }
            if streamed {
                if std::env::var_os("JOULEDB_INGEST_TRACE").is_some() {
                    eprintln!(
                        "copy_file parquet_stream total={:?} rows={}",
                        t_read.elapsed(),
                        total_inserted
                    );
                }
                return Ok(total_inserted);
            }
        }
        let batches = crate::file_formats::read_file(p_str, fmt).map_err(bad)?;
        if conn_state.session_id.is_none() {
            // Not in a transaction: typed columns straight into the store.
            let t_ins = std::time::Instant::now();
            match executor.bulk_insert_arrow(&spec.target, &spec.columns, &batches) {
                Some(Ok(n)) => {
                    if std::env::var_os("JOULEDB_INGEST_TRACE").is_some() {
                        eprintln!(
                            "copy_file columnar read={:?} insert={:?} batches={}",
                            t_ins - t_read,
                            t_ins.elapsed(),
                            batches.len()
                        );
                    }
                    return Ok(n);
                }
                Some(Err(e)) => return Err((e.code, e.message)),
                None => {}
            }
        }
        let t_dec = std::time::Instant::now();
        let (file_cols, mut rows) =
            crate::file_formats::batches_to_values(&batches).map_err(bad)?;
        if std::env::var_os("JOULEDB_INGEST_TRACE").is_some() {
            eprintln!(
                "copy_file read={:?} decode={:?}",
                t_dec - t_read,
                t_dec.elapsed()
            );
        }
        let cols = if spec.columns.is_empty() {
            file_cols
        } else {
            spec.columns.clone()
        };
        if rows.is_empty() {
            return Ok(0);
        }
        if conn_state.session_id.is_none() {
            // Not in a transaction: typed rows straight into the store.
            match executor.bulk_insert_values(&spec.target, &cols, &mut rows) {
                Some(Ok(n)) => return Ok(n),
                Some(Err(e)) => return Err((e.code, e.message)),
                None => {} // not eligible here: batched INSERTs below
            }
        }
        // Inside BEGIN..COMMIT (or not bulk-eligible): batched INSERTs through
        // the session, so the rows commit or roll back with the transaction.
        let col_list = format!(" ({})", cols.join(", "));
        let mut total = 0usize;
        for chunk in rows.chunks(COPY_BATCH_ROWS) {
            let values: Vec<String> = chunk
                .iter()
                .map(|r| {
                    format!(
                        "({})",
                        r.iter().map(ast_literal).collect::<Vec<_>>().join(", ")
                    )
                })
                .collect();
            let sql = format!(
                "INSERT INTO {}{} VALUES {}",
                spec.target,
                col_list,
                values.join(", ")
            );
            run_statement(&sql, executor, conn_state, timeout)
                .map_err(|e| (e.code, format!("COPY row {}: {}", total + 1, e.message)))?;
            total += chunk.len();
        }
        Ok(total)
    } else {
        let query = if spec.is_query {
            spec.target.clone()
        } else if spec.columns.is_empty() {
            format!("SELECT * FROM {}", spec.target)
        } else {
            format!("SELECT {} FROM {}", spec.columns.join(", "), spec.target)
        };
        let resp = run_statement(&query, executor, conn_state, timeout)
            .map_err(|e| (e.code, e.message))?;
        let p = copy_file_path(&path, true).map_err(bad)?;
        crate::file_formats::write_file(p.to_str().unwrap_or(&path), fmt, &resp.columns, &resp.rows)
            .map_err(bad)
    }
}

/// Split one line of COPY text format (backslash escapes) into fields.
fn split_copy_text(line: &str, delim: char, null: &str) -> Vec<Option<String>> {
    line.split(delim)
        .map(|f| {
            if f == null {
                return None;
            }
            let mut out = String::with_capacity(f.len());
            let mut it = f.chars();
            while let Some(c) = it.next() {
                if c == '\\' {
                    match it.next() {
                        Some('t') => out.push('\t'),
                        Some('n') => out.push('\n'),
                        Some('r') => out.push('\r'),
                        Some('\\') => out.push('\\'),
                        Some(o) => out.push(o),
                        None => {}
                    }
                } else {
                    out.push(c);
                }
            }
            Some(out)
        })
        .collect()
}

/// Parse CSV records (quotes, doubled quotes, embedded newlines).
pub(crate) fn split_csv(data: &str, delim: char, null: &str) -> Vec<Vec<Option<String>>> {
    // Without quotes every record is one line: split large inputs at line
    // boundaries and parse the pieces in parallel (same rows, same order).
    const PAR_MIN: usize = 1 << 20;
    if data.len() >= PAR_MIN && delim != '\n' && !data.as_bytes().contains(&b'"') {
        use rayon::prelude::*;
        let pieces = rayon::current_num_threads().max(1) * 4;
        let step = data.len() / pieces + 1;
        let mut cuts = vec![0usize];
        let mut at = 0;
        while at + step < data.len() {
            match data.as_bytes()[at + step..]
                .iter()
                .position(|&b| b == b'\n')
            {
                Some(p) => {
                    at = at + step + p + 1;
                    cuts.push(at);
                }
                None => break,
            }
        }
        cuts.push(data.len());
        cuts.dedup();
        return cuts
            .par_windows(2)
            .map(|w| split_csv_seq(&data[w[0]..w[1]], delim, null))
            .flatten_iter()
            .collect();
    }
    split_csv_seq(data, delim, null)
}

fn split_csv_seq(data: &str, delim: char, null: &str) -> Vec<Vec<Option<String>>> {
    let mut rows = Vec::new();
    let mut row: Vec<Option<String>> = Vec::new();
    let mut field = String::new();
    let (mut in_q, mut was_q) = (false, false);
    let mut chars = data.chars().peekable();
    let finish = |field: &mut String, was_q: &mut bool, row: &mut Vec<Option<String>>| {
        let v = if !*was_q && field == null {
            None
        } else {
            Some(std::mem::take(field))
        };
        field.clear();
        *was_q = false;
        row.push(v);
    };
    while let Some(c) = chars.next() {
        if in_q {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    field.push('"');
                    chars.next();
                } else {
                    in_q = false;
                }
            } else {
                field.push(c);
            }
        } else if c == '"' {
            in_q = true;
            was_q = true;
        } else if c == delim {
            finish(&mut field, &mut was_q, &mut row);
        } else if c == '\n' || c == '\r' {
            if c == '\r' && chars.peek() == Some(&'\n') {
                chars.next();
            }
            finish(&mut field, &mut was_q, &mut row);
            if !(row.len() == 1 && row[0].as_deref() == Some("")) || was_q {
                rows.push(std::mem::take(&mut row));
            }
            row.clear();
        } else {
            field.push(c);
        }
    }
    if !field.is_empty() || !row.is_empty() || was_q {
        finish(&mut field, &mut was_q, &mut row);
        rows.push(row);
    }
    rows
}

/// Typed value -> SQL literal for the in-transaction file COPY path.
/// Strings stay quoted (never re-typed as numbers); arrays and objects go
/// in as their JSON text; bytes as a hex string.
fn ast_literal(v: &joule_db_query::ast::Value) -> String {
    use joule_db_query::ast::Value as V;
    let q = |s: &str| format!("'{}'", s.replace('\'', "''"));
    match v {
        V::Null => "NULL".into(),
        V::Bool(b) => {
            if *b {
                "TRUE".into()
            } else {
                "FALSE".into()
            }
        }
        V::Int(i) => i.to_string(),
        V::Float(f) if f.is_finite() => {
            let t = f.to_string();
            if t.contains(['.', 'e', 'E']) {
                t
            } else {
                format!("{t}.0")
            }
        }
        V::Float(f) => q(&f.to_string()),
        V::String(s) | V::Uuid(s) => q(s),
        V::Timestamp(t) => t.to_string(),
        V::Bytes(b) => q(&b.iter().map(|x| format!("{x:02x}")).collect::<String>()),
        V::Array(_) | V::Object(_) | V::Vector(_) => {
            q(&crate::amorphic_adapter::ast_to_json(v).to_string())
        }
    }
}

fn sql_literal(v: &Option<String>) -> String {
    match v {
        None => "NULL".into(),
        Some(s) => {
            let t = s.trim();
            let numeric = !t.is_empty()
                && t.parse::<f64>().map(|f| f.is_finite()).unwrap_or(false)
                && !t.starts_with('+')
                && !(t.len() > 1 && t.starts_with('0') && !t.starts_with("0."));
            if numeric {
                t.to_string()
            } else {
                format!("'{}'", s.replace('\'', "''"))
            }
        }
    }
}

fn csv_field(s: &str, delim: char) -> String {
    if s.contains(delim) || s.contains('"') || s.contains('\n') || s.contains('\r') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn copy_text_field(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('\t', "\\t")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}

async fn read_copy_message<R: AsyncReadExt + Unpin>(
    reader: &mut R,
) -> Result<(u8, Vec<u8>), PgWireError> {
    let t = reader
        .read_u8()
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;
    let len = reader
        .read_i32()
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;
    let n = (len as usize).saturating_sub(4);
    if n > MAX_PGWIRE_MESSAGE_SIZE {
        return Err(PgWireError::Protocol(format!(
            "CopyData message too large ({n} bytes)"
        )));
    }
    let mut body = vec![0u8; n];
    reader
        .read_exact(&mut body)
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;
    Ok((t, body))
}

/// Rows per INSERT statement issued for COPY FROM.
const COPY_BATCH_ROWS: usize = 500;

async fn handle_copy<R, W>(
    spec: CopySpec,
    reader: &mut R,
    writer: &mut W,
    executor: &Arc<dyn QueryExecutor>,
    conn_state: &mut ConnectionState,
    timeout: Option<u64>,
) -> Result<(), PgWireError>
where
    R: AsyncReadExt + Unpin,
    W: AsyncWriteExt + Unpin,
{
    if spec.file.is_some() {
        match copy_file(&spec, executor, conn_state, timeout) {
            Ok(n) => write_command_complete(writer, &format!("COPY {n}")).await?,
            Err((code, msg)) => {
                conn_state.set_error_in_transaction();
                write_error_response(writer, &code, &msg).await?;
            }
        }
        return Ok(());
    }
    if spec.from_stdin {
        if spec.is_query {
            write_error_response(writer, "42601", "COPY (query) FROM STDIN is not valid").await?;
            return Ok(());
        }
        if let Err(e) = crate::query::check_write_permission(
            &conn_state.user_id,
            &conn_state.roles,
            &format!("INSERT INTO {} VALUES (1)", spec.target),
        ) {
            write_error_response(writer, &e.code, &e.message).await?;
            return Ok(());
        }
        // CopyInResponse: overall text format, per-column text
        let n = spec.columns.len() as i16;
        let mut b = vec![0u8];
        b.extend_from_slice(&n.to_be_bytes());
        for _ in 0..n {
            b.extend_from_slice(&0i16.to_be_bytes());
        }
        write_message(writer, b'G', &b).await?;
        writer
            .flush()
            .await
            .map_err(|e| PgWireError::Io(e.to_string()))?;
        let mut data = Vec::new();
        loop {
            let (t, body) = read_copy_message(reader).await?;
            match t {
                b'd' => data.extend_from_slice(&body),
                b'c' => break,
                b'f' => {
                    let msg = String::from_utf8_lossy(&body)
                        .trim_end_matches('\0')
                        .to_string();
                    conn_state.set_error_in_transaction();
                    write_error_response(
                        writer,
                        "57014",
                        &format!("COPY from stdin failed: {msg}"),
                    )
                    .await?;
                    return Ok(());
                }
                b'H' | b'S' => {} // Flush/Sync may arrive mid-copy in extended mode
                other => {
                    return Err(PgWireError::Protocol(format!(
                        "unexpected message '{}' during COPY",
                        other as char
                    )));
                }
            }
        }
        let t_recv = std::time::Instant::now();
        let text = String::from_utf8_lossy(&data);
        let mut rows: Vec<Vec<Option<String>>> = if spec.csv {
            split_csv(&text, spec.delimiter, &spec.null)
        } else {
            text.lines()
                .filter(|l| *l != "\\.")
                .map(|l| split_copy_text(l, spec.delimiter, &spec.null))
                .collect()
        };
        if spec.header && !rows.is_empty() {
            rows.remove(0);
        }
        if std::env::var_os("JOULEDB_INGEST_TRACE").is_some() {
            eprintln!(
                "copy stdin bytes={} parse={:?}",
                data.len(),
                t_recv.elapsed()
            );
        }
        let cols = if spec.columns.is_empty() {
            String::new()
        } else {
            format!(" ({})", spec.columns.join(", "))
        };
        if conn_state.session_id.is_none() {
            let t0 = std::time::Instant::now();
            if let Some(r) = executor.bulk_copy(&spec.target, &spec.columns, &rows) {
                match r {
                    Ok(n) => {
                        if std::env::var_os("JOULEDB_INGEST_TRACE").is_some() {
                            eprintln!("copy direct rows={n} {:?}", t0.elapsed());
                        }
                        write_command_complete(writer, &format!("COPY {n}")).await?;
                    }
                    Err(e) => {
                        conn_state.set_error_in_transaction();
                        write_error_response(writer, &e.code, &e.message).await?;
                    }
                }
                return Ok(());
            }
        }
        let mut total = 0usize;
        let trace = std::env::var_os("JOULEDB_INGEST_TRACE").is_some();
        let (mut t_fmt, mut t_run) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        for chunk in rows.chunks(COPY_BATCH_ROWS) {
            let t0 = std::time::Instant::now();
            let values: Vec<String> = chunk
                .iter()
                .map(|r| {
                    format!(
                        "({})",
                        r.iter().map(sql_literal).collect::<Vec<_>>().join(", ")
                    )
                })
                .collect();
            let sql = format!(
                "INSERT INTO {}{} VALUES {}",
                spec.target,
                cols,
                values.join(", ")
            );
            let t1 = std::time::Instant::now();
            t_fmt += t1 - t0;
            let r = run_statement(&sql, executor, conn_state, timeout);
            t_run += t1.elapsed();
            if let Err(e) = r {
                conn_state.set_error_in_transaction();
                write_error_response(
                    writer,
                    &e.code,
                    &format!("COPY row {}: {}", total + 1, e.message),
                )
                .await?;
                return Ok(());
            }
            total += chunk.len();
        }
        if trace {
            eprintln!("copy rows={total} format={t_fmt:?} insert={t_run:?}");
        }
        write_command_complete(writer, &format!("COPY {total}")).await?;
        return Ok(());
    }
    // COPY ... TO STDOUT
    let query = if spec.is_query {
        spec.target.clone()
    } else if spec.columns.is_empty() {
        format!("SELECT * FROM {}", spec.target)
    } else {
        format!("SELECT {} FROM {}", spec.columns.join(", "), spec.target)
    };
    let resp = match run_statement(&query, executor, conn_state, timeout) {
        Ok(r) => r,
        Err(e) => {
            conn_state.set_error_in_transaction();
            write_error_response(writer, &e.code, &e.message).await?;
            return Ok(());
        }
    };
    let n = resp.columns.len() as i16;
    let mut b = vec![0u8];
    b.extend_from_slice(&n.to_be_bytes());
    for _ in 0..n {
        b.extend_from_slice(&0i16.to_be_bytes());
    }
    write_message(writer, b'H', &b).await?;
    let d = spec.delimiter.to_string();
    let line = |vals: Vec<String>| format!("{}\n", vals.join(&d));
    if spec.header {
        let h = resp.columns.iter().map(|c| {
            if spec.csv {
                csv_field(c, spec.delimiter)
            } else {
                copy_text_field(c)
            }
        });
        write_message(writer, b'd', line(h.collect()).as_bytes()).await?;
    }
    for r in &resp.rows {
        let vals = r
            .iter()
            .map(|v| match v {
                serde_json::Value::Null => spec.null.clone(),
                other => {
                    let t = text_value(other);
                    if spec.csv {
                        csv_field(&t, spec.delimiter)
                    } else {
                        copy_text_field(&t)
                    }
                }
            })
            .collect();
        write_message(writer, b'd', line(vals).as_bytes()).await?;
    }
    write_message(writer, b'c', &[]).await?;
    write_command_complete(writer, &format!("COPY {}", resp.rows.len())).await?;
    Ok(())
}

fn bound_sql(p: &Portal) -> String {
    if p.params.is_empty() {
        p.sql.clone()
    } else {
        substitute_params(&p.sql, &p.params)
    }
}

fn count_placeholders(sql: &str) -> usize {
    let b = sql.as_bytes();
    let mut max = 0usize;
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'$' {
            let mut j = i + 1;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            if let Ok(n) = sql[i + 1..j].parse::<usize>() {
                max = max.max(n);
            }
            i = j;
        } else {
            i += 1;
        }
    }
    max
}

/// Statements whose result has columns, so Describe should report them (`0` heap allocs!).
fn returns_rows(sql: &str) -> bool {
    let w = first_sql_word_bytes(sql);
    w.eq_ignore_ascii_case(b"SELECT")
        || w.eq_ignore_ascii_case(b"WITH")
        || w.eq_ignore_ascii_case(b"VALUES")
        || w.eq_ignore_ascii_case(b"SHOW")
        || w.eq_ignore_ascii_case(b"TABLE")
        || w.eq_ignore_ascii_case(b"EXPLAIN")
        || contains_ascii_ci(sql.as_bytes(), b" returning ")
}

/// Decode one Bind parameter using its format code and declared type OID (`0` `String` allocs for numeric/bool!).
fn decode_param(raw: &[u8], fmt: i16, oid: i32) -> serde_json::Value {
    use serde_json::Value;
    if fmt == 1 {
        let int = |b: &[u8]| -> Option<i64> {
            Some(match b.len() {
                2 => i16::from_be_bytes(b.try_into().ok()?) as i64,
                4 => i32::from_be_bytes(b.try_into().ok()?) as i64,
                8 => i64::from_be_bytes(b.try_into().ok()?),
                _ => return None,
            })
        };
        let v = match oid {
            16 => raw.first().map(|b| Value::Bool(*b != 0)),
            20 | 21 | 23 => int(raw).map(Value::from),
            700 => raw
                .try_into()
                .ok()
                .map(|a| Value::from(f32::from_be_bytes(a) as f64)),
            701 => raw
                .try_into()
                .ok()
                .map(|a| Value::from(f64::from_be_bytes(a))),
            _ => None,
        };
        return v.unwrap_or_else(|| Value::String(String::from_utf8_lossy(raw).into_owned()));
    }
    if let Ok(s) = std::str::from_utf8(raw) {
        let trimmed = s.trim();
        match oid {
            20 | 21 | 23 | 26 => {
                if let Ok(i) = trimmed.parse::<i64>() {
                    return Value::from(i);
                }
            }
            700 | 701 | 1700 => {
                if let Ok(f) = trimmed.parse::<f64>()
                    && f.is_finite()
                {
                    return Value::from(f);
                }
            }
            16 => match trimmed {
                "t" | "true" | "TRUE" | "1" | "on" | "yes" => return Value::Bool(true),
                "f" | "false" | "FALSE" | "0" | "off" | "no" => return Value::Bool(false),
                _ => {}
            },
            _ => {}
        }
        return Value::String(s.to_string());
    }
    let text = String::from_utf8_lossy(raw).into_owned();
    Value::String(text)
}

fn result_format(formats: &[i16], i: usize) -> i16 {
    match formats.len() {
        0 => 0,
        1 => formats[0],
        _ => formats.get(i).copied().unwrap_or(0),
    }
}

fn fill_column_oids(rows: &[Vec<serde_json::Value>], ncols: usize, formats: &[i16], dst: &mut [i32]) {
    for (c, slot) in dst.iter_mut().enumerate().take(ncols) {
        let (mut ints, mut nums, mut bools, mut other, mut wide) = (0, 0, 0, 0, false);
        let mut first_other: Option<&serde_json::Value> = None;
        for r in rows {
            match r.get(c) {
                None | Some(serde_json::Value::Null) => {}
                Some(serde_json::Value::Bool(_)) => bools += 1,
                Some(serde_json::Value::Number(n)) => {
                    if let Some(i) = n.as_i64() {
                        ints += 1;
                        wide |= i32::try_from(i).is_err();
                    } else {
                        nums += 1;
                    }
                }
                Some(v) => {
                    other += 1;
                    first_other.get_or_insert(v);
                }
            }
        }
        let binary = result_format(formats, c) == 1;
        *slot = if other == 0 && bools == 0 && nums == 0 && ints > 0 {
            if wide { 20 } else { 23 }
        } else if other == 0 && bools == 0 && nums > 0 {
            701
        } else if other == 0 && bools > 0 && ints + nums == 0 {
            16
        } else if other > 0 && ints + nums + bools == 0 && !binary {
            first_other.map(value_to_pg_oid).unwrap_or(25)
        } else {
            25
        };
    }
}

/// One type OID per column, consistent across every row (binary encoding
/// needs that). Integers widen to int8, mixed numbers to float8; a binary
/// column that is neither number nor bool is sent as text.
fn column_oids(rows: &[Vec<serde_json::Value>], ncols: usize, formats: &[i16]) -> Vec<i32> {
    let mut out = vec![25i32; ncols];
    fill_column_oids(rows, ncols, formats, &mut out);
    out
}

async fn write_row_description_fmt<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    columns: &[String],
    oids: &[i32],
    formats: &[i16],
) -> Result<(), PgWireError> {
    let mut body = Vec::new();
    body.extend_from_slice(&(columns.len() as i16).to_be_bytes());
    for (i, col) in columns.iter().enumerate() {
        body.extend_from_slice(col.as_bytes());
        body.push(0);
        body.extend_from_slice(&0i32.to_be_bytes());
        body.extend_from_slice(&0i16.to_be_bytes());
        let oid = oids.get(i).copied().unwrap_or(25);
        body.extend_from_slice(&oid.to_be_bytes());
        let size: i16 = match oid {
            16 => 1,
            23 => 4,
            20 | 701 => 8,
            _ => -1,
        };
        body.extend_from_slice(&size.to_be_bytes());
        body.extend_from_slice(&(-1i32).to_be_bytes());
        body.extend_from_slice(&result_format(formats, i).to_be_bytes());
    }
    write_message(writer, b'T', &body).await
}

fn text_value(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Number(n) => n.to_string(),
        serde_json::Value::Bool(b) => if *b { "t" } else { "f" }.to_string(),
        other => other.to_string(),
    }
}

async fn write_data_row_fmt<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    row: &[serde_json::Value],
    oids: &[i32],
    formats: &[i16],
) -> Result<(), PgWireError> {
    if formats.iter().all(|f| *f == 0) {
        return write_data_row(writer, row).await;
    }
    let mut stack_frame = [0u8; 256];
    stack_frame[0] = b'D';
    let ncols_be = (row.len() as i16).to_be_bytes();
    stack_frame[5] = ncols_be[0];
    stack_frame[6] = ncols_be[1];
    let mut sp = 7usize;
    let mut overflow = false;
    let mut int_buf = [0u8; 24];

    for (i, v) in row.iter().enumerate() {
        if v.is_null() {
            if sp + 4 > stack_frame.len() {
                overflow = true;
                break;
            }
            stack_frame[sp..sp + 4].copy_from_slice(&(-1i32).to_be_bytes());
            sp += 4;
            continue;
        }
        if result_format(formats, i) == 1 {
            match (oids.get(i).copied().unwrap_or(25), v) {
                (16, serde_json::Value::Bool(b)) => {
                    if sp + 5 > stack_frame.len() {
                        overflow = true;
                        break;
                    }
                    stack_frame[sp..sp + 4].copy_from_slice(&1i32.to_be_bytes());
                    stack_frame[sp + 4] = *b as u8;
                    sp += 5;
                }
                (23, serde_json::Value::Number(n)) => {
                    if sp + 8 > stack_frame.len() {
                        overflow = true;
                        break;
                    }
                    stack_frame[sp..sp + 4].copy_from_slice(&4i32.to_be_bytes());
                    stack_frame[sp + 4..sp + 8]
                        .copy_from_slice(&(n.as_i64().unwrap_or(0) as i32).to_be_bytes());
                    sp += 8;
                }
                (20, serde_json::Value::Number(n)) => {
                    if sp + 12 > stack_frame.len() {
                        overflow = true;
                        break;
                    }
                    stack_frame[sp..sp + 4].copy_from_slice(&8i32.to_be_bytes());
                    stack_frame[sp + 4..sp + 12]
                        .copy_from_slice(&n.as_i64().unwrap_or(0).to_be_bytes());
                    sp += 12;
                }
                (701, serde_json::Value::Number(n)) => {
                    if sp + 12 > stack_frame.len() {
                        overflow = true;
                        break;
                    }
                    stack_frame[sp..sp + 4].copy_from_slice(&8i32.to_be_bytes());
                    stack_frame[sp + 4..sp + 12]
                        .copy_from_slice(&n.as_f64().unwrap_or(0.0).to_be_bytes());
                    sp += 12;
                }
                (_, serde_json::Value::String(s)) => {
                    let sb = s.as_bytes();
                    if sp + 4 + sb.len() > stack_frame.len() {
                        overflow = true;
                        break;
                    }
                    stack_frame[sp..sp + 4].copy_from_slice(&(sb.len() as i32).to_be_bytes());
                    stack_frame[sp + 4..sp + 4 + sb.len()].copy_from_slice(sb);
                    sp += 4 + sb.len();
                }
                _ => {
                    overflow = true;
                    break;
                }
            }
        } else {
            match v {
                serde_json::Value::Number(n) if n.as_i64().is_some() => {
                    let ib = fmt_i64_stack(n.as_i64().unwrap_or(0), &mut int_buf);
                    if sp + 4 + ib.len() > stack_frame.len() {
                        overflow = true;
                        break;
                    }
                    stack_frame[sp..sp + 4].copy_from_slice(&(ib.len() as i32).to_be_bytes());
                    stack_frame[sp + 4..sp + 4 + ib.len()].copy_from_slice(ib);
                    sp += 4 + ib.len();
                }
                serde_json::Value::String(s) => {
                    let sb = s.as_bytes();
                    if sp + 4 + sb.len() > stack_frame.len() {
                        overflow = true;
                        break;
                    }
                    stack_frame[sp..sp + 4].copy_from_slice(&(sb.len() as i32).to_be_bytes());
                    stack_frame[sp + 4..sp + 4 + sb.len()].copy_from_slice(sb);
                    sp += 4 + sb.len();
                }
                serde_json::Value::Bool(b) => {
                    if sp + 5 > stack_frame.len() {
                        overflow = true;
                        break;
                    }
                    stack_frame[sp..sp + 4].copy_from_slice(&1i32.to_be_bytes());
                    stack_frame[sp + 4] = if *b { b't' } else { b'f' };
                    sp += 5;
                }
                _ => {
                    overflow = true;
                    break;
                }
            }
        }
    }
    if !overflow {
        let len_be = ((sp - 1) as i32).to_be_bytes();
        stack_frame[1..5].copy_from_slice(&len_be);
        return writer
            .write_all(&stack_frame[..sp])
            .await
            .map_err(|e| PgWireError::Io(e.to_string()));
    }

    let mut body = Vec::new();
    body.extend_from_slice(&ncols_be);
    for (i, v) in row.iter().enumerate() {
        if v.is_null() {
            body.extend_from_slice(&(-1i32).to_be_bytes());
            continue;
        }
        let bytes: Vec<u8> = if result_format(formats, i) == 1 {
            match (oids.get(i).copied().unwrap_or(25), v) {
                (16, serde_json::Value::Bool(b)) => vec![*b as u8],
                (23, serde_json::Value::Number(n)) => {
                    (n.as_i64().unwrap_or(0) as i32).to_be_bytes().to_vec()
                }
                (20, serde_json::Value::Number(n)) => {
                    n.as_i64().unwrap_or(0).to_be_bytes().to_vec()
                }
                (701, serde_json::Value::Number(n)) => {
                    n.as_f64().unwrap_or(0.0).to_be_bytes().to_vec()
                }
                _ => text_value(v).into_bytes(),
            }
        } else {
            text_value(v).into_bytes()
        };
        body.extend_from_slice(&(bytes.len() as i32).to_be_bytes());
        body.extend_from_slice(&bytes);
    }
    write_message(writer, b'D', &body).await
}

/// Handle a simple query (Q message) — backward-compatible wrapper
async fn handle_simple_query<W: AsyncWriteExt + Unpin>(
    sql: &str,
    executor: &Arc<dyn QueryExecutor>,
    writer: &mut W,
    stats: &PgWireStats,
) -> Result<(), PgWireError> {
    let mut conn_state = ConnectionState::new();
    execute_and_write(sql, executor, writer, stats, &mut conn_state, None).await
}

// ============================================================================
// Message Writing Helpers
// ============================================================================

async fn write_message<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    tag: u8,
    body: &[u8],
) -> Result<(), PgWireError> {
    let length = (body.len() as i32) + 4;
    let lbytes = length.to_be_bytes();
    if body.len() <= 251 {
        let mut frame = [0u8; 256];
        frame[0] = tag;
        frame[1..5].copy_from_slice(&lbytes);
        frame[5..5 + body.len()].copy_from_slice(body);
        writer
            .write_all(&frame[..5 + body.len()])
            .await
            .map_err(|e| PgWireError::Io(e.to_string()))?;
    } else {
        let hdr = [tag, lbytes[0], lbytes[1], lbytes[2], lbytes[3]];
        writer
            .write_all(&hdr)
            .await
            .map_err(|e| PgWireError::Io(e.to_string()))?;
        writer
            .write_all(body)
            .await
            .map_err(|e| PgWireError::Io(e.to_string()))?;
    }
    Ok(())
}

async fn write_parameter_status<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    key: &str,
    value: &str,
) -> Result<(), PgWireError> {
    let mut body = Vec::new();
    body.extend_from_slice(key.as_bytes());
    body.push(0);
    body.extend_from_slice(value.as_bytes());
    body.push(0);
    write_message(writer, b'S', &body).await
}

async fn write_ready_for_query<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    status: u8,
) -> Result<(), PgWireError> {
    write_message(writer, b'Z', &[status]).await
}

async fn write_row_description<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    columns: &[String],
) -> Result<(), PgWireError> {
    write_row_description_typed(writer, columns, None).await
}

async fn write_row_description_typed<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    columns: &[String],
    type_oids: Option<&[i32]>,
) -> Result<(), PgWireError> {
    let mut body = Vec::new();
    // Number of fields
    body.extend_from_slice(&(columns.len() as i16).to_be_bytes());

    for (i, col) in columns.iter().enumerate() {
        // Field name (null-terminated)
        body.extend_from_slice(col.as_bytes());
        body.push(0);
        // Table OID (0 = not a table column)
        body.extend_from_slice(&0i32.to_be_bytes());
        // Column attribute number (0)
        body.extend_from_slice(&0i16.to_be_bytes());
        // Data type OID
        let oid = type_oids
            .and_then(|oids| oids.get(i).copied())
            .unwrap_or(25);
        body.extend_from_slice(&oid.to_be_bytes());
        // Data type size (-1 for variable length)
        body.extend_from_slice(&(-1i16).to_be_bytes());
        // Type modifier (-1)
        body.extend_from_slice(&(-1i32).to_be_bytes());
        // Format code (0 = text)
        body.extend_from_slice(&0i16.to_be_bytes());
    }

    write_message(writer, b'T', &body).await
}

#[inline]
fn fmt_i64_stack(mut val: i64, buf: &mut [u8; 24]) -> &[u8] {
    if val == 0 {
        buf[23] = b'0';
        return &buf[23..24];
    }
    let neg = val < 0;
    let mut mag: u64 = if neg {
        (val as i128).unsigned_abs() as u64
    } else {
        val as u64
    };
    let mut pos = 24usize;
    while mag > 0 {
        pos -= 1;
        buf[pos] = b'0' + (mag % 10) as u8;
        mag /= 10;
    }
    if neg {
        pos -= 1;
        buf[pos] = b'-';
    }
    &buf[pos..24]
}

async fn write_data_row<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    row: &[serde_json::Value],
) -> Result<(), PgWireError> {
    // Zero-heap-allocation stack frame `[b'D', len(4), ncols(2), ...]` for `<= 248`-byte OLTP rows!
    let mut stack_frame = [0u8; 256];
    stack_frame[0] = b'D';
    let ncols_be = (row.len() as i16).to_be_bytes();
    stack_frame[5] = ncols_be[0];
    stack_frame[6] = ncols_be[1];
    let mut sp = 7usize;
    let mut overflow = false;
    let mut int_buf = [0u8; 24];

    for value in row {
        match value {
            serde_json::Value::Null => {
                if sp + 4 > stack_frame.len() {
                    overflow = true;
                    break;
                }
                stack_frame[sp..sp + 4].copy_from_slice(&(-1i32).to_be_bytes());
                sp += 4;
            }
            serde_json::Value::Number(n) if n.as_i64().is_some() => {
                let i = n.as_i64().unwrap_or(0);
                let ib = fmt_i64_stack(i, &mut int_buf);
                if sp + 4 + ib.len() > stack_frame.len() {
                    overflow = true;
                    break;
                }
                stack_frame[sp..sp + 4].copy_from_slice(&(ib.len() as i32).to_be_bytes());
                stack_frame[sp + 4..sp + 4 + ib.len()].copy_from_slice(ib);
                sp += 4 + ib.len();
            }
            serde_json::Value::String(s) => {
                let sb = s.as_bytes();
                if sp + 4 + sb.len() > stack_frame.len() {
                    overflow = true;
                    break;
                }
                stack_frame[sp..sp + 4].copy_from_slice(&(sb.len() as i32).to_be_bytes());
                stack_frame[sp + 4..sp + 4 + sb.len()].copy_from_slice(sb);
                sp += 4 + sb.len();
            }
            serde_json::Value::Bool(b) => {
                if sp + 5 > stack_frame.len() {
                    overflow = true;
                    break;
                }
                stack_frame[sp..sp + 4].copy_from_slice(&1i32.to_be_bytes());
                stack_frame[sp + 4] = if *b { b't' } else { b'f' };
                sp += 5;
            }
            _ => {
                overflow = true;
                break;
            }
        }
    }

    if !overflow {
        let len_be = ((sp - 1) as i32).to_be_bytes();
        stack_frame[1..5].copy_from_slice(&len_be);
        return writer
            .write_all(&stack_frame[..sp])
            .await
            .map_err(|e| PgWireError::Io(e.to_string()));
    }

    let mut body = Vec::with_capacity(row.len() * 16 + 2);
    body.extend_from_slice(&ncols_be);
    for value in row {
        match value {
            serde_json::Value::Null => {
                body.extend_from_slice(&(-1i32).to_be_bytes());
            }
            serde_json::Value::Number(n) if n.as_i64().is_some() => {
                let ib = fmt_i64_stack(n.as_i64().unwrap_or(0), &mut int_buf);
                body.extend_from_slice(&(ib.len() as i32).to_be_bytes());
                body.extend_from_slice(ib);
            }
            serde_json::Value::String(s) => {
                let bytes = s.as_bytes();
                body.extend_from_slice(&(bytes.len() as i32).to_be_bytes());
                body.extend_from_slice(bytes);
            }
            serde_json::Value::Bool(b) => {
                body.extend_from_slice(&1i32.to_be_bytes());
                body.push(if *b { b't' } else { b'f' });
            }
            other => {
                let text = other.to_string();
                let bytes = text.as_bytes();
                body.extend_from_slice(&(bytes.len() as i32).to_be_bytes());
                body.extend_from_slice(bytes);
            }
        }
    }

    write_message(writer, b'D', &body).await
}

async fn write_command_complete<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    tag: &str,
) -> Result<(), PgWireError> {
    let mut body = Vec::new();
    body.extend_from_slice(tag.as_bytes());
    body.push(0);
    write_message(writer, b'C', &body).await
}

async fn write_empty_query_response<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
) -> Result<(), PgWireError> {
    write_message(writer, b'I', &[]).await
}

async fn write_error_response<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    code: &str,
    message: &str,
) -> Result<(), PgWireError> {
    let mut body = Vec::new();
    // Severity (localized)
    body.push(b'S');
    body.extend_from_slice(b"ERROR");
    body.push(0);
    // Severity (non-localized, required by protocol v3)
    body.push(b'V');
    body.extend_from_slice(b"ERROR");
    body.push(0);
    // SQLSTATE code
    body.push(b'C');
    let sqlstate = match code {
        "SYNTAX_ERROR" => "42601",
        "TABLE_NOT_FOUND" | "RELATION_NOT_FOUND" => "42P01",
        "COLUMN_NOT_FOUND" | "UNDEFINED_COLUMN" => "42703",
        "DUPLICATE_TABLE" | "TABLE_ALREADY_EXISTS" => "42P07",
        "UNIQUE_VIOLATION" | "DUPLICATE_KEY" => "23505",
        "NOT_NULL_VIOLATION" => "23502",
        "CHECK_VIOLATION" | "CHECK_CONSTRAINT" => "23514",
        "FOREIGN_KEY_VIOLATION" | "FK_VIOLATION" => "23503",
        "DIVISION_BY_ZERO" => "22012",
        "INVALID_TEXT_REPRESENTATION" => "22P02",
        "PERMISSION_DENIED" | "INSUFFICIENT_PRIVILEGE" => "42501",
        "UNDEFINED_FUNCTION" => "42883",
        "TRANSACTION_ERROR" | "IN_FAILED_SQL_TRANSACTION" => "25P02",
        "DATA_EXCEPTION" => "22000",
        "EXECUTION_ERROR" => "P0001", // PL/pgSQL raise_exception
        // If the caller passes a 5-char SQLSTATE code directly, use it as-is
        c if c.len() == 5 => c,
        _ => "XX000",
    };
    body.extend_from_slice(sqlstate.as_bytes());
    body.push(0);
    // Message
    body.push(b'M');
    body.extend_from_slice(message.as_bytes());
    body.push(0);
    // Terminator
    body.push(0);

    write_message(writer, b'E', &body).await
}

// ============================================================================
// SCRAM-SHA-256 Authentication
// ============================================================================

/// Perform SCRAM-SHA-256 authentication over PgWire.
///
/// Protocol flow:
///   Server → AuthenticationSASL (type 10) with mechanism list
///   Client → SASLInitialResponse ('p' message)
///   Server → AuthenticationSASLContinue (type 11)
///   Client → SASLResponse ('p' message)
///   Server → AuthenticationSASLFinal (type 12)
///   Server → AuthenticationOk (type 0)
async fn do_scram_auth<R, W>(
    reader: &mut R,
    writer: &mut W,
    credentials: &crate::scram::ScramCredentials,
) -> Result<(), PgWireError>
where
    R: AsyncReadExt + Unpin,
    W: AsyncWriteExt + Unpin,
{
    // Step 1: Send AuthenticationSASL (type 10) with SCRAM-SHA-256 mechanism
    let mechanism = b"SCRAM-SHA-256\0";
    let msg_len = 4 + 4 + mechanism.len() + 1; // length + type + mechanism + final \0
    let mut auth_sasl = Vec::with_capacity(msg_len);
    auth_sasl.extend_from_slice(&(msg_len as i32).to_be_bytes());
    auth_sasl.extend_from_slice(&10i32.to_be_bytes()); // auth type 10 = SASL
    auth_sasl.extend_from_slice(mechanism);
    auth_sasl.push(0); // end of mechanism list
    writer
        .write_u8(b'R')
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;
    writer
        .write_all(&auth_sasl)
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;
    writer
        .flush()
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;

    // Step 2: Read SASLInitialResponse ('p' message)
    let msg_type = reader
        .read_u8()
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;
    if msg_type != b'p' {
        write_error_response(writer, "28P01", "Expected SASL initial response").await?;
        writer
            .flush()
            .await
            .map_err(|e| PgWireError::Io(e.to_string()))?;
        return Err(PgWireError::Auth("Expected SASL initial response".into()));
    }
    let msg_len = reader
        .read_i32()
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))? as usize;
    if msg_len < 4 || msg_len > 4096 {
        write_error_response(writer, "28P01", "Invalid SASL message length").await?;
        writer
            .flush()
            .await
            .map_err(|e| PgWireError::Io(e.to_string()))?;
        return Err(PgWireError::Auth("Invalid SASL message length".into()));
    }
    let mut body = vec![0u8; msg_len - 4];
    reader
        .read_exact(&mut body)
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;

    // Parse: mechanism_name\0 + client_first_length(4) + client_first_data
    let null_pos = body
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| PgWireError::Auth("malformed SASL initial response".into()))?;
    let _mechanism_name = &body[..null_pos]; // Should be "SCRAM-SHA-256"
    let rest = &body[null_pos + 1..];

    // Per PostgreSQL protocol: response_length(int32, -1 = none) + response_data
    if rest.len() < 4 {
        write_error_response(writer, "28P01", "SASL initial response too short").await?;
        writer
            .flush()
            .await
            .map_err(|e| PgWireError::Io(e.to_string()))?;
        return Err(PgWireError::Auth("SASL initial response too short".into()));
    }
    let client_first_len_raw = i32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]);
    let client_first_data = if client_first_len_raw == -1 || client_first_len_raw == 0 {
        // -1 = no initial response, 0 = empty response
        &rest[4..4]
    } else if client_first_len_raw > 0 {
        let len = client_first_len_raw as usize;
        if rest.len() >= 4 + len {
            &rest[4..4 + len]
        } else {
            // Length exceeds available data — use remainder (client may omit length prefix)
            &rest[4..]
        }
    } else {
        // Other negative values are protocol errors
        write_error_response(writer, "28P01", "Invalid SASL initial response length").await?;
        writer
            .flush()
            .await
            .map_err(|e| PgWireError::Io(e.to_string()))?;
        return Err(PgWireError::Auth(
            "Invalid SASL initial response length".into(),
        ));
    };

    let client_first = String::from_utf8_lossy(client_first_data).to_string();

    // Step 3: Process client-first, send AuthenticationSASLContinue (type 11)
    let mut scram_server = crate::scram::ScramServer::new(credentials);
    let server_first = scram_server
        .handle_client_first(&client_first)
        .map_err(|e| PgWireError::Auth(format!("SCRAM client-first: {}", e)))?;

    let server_first_bytes = server_first.as_bytes();
    let cont_len = 4 + 4 + server_first_bytes.len();
    let mut auth_cont = Vec::with_capacity(cont_len);
    auth_cont.extend_from_slice(&(cont_len as i32).to_be_bytes());
    auth_cont.extend_from_slice(&11i32.to_be_bytes()); // type 11 = SASLContinue
    auth_cont.extend_from_slice(server_first_bytes);
    writer
        .write_u8(b'R')
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;
    writer
        .write_all(&auth_cont)
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;
    writer
        .flush()
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;

    // Step 4: Read SASLResponse ('p' message)
    let msg_type = reader
        .read_u8()
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;
    if msg_type != b'p' {
        write_error_response(writer, "28P01", "Expected SASL response").await?;
        writer
            .flush()
            .await
            .map_err(|e| PgWireError::Io(e.to_string()))?;
        return Err(PgWireError::Auth("Expected SASL response".into()));
    }
    let msg_len = reader
        .read_i32()
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))? as usize;
    if msg_len < 4 || msg_len > 4096 {
        write_error_response(writer, "28P01", "Invalid SASL response length").await?;
        writer
            .flush()
            .await
            .map_err(|e| PgWireError::Io(e.to_string()))?;
        return Err(PgWireError::Auth("Invalid SASL response length".into()));
    }
    let mut client_final_body = vec![0u8; msg_len - 4];
    reader
        .read_exact(&mut client_final_body)
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;
    let client_final = String::from_utf8_lossy(&client_final_body).to_string();

    // Step 5: Verify proof, send AuthenticationSASLFinal (type 12)
    let server_final = match scram_server.handle_client_final(&client_final) {
        Ok(sf) => sf,
        Err(_) => {
            write_error_response(writer, "28P01", "password authentication failed").await?;
            writer
                .flush()
                .await
                .map_err(|e| PgWireError::Io(e.to_string()))?;
            return Err(PgWireError::Auth("SCRAM authentication failed".into()));
        }
    };

    let server_final_bytes = server_final.as_bytes();
    let final_len = 4 + 4 + server_final_bytes.len();
    let mut auth_final = Vec::with_capacity(final_len);
    auth_final.extend_from_slice(&(final_len as i32).to_be_bytes());
    auth_final.extend_from_slice(&12i32.to_be_bytes()); // type 12 = SASLFinal
    auth_final.extend_from_slice(server_final_bytes);
    writer
        .write_u8(b'R')
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;
    writer
        .write_all(&auth_final)
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;
    writer
        .flush()
        .await
        .map_err(|e| PgWireError::Io(e.to_string()))?;

    Ok(())
}

/// Try to look up SCRAM credentials for a user from the RBAC manager.
fn get_user_scram_credentials(
    rbac: &crate::rbac::RBACManager,
    username: &str,
) -> Option<crate::scram::ScramCredentials> {
    let user = rbac.get_user(username).ok()?;
    let password_hash = user.metadata.get("password_hash")?;
    crate::scram::credentials_from_json(password_hash)
}

// ============================================================================
// Error Types
// ============================================================================

#[derive(Debug, Clone)]
pub enum PgWireError {
    Io(String),
    Protocol(String),
    Query(String),
    Auth(String),
}

impl std::fmt::Display for PgWireError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {}", e),
            Self::Protocol(e) => write!(f, "Protocol error: {}", e),
            Self::Query(e) => write!(f, "Query error: {}", e),
            Self::Auth(e) => write!(f, "Authentication error: {}", e),
        }
    }
}

impl std::error::Error for PgWireError {}

// ============================================================================
// Prepared Statement Cache
// ============================================================================

/// A cached prepared statement
#[derive(Debug, Clone)]
pub struct CachedStatement {
    pub name: String,
    pub sql: String,
    pub param_count: usize,
    pub created_at: Instant,
}

/// LRU-based prepared statement cache
pub struct PreparedStatementCache {
    statements: HashMap<String, CachedStatement>,
    max_size: usize,
    access_order: VecDeque<String>,
}

impl PreparedStatementCache {
    pub fn new(max_size: usize) -> Self {
        Self {
            statements: HashMap::new(),
            max_size: max_size.max(1),
            access_order: VecDeque::new(),
        }
    }

    pub fn insert(&mut self, name: String, sql: String, param_count: usize) {
        // If key already exists, remove from access_order first
        if self.statements.contains_key(&name) {
            self.access_order.retain(|k| k != &name);
        } else {
            // Evict oldest if at capacity
            while self.statements.len() >= self.max_size {
                if let Some(oldest) = self.access_order.pop_front() {
                    self.statements.remove(&oldest);
                } else {
                    break;
                }
            }
        }

        self.statements.insert(
            name.clone(),
            CachedStatement {
                name: name.clone(),
                sql,
                param_count,
                created_at: Instant::now(),
            },
        );
        self.access_order.push_back(name);
    }

    pub fn get(&mut self, name: &str) -> Option<&CachedStatement> {
        if self.statements.contains_key(name) {
            // Skip `VecDeque::retain` + `String` allocation unless LRU pressure exists (`len >= max_size / 2`)
            // and `name` is not already at the back of `access_order`.
            if self.statements.len().saturating_mul(2) >= self.max_size
                && self.access_order.back().map(String::as_str) != Some(name)
            {
                self.access_order.retain(|k| k != name);
                self.access_order.push_back(name.to_string());
            }
            self.statements.get(name)
        } else {
            None
        }
    }

    pub fn remove(&mut self, name: &str) -> bool {
        if self.statements.remove(name).is_some() {
            self.access_order.retain(|k| k != name);
            true
        } else {
            false
        }
    }

    pub fn len(&self) -> usize {
        self.statements.len()
    }
}

// ============================================================================
// Connection State (Extended Query Protocol)
// ============================================================================

/// Pre-encoded zero-allocation Describe & Parse metadata cached per SQL string.
#[derive(Debug, Clone)]
struct CachedDescribePlan {
    sql_arc: Arc<str>,
    param_oids: Arc<[i32]>,
    total_params: usize,
    returns_rows: bool,
    select_cols: Option<Arc<[(String, i32)]>>,
    col_oids: Option<Arc<[i32]>>,
    /// Complete wire frame `[b'T', len(4), ncols(2), ...]` for default text-format `Describe` (`0` allocs!)
    prebuilt_text_row_desc: Option<Arc<[u8]>>,
    /// Complete wire frame `[b'T', len(4), ncols(2), ...]` for all-binary (`format = 1`) `Describe` (`0` allocs!)
    prebuilt_bin_row_desc: Option<Arc<[u8]>>,
}

/// Inline zero-hash, zero-String-key slot for prepared statements (`""` or named `_pg3_*`)
#[derive(Debug, Clone)]
struct UnnamedPreparedSlot {
    plan: Arc<CachedDescribePlan>,
    custom_oids: Option<Arc<[i32]>>,
    total_params_override: Option<usize>,
}

/// Inline zero-hash, zero-String-key slot for the unnamed portal `""`
#[derive(Debug, Clone)]
struct UnnamedPortalSlot {
    plan: Arc<CachedDescribePlan>,
    params: Vec<serde_json::Value>,
    result_formats: Vec<i16>,
    described: Option<Result<QueryResponse, QueryErrorResponse>>,
    described_oids_override: Option<Vec<i32>>,
}

/// Per-connection state for the extended query protocol
struct ConnectionState {
    prepared_statements: PreparedStatementCache,
    portals: HashMap<String, Portal>,
    unnamed_stmt: Option<UnnamedPreparedSlot>,
    named_stmts: rustc_hash::FxHashMap<String, UnnamedPreparedSlot>,
    unnamed_portal: Option<UnnamedPortalSlot>,
    transaction_status: u8, // b'I' = idle, b'T' = in transaction, b'E' = error
    /// Whether the client issued an explicit BEGIN (tracks T→E transitions)
    in_explicit_transaction: bool,
    /// User identity from startup params (for RBAC)
    user_id: String,
    /// User roles for write permission checks
    roles: Vec<String>,
    /// MVCC session from BEGIN, sent with every statement until COMMIT/ROLLBACK
    session_id: Option<String>,
    /// Parameter type OIDs declared in Parse, by statement name
    param_oids: HashMap<String, Vec<i32>>,
    /// Statically inferred result `(col_name, oid)` metadata cached at Parse time
    select_cols: HashMap<String, Option<Vec<(String, i32)>>>,
    /// Per-SQL cached `Arc<CachedDescribePlan>` across repeated `Parse` messages
    describe_cache: HashMap<String, Arc<CachedDescribePlan>>,
    /// Active Copy-on-Write SQL branch selected via `USE BRANCH` or `SET jouledb.branch`
    active_branch: Option<String>,
    /// Connection-scoped guardrail key for `SET jouledb.*` agent safety policies
    conn_guard_key: String,
    /// True once any `SET jouledb.*` guardrail statement has been issued on this connection
    has_custom_guardrails: bool,
}

/// A prepared statement parsed from a Parse message
#[derive(Debug, Clone)]
struct PreparedStatementEntry {
    sql: String,
    param_count: usize,
}

/// A portal created by a Bind message
#[derive(Debug, Clone)]
struct Portal {
    statement_name: String,
    sql: String,
    params: Vec<serde_json::Value>,
    /// Result-column format codes from Bind (0 text, 1 binary)
    result_formats: Vec<i16>,
    /// Result computed by Describe so Execute does not run it twice
    described: Option<Result<QueryResponse, QueryErrorResponse>>,
    /// Column OIDs sent in RowDescription so binary DataRow encoding matches byte-for-byte
    described_oids: Option<Vec<i32>>,
}

/// Substitute `$1`, `$2`, ... placeholders with bound parameter values.
///
/// Parameters are SQL-escaped: strings are single-quoted with internal quotes
/// doubled, NULLs become the literal `NULL`, and numbers/booleans pass through.
/// This is safe because the values come from the Bind message (already parsed),
/// not from concatenated user text.
fn substitute_params(sql: &str, params: &[serde_json::Value]) -> String {
    if params.is_empty() {
        return sql.to_string();
    }

    let mut result = String::with_capacity(sql.len() + params.len() * 8);
    let bytes = sql.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        // Check for $N placeholder (not inside a string literal)
        if bytes[i] == b'$' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
            // Parse the parameter number
            let start = i + 1;
            let mut end = start;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            if let Ok(idx) = sql[start..end].parse::<usize>() {
                if idx >= 1 && idx <= params.len() {
                    let val = &params[idx - 1];
                    match val {
                        serde_json::Value::Null => result.push_str("NULL"),
                        serde_json::Value::Bool(b) => {
                            result.push_str(if *b { "TRUE" } else { "FALSE" });
                        }
                        serde_json::Value::Number(n) => {
                            let s = n.to_string();
                            if s.starts_with('-') {
                                result.push('(');
                                result.push_str(&s);
                                result.push(')');
                            } else {
                                result.push_str(&s);
                            }
                        }
                        serde_json::Value::String(s) => {
                            // SQL-escape: single-quote with doubled internal quotes
                            result.push('\'');
                            for ch in s.chars() {
                                if ch == '\'' {
                                    result.push_str("''");
                                } else {
                                    result.push(ch);
                                }
                            }
                            result.push('\'');
                        }
                        _ => {
                            // Arrays/objects: serialize as JSON string
                            let json_str = val.to_string();
                            result.push('\'');
                            for ch in json_str.chars() {
                                if ch == '\'' {
                                    result.push_str("''");
                                } else {
                                    result.push(ch);
                                }
                            }
                            result.push('\'');
                        }
                    }
                    i = end;
                    continue;
                }
            }
        }

        // Skip over dollar-quoted strings ($tag$...$tag$ or $$...$$)
        if bytes[i] == b'$' && (i + 1 >= bytes.len() || !bytes[i + 1].is_ascii_digit()) {
            // Try to parse a dollar-quote tag: $[a-zA-Z0-9_]*$
            let tag_start = i;
            let mut j = i + 1;
            while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'$' {
                // Found opening tag like $$ or $tag$
                let tag = &sql[tag_start..=j];
                // Push the opening tag
                result.push_str(tag);
                i = j + 1;
                // Find the closing tag
                while i < bytes.len() {
                    if bytes[i] == b'$' {
                        if sql[i..].starts_with(tag) {
                            result.push_str(tag);
                            i += tag.len();
                            break;
                        }
                    }
                    result.push(bytes[i] as char);
                    i += 1;
                }
                continue;
            }
        }

        // Skip over string literals to avoid replacing $N inside them
        if bytes[i] == b'\'' {
            result.push('\'');
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\'' {
                    result.push('\'');
                    i += 1;
                    // Doubled quote = escaped quote, continue
                    if i < bytes.len() && bytes[i] == b'\'' {
                        result.push('\'');
                        i += 1;
                        continue;
                    }
                    break;
                }
                result.push(bytes[i] as char);
                i += 1;
            }
            continue;
        }

        result.push(bytes[i] as char);
        i += 1;
    }

    result
}

impl ConnectionState {
    fn new() -> Self {
        Self {
            prepared_statements: PreparedStatementCache::new(256),
            portals: HashMap::new(),
            unnamed_stmt: None,
            named_stmts: rustc_hash::FxHashMap::default(),
            unnamed_portal: None,
            transaction_status: b'I',
            in_explicit_transaction: false,
            session_id: None,
            param_oids: HashMap::new(),
            select_cols: HashMap::new(),
            describe_cache: HashMap::new(),
            active_branch: None,
            conn_guard_key: format!("pgconn-{}", uuid::Uuid::new_v4()),
            has_custom_guardrails: false,
            user_id: "anonymous".to_string(),
            roles: vec!["superuser".to_string()],
        }
    }

    fn with_user(user_id: String, auth_enabled: bool) -> Self {
        Self {
            prepared_statements: PreparedStatementCache::new(256),
            portals: HashMap::new(),
            unnamed_stmt: None,
            named_stmts: rustc_hash::FxHashMap::default(),
            unnamed_portal: None,
            transaction_status: b'I',
            in_explicit_transaction: false,
            session_id: None,
            param_oids: HashMap::new(),
            select_cols: HashMap::new(),
            describe_cache: HashMap::new(),
            active_branch: None,
            conn_guard_key: format!("pgconn-{}", uuid::Uuid::new_v4()),
            has_custom_guardrails: false,
            user_id,
            // When auth is enabled, default to readonly; when disabled, grant superuser
            roles: if auth_enabled {
                vec!["writer".to_string()]
            } else {
                vec!["superuser".to_string()]
            },
        }
    }

    #[inline]
    fn update_transaction_status(&mut self, sql: &str) {
        let b = sql.trim_start().as_bytes();
        let word_boundary = |idx: usize| -> bool {
            b.get(idx)
                .is_none_or(|c| !c.is_ascii_alphanumeric() && *c != b'_')
        };
        if (b.len() >= 5 && b[..5].eq_ignore_ascii_case(b"BEGIN") && word_boundary(5))
            || (b.len() >= 17 && b[..17].eq_ignore_ascii_case(b"START TRANSACTION"))
        {
            self.transaction_status = b'T';
            self.in_explicit_transaction = true;
        } else if (b.len() >= 6 && b[..6].eq_ignore_ascii_case(b"COMMIT") && word_boundary(6))
            || (b.len() >= 3 && b[..3].eq_ignore_ascii_case(b"END") && word_boundary(3))
        {
            self.transaction_status = b'I';
            self.in_explicit_transaction = false;
        } else if (b.len() >= 8 && b[..8].eq_ignore_ascii_case(b"ROLLBACK") && word_boundary(8))
            || (b.len() >= 5 && b[..5].eq_ignore_ascii_case(b"ABORT") && word_boundary(5))
        {
            self.transaction_status = b'I';
            self.in_explicit_transaction = false;
        }
    }

    fn set_error_in_transaction(&mut self) {
        if self.transaction_status == b'T' {
            self.transaction_status = b'E';
        }
    }
}

// ============================================================================
// Type OID Mapping
// ============================================================================

/// Map a serde_json::Value to a PostgreSQL type OID
pub fn value_to_pg_oid(value: &serde_json::Value) -> i32 {
    match value {
        serde_json::Value::Bool(_) => 16, // bool
        serde_json::Value::Number(n) => {
            // Detect floats by checking for fractional part or non-integer representation.
            // serde_json's is_i64()/is_f64() overlap for whole-number floats like 3.0.
            if let Some(f) = n.as_f64() {
                if f.fract() != 0.0 || (!n.is_i64() && !n.is_u64()) {
                    701 // float8
                } else {
                    23 // int4
                }
            } else {
                23 // int4
            }
        }
        serde_json::Value::String(s) => {
            // Try to detect common types from string format
            if s.len() == 36 && s.chars().filter(|c| *c == '-').count() == 4 {
                2950 // uuid
            } else if s.starts_with('{') || s.starts_with('[') {
                3802 // jsonb
            } else {
                25 // text
            }
        }
        serde_json::Value::Null => 25,       // text (default for NULL)
        serde_json::Value::Array(_) => 3802, // jsonb for arrays
        serde_json::Value::Object(_) => 3802, // jsonb for objects
    }
}

/// Map a SQL type name to a PostgreSQL type OID (for RowDescription)
pub fn type_name_to_pg_oid(name: &str) -> i32 {
    match name.to_lowercase().as_str() {
        "bool" | "boolean" => 16,
        "bytea" | "blob" | "binary" => 17,
        "char" => 18,
        "int8" | "bigint" => 20,
        "int2" | "smallint" => 21,
        "int4" | "integer" | "int" => 23,
        "text" | "string" => 25,
        "oid" => 26,
        "json" => 114,
        "float4" | "real" => 700,
        "float8" | "double" | "double precision" | "float" => 701,
        "varchar" | "character varying" => 1043,
        "date" => 1082,
        "time" => 1083,
        "timestamp" | "datetime" => 1114,
        "timestamptz" | "timestamp with time zone" => 1184,
        "numeric" | "decimal" => 1700,
        "uuid" => 2950,
        "jsonb" => 3802,
        "vector" => 16385,
        _ => 25, // default to text
    }
}

/// Extract column names from a SELECT SQL statement for Describe responses.
/// Returns None for non-SELECT or unparseable SQL.
fn extract_select_columns(sql: &str) -> Option<Vec<String>> {
    let trimmed = sql.trim();
    let upper = trimmed.to_uppercase();
    if !upper.starts_with("SELECT") {
        return None;
    }
    // Find text between SELECT and FROM (or end of string)
    let after_select = &trimmed[6..]; // skip "SELECT"
    let from_pos = upper[6..].find(" FROM ").unwrap_or(after_select.len());
    let select_list = after_select[..from_pos].trim();

    if select_list == "*" {
        return None; // can't determine columns without schema
    }

    // Split by comma, extract column names/aliases
    let mut cols = Vec::new();
    let mut depth = 0i32;
    let mut start = 0;
    let bytes = select_list.as_bytes();
    for i in 0..bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => depth -= 1,
            b',' if depth == 0 => {
                cols.push(extract_column_alias(&select_list[start..i]));
                start = i + 1;
            }
            _ => {}
        }
    }
    cols.push(extract_column_alias(&select_list[start..]));

    if cols.is_empty() { None } else { Some(cols) }
}

fn extract_column_alias(expr: &str) -> String {
    let trimmed = expr.trim();
    // Check for "expr AS alias" pattern (case-insensitive)
    let upper = trimmed.to_uppercase();
    if let Some(pos) = upper.rfind(" AS ") {
        return trimmed[pos + 4..].trim().trim_matches('"').to_string();
    }
    // Check for "table.column" — use the column part
    if let Some(pos) = trimmed.rfind('.') {
        return trimmed[pos + 1..].trim().trim_matches('"').to_string();
    }
    // Use the expression itself as the column name
    trimmed.trim_matches('"').to_string()
}

/// Extract null-terminated string from buffer starting at offset
fn extract_cstring(body: &[u8], offset: usize) -> (String, usize) {
    if offset >= body.len() {
        return (String::new(), offset);
    }
    let mut end = offset;
    while end < body.len() && body[end] != 0 {
        end += 1;
    }
    let s = String::from_utf8_lossy(&body[offset..end]).to_string();
    if end < body.len() {
        (s, end + 1) // +1 to skip the null terminator
    } else {
        // No null terminator found — return end of buffer
        (s, body.len())
    }
}

/// Zero-allocation null-terminated UTF-8 string view into `body` (`0` heap allocs when valid UTF-8!).
#[inline]
fn extract_cstring_cow(body: &[u8], offset: usize) -> (std::borrow::Cow<'_, str>, usize) {
    if offset >= body.len() {
        return (std::borrow::Cow::Borrowed(""), offset);
    }
    let slice = &body[offset..];
    let rel_end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    let end = offset + rel_end;
    let next = if end < body.len() {
        end + 1
    } else {
        body.len()
    };
    (String::from_utf8_lossy(&body[offset..end]), next)
}

/// Zero-async fast frame body copy when `reader.buffer()` already contains `body_len` bytes!
#[inline]
async fn read_frame_body<R: tokio::io::AsyncRead + Unpin>(
    reader: &mut BufReader<R>,
    frame_buf: &mut Vec<u8>,
    body_len: usize,
) -> Result<(), PgWireError> {
    if body_len == 0 {
        frame_buf.clear();
        return Ok(());
    }
    let rbuf = reader.buffer();
    if rbuf.len() >= body_len {
        frame_buf.clear();
        frame_buf.extend_from_slice(&rbuf[..body_len]);
        AsyncBufReadExt::consume(reader, body_len);
        return Ok(());
    }
    frame_buf.resize(body_len, 0);
    reader
        .read_exact(frame_buf)
        .await
        .map(|_| ())
        .map_err(|e| PgWireError::Io(e.to_string()))
}

/// Build an immutable `CachedDescribePlan` with pre-encoded `RowDescription` wire frame (`0` allocs per hit!).
fn build_cached_describe_plan(
    sql: &str,
    inferred_param_oids: Vec<i32>,
    inferred_select_cols: Option<Vec<(String, i32)>>,
) -> CachedDescribePlan {
    let total_params = inferred_param_oids.len().max(count_placeholders(sql));
    let mut poids = inferred_param_oids;
    if poids.len() < total_params {
        poids.resize(total_params, 0);
    }
    let rows_flag = returns_rows(sql);
    let (select_cols, col_oids, prebuilt_text_row_desc, prebuilt_bin_row_desc) =
        match inferred_select_cols {
            Some(typed_cols) => {
                let coids: Vec<i32> = typed_cols.iter().map(|(_, o)| *o).collect();
                let mut body = Vec::with_capacity(2 + typed_cols.len() * 24);
                let mut bin_body = Vec::with_capacity(2 + typed_cols.len() * 24);
                let ncols_be = (typed_cols.len() as i16).to_be_bytes();
                body.extend_from_slice(&ncols_be);
                bin_body.extend_from_slice(&ncols_be);
                for (col, oid) in &typed_cols {
                    let size: i16 = match *oid {
                        16 => 1,
                        23 => 4,
                        20 | 701 => 8,
                        _ => -1,
                    };
                    for (dst, fmt_code) in [(&mut body, 0i16), (&mut bin_body, 1i16)] {
                        dst.extend_from_slice(col.as_bytes());
                        dst.push(0);
                        dst.extend_from_slice(&0i32.to_be_bytes());
                        dst.extend_from_slice(&0i16.to_be_bytes());
                        dst.extend_from_slice(&oid.to_be_bytes());
                        dst.extend_from_slice(&size.to_be_bytes());
                        dst.extend_from_slice(&(-1i32).to_be_bytes());
                        dst.extend_from_slice(&fmt_code.to_be_bytes());
                    }
                }
                let len_be = ((body.len() as i32) + 4).to_be_bytes();
                let mut frame = Vec::with_capacity(5 + body.len());
                frame.push(b'T');
                frame.extend_from_slice(&len_be);
                frame.extend_from_slice(&body);
                let mut bin_frame = Vec::with_capacity(5 + bin_body.len());
                bin_frame.push(b'T');
                bin_frame.extend_from_slice(&len_be);
                bin_frame.extend_from_slice(&bin_body);
                (
                    Some(Arc::from(typed_cols)),
                    Some(Arc::from(coids)),
                    Some(Arc::from(frame)),
                    Some(Arc::from(bin_frame)),
                )
            }
            None => (None, None, None, None),
        };
    CachedDescribePlan {
        sql_arc: Arc::from(sql),
        param_oids: Arc::from(poids),
        total_params,
        returns_rows: rows_flag,
        select_cols,
        col_oids,
        prebuilt_text_row_desc,
        prebuilt_bin_row_desc,
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pgwire_config_default() {
        let config = PgWireConfig::default();
        assert_eq!(config.bind_addr, "0.0.0.0:5433");
        assert_eq!(config.max_connections, 256);
        assert!(config.server_version.contains("JouleDB"));
    }

    #[test]
    fn test_pgwire_stats() {
        let stats = PgWireStats::default();
        stats.connections_accepted.fetch_add(5, Ordering::Relaxed);
        stats.queries_executed.fetch_add(10, Ordering::Relaxed);
        let snap = stats.snapshot();
        assert_eq!(snap.connections_accepted, 5);
        assert_eq!(snap.queries_executed, 10);
    }

    #[tokio::test]
    async fn test_write_message() {
        let mut buf = Vec::new();
        write_message(&mut buf, b'Z', &[b'I']).await.unwrap();
        // tag + 4-byte length + body
        assert_eq!(buf[0], b'Z');
        assert_eq!(&buf[1..5], &5i32.to_be_bytes()); // length = 4 + 1
        assert_eq!(buf[5], b'I');
    }

    #[tokio::test]
    async fn test_write_row_description() {
        let mut buf = Vec::new();
        let cols = vec!["id".to_string(), "name".to_string()];
        write_row_description(&mut buf, &cols).await.unwrap();
        assert_eq!(buf[0], b'T');
        // After tag and 4-byte length, first 2 bytes are field count
        let field_count = i16::from_be_bytes([buf[5], buf[6]]);
        assert_eq!(field_count, 2);
    }

    #[tokio::test]
    async fn test_write_data_row() {
        let mut buf = Vec::new();
        let row = vec![
            serde_json::Value::Number(serde_json::Number::from(42)),
            serde_json::Value::String("hello".to_string()),
            serde_json::Value::Null,
        ];
        write_data_row(&mut buf, &row).await.unwrap();
        assert_eq!(buf[0], b'D');
        let col_count = i16::from_be_bytes([buf[5], buf[6]]);
        assert_eq!(col_count, 3);
    }

    #[tokio::test]
    async fn test_write_error_response() {
        let mut buf = Vec::new();
        write_error_response(&mut buf, "SYNTAX_ERROR", "bad query")
            .await
            .unwrap();
        assert_eq!(buf[0], b'E');
        // Body should contain 'S', 'C', 'M' fields
        let body = &buf[5..];
        assert!(body.contains(&b'S'));
        assert!(body.contains(&b'M'));
    }

    #[tokio::test]
    async fn test_write_command_complete() {
        let mut buf = Vec::new();
        write_command_complete(&mut buf, "SELECT 3").await.unwrap();
        assert_eq!(buf[0], b'C');
        let body_str = String::from_utf8_lossy(&buf[5..]);
        assert!(body_str.contains("SELECT 3"));
    }

    struct MockExecutor;
    impl QueryExecutor for MockExecutor {
        fn execute(&self, request: &QueryRequest) -> Result<QueryResponse, QueryErrorResponse> {
            Ok(QueryResponse {
                columns: vec!["id".to_string(), "name".to_string()],
                rows: vec![vec![serde_json::json!(1), serde_json::json!("alice")]],
                affected_rows: None,
                execution_time_ms: 1,
                truncated: false,
                warnings: vec![],
                energy_joules: None,
                power_watts: None,
                device_target: None,
                algorithm_type: None,
                session_id: None,
                viz_hint: None,
                energy_receipt: None,
            })
        }
    }

    #[tokio::test]
    async fn test_handle_simple_query() {
        let executor: Arc<dyn QueryExecutor> = Arc::new(MockExecutor);
        let stats = PgWireStats::default();
        let mut buf = Vec::new();

        handle_simple_query("SELECT 1", &executor, &mut buf, &stats)
            .await
            .unwrap();

        // Should contain RowDescription ('T'), DataRow ('D'), CommandComplete ('C')
        let tags: Vec<u8> = buf
            .iter()
            .enumerate()
            .filter(|(i, _)| {
                if *i == 0 {
                    return true;
                }
                // Find message boundaries by scanning
                false
            })
            .map(|(_, b)| *b)
            .collect();

        assert_eq!(buf[0], b'T'); // First message is RowDescription
        assert_eq!(stats.queries_executed.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn test_pgwire_server_creation() {
        let config = PgWireConfig::default();
        let executor = Arc::new(MockExecutor);
        let server = PgWireServer::new(config, executor);
        assert_eq!(server.stats().snapshot().connections_accepted, 0);
    }

    // ── Prepared Statement Cache tests (Group 4) ───────────────────────

    #[test]
    fn test_stmt_cache_insert_get() {
        let mut cache = PreparedStatementCache::new(10);
        cache.insert("s1".into(), "SELECT 1".into(), 0);
        let stmt = cache.get("s1");
        assert!(stmt.is_some());
        assert_eq!(stmt.unwrap().sql, "SELECT 1");
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn test_stmt_cache_eviction() {
        let mut cache = PreparedStatementCache::new(2);
        cache.insert("s1".into(), "SELECT 1".into(), 0);
        cache.insert("s2".into(), "SELECT 2".into(), 0);
        cache.insert("s3".into(), "SELECT 3".into(), 0);
        // s1 should be evicted (oldest)
        assert!(cache.get("s1").is_none());
        assert!(cache.get("s2").is_some());
        assert!(cache.get("s3").is_some());
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn test_stmt_cache_lru_update() {
        let mut cache = PreparedStatementCache::new(2);
        cache.insert("s1".into(), "SELECT 1".into(), 0);
        cache.insert("s2".into(), "SELECT 2".into(), 0);
        // Access s1 to make it most recently used
        cache.get("s1");
        // Insert s3 — should evict s2 (now least recently used)
        cache.insert("s3".into(), "SELECT 3".into(), 0);
        assert!(cache.get("s1").is_some());
        assert!(cache.get("s2").is_none());
        assert!(cache.get("s3").is_some());
    }

    #[test]
    fn test_stmt_cache_remove() {
        let mut cache = PreparedStatementCache::new(10);
        cache.insert("s1".into(), "SELECT 1".into(), 0);
        assert!(cache.remove("s1"));
        assert_eq!(cache.len(), 0);
        assert!(!cache.remove("s1")); // already removed
    }

    #[test]
    fn test_stmt_cache_overwrite() {
        let mut cache = PreparedStatementCache::new(10);
        cache.insert("s1".into(), "SELECT 1".into(), 0);
        cache.insert("s1".into(), "SELECT 2".into(), 1);
        assert_eq!(cache.len(), 1);
        let stmt = cache.get("s1").unwrap();
        assert_eq!(stmt.sql, "SELECT 2");
        assert_eq!(stmt.param_count, 1);
    }

    // ── PgWire Extended Protocol tests (Group 1) ───────────────────────

    #[test]
    fn test_pgwire_server_config() {
        let config = crate::ServerConfig::default();
        assert!(config.enable_pgwire);
        assert_eq!(config.pgwire_addr, "127.0.0.1:5433");
    }

    #[test]
    fn test_pgwire_prepared_statement_cache() {
        let mut state = ConnectionState::new();
        state
            .prepared_statements
            .insert("stmt1".into(), "SELECT id FROM users".into(), 0);
        state
            .prepared_statements
            .insert("stmt2".into(), "INSERT INTO t VALUES ($1)".into(), 1);

        let s = state.prepared_statements.get("stmt1").unwrap();
        assert_eq!(s.sql, "SELECT id FROM users");

        // Overwrite
        state
            .prepared_statements
            .insert("stmt1".into(), "SELECT * FROM users".into(), 0);
        let s = state.prepared_statements.get("stmt1").unwrap();
        assert_eq!(s.sql, "SELECT * FROM users");
    }

    #[test]
    fn test_pgwire_portal_binding() {
        let mut state = ConnectionState::new();
        state
            .prepared_statements
            .insert("s1".into(), "SELECT * FROM t WHERE id = $1".into(), 1);

        // Create a portal
        let stmt = state.prepared_statements.get("s1").unwrap();
        let sql = stmt.sql.clone();
        state.portals.insert(
            "p1".into(),
            Portal {
                statement_name: "s1".into(),
                sql,
                params: vec![serde_json::json!("42")],
                result_formats: Vec::new(),
                described: None,
                described_oids: None,
            },
        );

        let portal = state.portals.get("p1").unwrap();
        assert_eq!(portal.statement_name, "s1");
        assert_eq!(portal.params.len(), 1);
        assert_eq!(portal.sql, "SELECT * FROM t WHERE id = $1");
    }

    #[test]
    fn test_pgwire_type_oid_mapping() {
        assert_eq!(value_to_pg_oid(&serde_json::Value::Bool(true)), 16);
        assert_eq!(value_to_pg_oid(&serde_json::json!(42)), 23);
        assert_eq!(value_to_pg_oid(&serde_json::json!(3.14)), 701);
        assert_eq!(value_to_pg_oid(&serde_json::json!("hello")), 25);
        assert_eq!(value_to_pg_oid(&serde_json::Value::Null), 25);
    }

    #[test]
    fn test_pgwire_transaction_state_tracking() {
        let mut state = ConnectionState::new();
        assert_eq!(state.transaction_status, b'I');

        state.update_transaction_status("BEGIN");
        assert_eq!(state.transaction_status, b'T');

        state.update_transaction_status("SELECT 1");
        assert_eq!(state.transaction_status, b'T'); // stays in TX

        state.set_error_in_transaction();
        assert_eq!(state.transaction_status, b'E');

        // ROLLBACK clears error state
        state.update_transaction_status("ROLLBACK");
        assert_eq!(state.transaction_status, b'I');

        // Test COMMIT path
        state.update_transaction_status("BEGIN");
        assert_eq!(state.transaction_status, b'T');
        state.update_transaction_status("COMMIT");
        assert_eq!(state.transaction_status, b'I');
    }

    #[test]
    fn test_pgwire_parse_message_extraction() {
        // Construct a Parse message body: stmt_name\0 + sql\0 + param_count(2)
        let mut body = Vec::new();
        body.extend_from_slice(b"my_stmt\0");
        body.extend_from_slice(b"SELECT $1::int\0");
        body.extend_from_slice(&1i16.to_be_bytes()); // 1 parameter

        let (name, offset) = extract_cstring(&body, 0);
        assert_eq!(name, "my_stmt");
        let (sql, offset2) = extract_cstring(&body, offset);
        assert_eq!(sql, "SELECT $1::int");
        let param_count = i16::from_be_bytes([body[offset2], body[offset2 + 1]]);
        assert_eq!(param_count, 1);
    }

    #[test]
    fn test_pgwire_bind_message_extraction() {
        // Construct a Bind message body:
        // portal\0 + stmt\0 + num_format_codes(2) + num_params(2) + param_len(4) + param_data
        let mut body = Vec::new();
        body.extend_from_slice(b"\0"); // unnamed portal
        body.extend_from_slice(b"my_stmt\0"); // statement name
        body.extend_from_slice(&0i16.to_be_bytes()); // 0 format codes
        body.extend_from_slice(&1i16.to_be_bytes()); // 1 parameter
        let param = b"hello";
        body.extend_from_slice(&(param.len() as i32).to_be_bytes());
        body.extend_from_slice(param);

        let (portal, offset) = extract_cstring(&body, 0);
        assert_eq!(portal, "");
        let (stmt, mut offset) = extract_cstring(&body, offset);
        assert_eq!(stmt, "my_stmt");

        // Skip format codes
        let num_fc = i16::from_be_bytes([body[offset], body[offset + 1]]) as usize;
        offset += 2 + num_fc * 2;

        // Read params
        let num_params = i16::from_be_bytes([body[offset], body[offset + 1]]) as usize;
        offset += 2;
        assert_eq!(num_params, 1);

        let param_len = i32::from_be_bytes([
            body[offset],
            body[offset + 1],
            body[offset + 2],
            body[offset + 3],
        ]) as usize;
        offset += 4;
        let val = String::from_utf8_lossy(&body[offset..offset + param_len]).to_string();
        assert_eq!(val, "hello");
    }

    #[test]
    fn test_pgwire_execute_nonexistent_portal() {
        let state = ConnectionState::new();
        assert!(state.portals.get("nonexistent").is_none());
    }

    // --- Authentication Tests ---

    /// Helper: build a PgWire v3 startup message
    fn build_startup_message(user: &str, database: &str) -> Vec<u8> {
        let mut params = Vec::new();
        params.extend_from_slice(b"user\0");
        params.extend_from_slice(user.as_bytes());
        params.push(0);
        params.extend_from_slice(b"database\0");
        params.extend_from_slice(database.as_bytes());
        params.push(0);
        params.push(0); // params terminator

        let length = 4 + 4 + params.len(); // length + version + params
        let mut msg = Vec::new();
        msg.extend_from_slice(&(length as i32).to_be_bytes());
        msg.extend_from_slice(&PROTOCOL_VERSION_3.to_be_bytes());
        msg.extend_from_slice(&params);
        msg
    }

    /// Helper: build a PasswordMessage ('p' + length + password\0)
    fn build_password_message(password: &str) -> Vec<u8> {
        let pw_bytes = password.as_bytes();
        let length = 4 + pw_bytes.len() + 1; // length field + password + null
        let mut msg = Vec::new();
        msg.push(b'p');
        msg.extend_from_slice(&(length as i32).to_be_bytes());
        msg.extend_from_slice(pw_bytes);
        msg.push(0);
        msg
    }

    #[tokio::test]
    async fn test_pgwire_auth_disabled_allows_access() {
        let config = PgWireConfig {
            auth_enabled: false,
            ..Default::default()
        };
        let startup = build_startup_message("test_user", "testdb");
        let mut input = std::io::Cursor::new(startup);
        let mut output = Vec::new();

        let result = startup_handshake(&mut input, &mut output, &config).await;
        assert!(result.is_ok());
        let params = result.unwrap();
        assert_eq!(params.get("user").map(|s| s.as_str()), Some("test_user"));
        // Output should contain AuthenticationOk (R + 8-byte-len + 0)
        assert!(output.contains(&b'R'));
    }

    #[tokio::test]
    async fn test_pgwire_auth_sends_cleartext_challenge() {
        let config = PgWireConfig {
            auth_enabled: true,
            auth_password: Some("secret123".to_string()),
            ..Default::default()
        };
        let mut input_data = build_startup_message("test_user", "testdb");
        input_data.extend_from_slice(&build_password_message("secret123"));
        let mut input = std::io::Cursor::new(input_data);
        let mut output = Vec::new();

        let result = startup_handshake(&mut input, &mut output, &config).await;
        assert!(result.is_ok());
        // Output should contain AuthenticationCleartextPassword (R + type=3)
        // followed by AuthenticationOk (R + type=0)
        // Find the first R message
        let r_positions: Vec<usize> = output
            .iter()
            .enumerate()
            .filter(|&(_, b)| *b == b'R')
            .map(|(i, _)| i)
            .collect();
        assert!(
            r_positions.len() >= 2,
            "Should have at least 2 R messages (cleartext + ok)"
        );
        // First R message should have auth type 3 (cleartext)
        let first_r = r_positions[0];
        let auth_type = i32::from_be_bytes([
            output[first_r + 5],
            output[first_r + 6],
            output[first_r + 7],
            output[first_r + 8],
        ]);
        assert_eq!(auth_type, 3, "First R should be CleartextPassword (3)");
    }

    #[tokio::test]
    async fn test_pgwire_auth_correct_password_succeeds() {
        let config = PgWireConfig {
            auth_enabled: true,
            auth_password: Some("my_password".to_string()),
            ..Default::default()
        };
        let mut input_data = build_startup_message("alice", "mydb");
        input_data.extend_from_slice(&build_password_message("my_password"));
        let mut input = std::io::Cursor::new(input_data);
        let mut output = Vec::new();

        let result = startup_handshake(&mut input, &mut output, &config).await;
        assert!(result.is_ok());
        let params = result.unwrap();
        assert_eq!(params.get("user").map(|s| s.as_str()), Some("alice"));
    }

    #[tokio::test]
    async fn test_pgwire_auth_wrong_password_fails() {
        let config = PgWireConfig {
            auth_enabled: true,
            auth_password: Some("correct_password".to_string()),
            ..Default::default()
        };
        let mut input_data = build_startup_message("alice", "mydb");
        input_data.extend_from_slice(&build_password_message("wrong_password"));
        let mut input = std::io::Cursor::new(input_data);
        let mut output = Vec::new();

        let result = startup_handshake(&mut input, &mut output, &config).await;
        assert!(result.is_err());
        match result.unwrap_err() {
            PgWireError::Auth(msg) => assert!(msg.contains("password authentication failed")),
            other => panic!("Expected Auth error, got: {}", other),
        }
    }

    #[tokio::test]
    async fn test_pgwire_auth_empty_password_fails() {
        let config = PgWireConfig {
            auth_enabled: true,
            auth_password: Some("".to_string()),
            ..Default::default()
        };
        let mut input_data = build_startup_message("alice", "mydb");
        input_data.extend_from_slice(&build_password_message(""));
        let mut input = std::io::Cursor::new(input_data);
        let mut output = Vec::new();

        let result = startup_handshake(&mut input, &mut output, &config).await;
        assert!(result.is_err(), "Empty password should be rejected");
    }

    #[test]
    fn test_pgwire_auth_config_wiring() {
        // Verify PgWireConfig defaults
        let config = PgWireConfig::default();
        assert!(!config.auth_enabled);
        assert!(config.auth_password.is_none());

        // Verify custom auth config
        let config = PgWireConfig {
            auth_enabled: true,
            auth_password: Some("test_pass".to_string()),
            ..Default::default()
        };
        assert!(config.auth_enabled);
        assert_eq!(config.auth_password.as_deref(), Some("test_pass"));
    }

    // --- SCRAM-SHA-256 Tests ---

    /// Build a SASLInitialResponse message ('p' + length + mechanism\0 + client-first-len(4) + client-first)
    fn build_sasl_initial_response(mechanism: &str, client_first: &str) -> Vec<u8> {
        let mech_bytes = mechanism.as_bytes();
        let cf_bytes = client_first.as_bytes();
        // Body: mechanism\0 + client_first_length(4) + client_first_data
        let body_len = mech_bytes.len() + 1 + 4 + cf_bytes.len();
        let msg_len = 4 + body_len; // length includes self
        let mut msg = Vec::new();
        msg.push(b'p');
        msg.extend_from_slice(&(msg_len as i32).to_be_bytes());
        msg.extend_from_slice(mech_bytes);
        msg.push(0); // null terminator for mechanism
        msg.extend_from_slice(&(cf_bytes.len() as i32).to_be_bytes());
        msg.extend_from_slice(cf_bytes);
        msg
    }

    /// Build a SASLResponse message ('p' + length + client-final)
    fn build_sasl_response(client_final: &str) -> Vec<u8> {
        let cf_bytes = client_final.as_bytes();
        let msg_len = 4 + cf_bytes.len();
        let mut msg = Vec::new();
        msg.push(b'p');
        msg.extend_from_slice(&(msg_len as i32).to_be_bytes());
        msg.extend_from_slice(cf_bytes);
        msg
    }

    /// Parse an R message from output buffer at given offset.
    /// Returns (auth_type, data_after_type, next_offset).
    fn parse_r_message(buf: &[u8], offset: usize) -> (i32, Vec<u8>, usize) {
        assert_eq!(
            buf[offset], b'R',
            "Expected 'R' message at offset {}",
            offset
        );
        let len = i32::from_be_bytes([
            buf[offset + 1],
            buf[offset + 2],
            buf[offset + 3],
            buf[offset + 4],
        ]) as usize;
        let auth_type = i32::from_be_bytes([
            buf[offset + 5],
            buf[offset + 6],
            buf[offset + 7],
            buf[offset + 8],
        ]);
        let data = buf[offset + 9..offset + 1 + len].to_vec();
        (auth_type, data, offset + 1 + len)
    }

    #[tokio::test]
    async fn test_pgwire_scram_auth_success() {
        // Set up RBAC with a user that has SCRAM credentials
        let rbac = std::sync::Arc::new(crate::rbac::RBACManager::new());
        let mut user = crate::rbac::User::new("alice", "alice");
        let scram_creds = crate::scram::generate_credentials("secret123");
        let scram_json = crate::scram::credentials_to_json(&scram_creds);
        user.metadata
            .insert("password_hash".to_string(), scram_json);
        user.roles.insert("writer".to_string());
        rbac.create_user(user).unwrap();

        let config = PgWireConfig {
            auth_enabled: true,
            auth_password: None,
            rbac_manager: Some(rbac),
            ..Default::default()
        };

        // Build input: startup + SASL handshake
        // We simulate this by using a ScramClient from our scram module
        let mut scram_client = crate::scram::ScramClient::new("alice", "secret123");
        let client_first = scram_client.client_first();

        // Build startup + SASLInitialResponse
        let mut input_data = build_startup_message("alice", "testdb");
        input_data.extend_from_slice(&build_sasl_initial_response("SCRAM-SHA-256", &client_first));

        // We need a two-phase approach: first send startup + initial response,
        // then read server-first to compute client-final.
        // Since we're using Cursor, we need to pre-compute everything.
        // But we can't pre-compute client_final without server_first.
        // So we use a pipe (tokio duplex).
        let (client_stream, server_stream) = tokio::io::duplex(8192);
        let (mut client_reader, mut client_writer) = tokio::io::split(client_stream);

        let config_clone = config.clone();
        let server_handle = tokio::spawn(async move {
            let (server_reader, server_writer) = tokio::io::split(server_stream);
            let mut reader = BufReader::new(server_reader);
            let mut writer = BufWriter::new(server_writer);
            startup_handshake(&mut reader, &mut writer, &config_clone).await
        });

        // Client side: send startup
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let startup = build_startup_message("alice", "testdb");
        client_writer.write_all(&startup).await.unwrap();
        client_writer.flush().await.unwrap();

        // Read AuthenticationSASL (type 10)
        let tag = client_reader.read_u8().await.unwrap();
        assert_eq!(tag, b'R');
        let len = client_reader.read_i32().await.unwrap() as usize;
        let auth_type = client_reader.read_i32().await.unwrap();
        assert_eq!(auth_type, 10, "Should get AuthenticationSASL");
        // Read remaining SASL data (mechanism list)
        let remaining = len - 8; // length includes self(4) + auth_type(4)
        let mut sasl_data = vec![0u8; remaining];
        client_reader.read_exact(&mut sasl_data).await.unwrap();
        // Should contain "SCRAM-SHA-256\0\0"
        let mechanism = String::from_utf8_lossy(&sasl_data);
        assert!(
            mechanism.contains("SCRAM-SHA-256"),
            "Should offer SCRAM-SHA-256"
        );

        // Send SASLInitialResponse
        let sasl_initial = build_sasl_initial_response("SCRAM-SHA-256", &client_first);
        client_writer.write_all(&sasl_initial).await.unwrap();
        client_writer.flush().await.unwrap();

        // Read AuthenticationSASLContinue (type 11) with server-first
        let tag = client_reader.read_u8().await.unwrap();
        assert_eq!(tag, b'R');
        let len = client_reader.read_i32().await.unwrap() as usize;
        let auth_type = client_reader.read_i32().await.unwrap();
        assert_eq!(auth_type, 11, "Should get AuthenticationSASLContinue");
        let remaining = len - 8;
        let mut server_first_bytes = vec![0u8; remaining];
        client_reader
            .read_exact(&mut server_first_bytes)
            .await
            .unwrap();
        let server_first = String::from_utf8_lossy(&server_first_bytes).to_string();

        // Compute client-final
        let client_final = scram_client.client_final(&server_first).unwrap();

        // Send SASLResponse
        let sasl_response = build_sasl_response(&client_final);
        client_writer.write_all(&sasl_response).await.unwrap();
        client_writer.flush().await.unwrap();

        // Read AuthenticationSASLFinal (type 12)
        let tag = client_reader.read_u8().await.unwrap();
        assert_eq!(tag, b'R');
        let len = client_reader.read_i32().await.unwrap() as usize;
        let auth_type = client_reader.read_i32().await.unwrap();
        assert_eq!(auth_type, 12, "Should get AuthenticationSASLFinal");
        let remaining = len - 8;
        let mut server_final_bytes = vec![0u8; remaining];
        client_reader
            .read_exact(&mut server_final_bytes)
            .await
            .unwrap();
        let server_final = String::from_utf8_lossy(&server_final_bytes).to_string();
        assert!(
            server_final.starts_with("v="),
            "Server final should start with v="
        );

        // Read AuthenticationOk (type 0)
        let tag = client_reader.read_u8().await.unwrap();
        assert_eq!(tag, b'R');
        let _len = client_reader.read_i32().await.unwrap();
        let auth_type = client_reader.read_i32().await.unwrap();
        assert_eq!(auth_type, 0, "Should get AuthenticationOk");

        // Server should complete successfully
        let result = server_handle.await.unwrap();
        assert!(result.is_ok(), "SCRAM auth should succeed: {:?}", result);
    }

    #[tokio::test]
    async fn test_pgwire_scram_wrong_password_fails() {
        let rbac = std::sync::Arc::new(crate::rbac::RBACManager::new());
        let mut user = crate::rbac::User::new("bob", "bob");
        let scram_creds = crate::scram::generate_credentials("correct_password");
        let scram_json = crate::scram::credentials_to_json(&scram_creds);
        user.metadata
            .insert("password_hash".to_string(), scram_json);
        rbac.create_user(user).unwrap();

        let config = PgWireConfig {
            auth_enabled: true,
            auth_password: None,
            rbac_manager: Some(rbac),
            ..Default::default()
        };

        let (client_stream, server_stream) = tokio::io::duplex(8192);
        let (mut client_reader, mut client_writer) = tokio::io::split(client_stream);

        let config_clone = config.clone();
        let server_handle = tokio::spawn(async move {
            let (server_reader, server_writer) = tokio::io::split(server_stream);
            let mut reader = BufReader::new(server_reader);
            let mut writer = BufWriter::new(server_writer);
            startup_handshake(&mut reader, &mut writer, &config_clone).await
        });

        // Client side with WRONG password
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut scram_client = crate::scram::ScramClient::new("bob", "wrong_password");
        let client_first = scram_client.client_first();

        let startup = build_startup_message("bob", "testdb");
        client_writer.write_all(&startup).await.unwrap();
        client_writer.flush().await.unwrap();

        // Read AuthenticationSASL (type 10)
        let tag = client_reader.read_u8().await.unwrap();
        assert_eq!(tag, b'R');
        let len = client_reader.read_i32().await.unwrap() as usize;
        let _auth_type = client_reader.read_i32().await.unwrap();
        let remaining = len - 8;
        let mut sasl_data = vec![0u8; remaining];
        client_reader.read_exact(&mut sasl_data).await.unwrap();

        // Send SASLInitialResponse
        let sasl_initial = build_sasl_initial_response("SCRAM-SHA-256", &client_first);
        client_writer.write_all(&sasl_initial).await.unwrap();
        client_writer.flush().await.unwrap();

        // Read AuthenticationSASLContinue (type 11)
        let tag = client_reader.read_u8().await.unwrap();
        assert_eq!(tag, b'R');
        let len = client_reader.read_i32().await.unwrap() as usize;
        let _auth_type = client_reader.read_i32().await.unwrap();
        let remaining = len - 8;
        let mut server_first_bytes = vec![0u8; remaining];
        client_reader
            .read_exact(&mut server_first_bytes)
            .await
            .unwrap();
        let server_first = String::from_utf8_lossy(&server_first_bytes).to_string();

        // Compute client-final with wrong password
        let client_final = scram_client.client_final(&server_first).unwrap();
        let sasl_response = build_sasl_response(&client_final);
        client_writer.write_all(&sasl_response).await.unwrap();
        client_writer.flush().await.unwrap();

        // Server should reject — read ErrorResponse ('E') or detect server error
        let result = server_handle.await.unwrap();
        assert!(result.is_err(), "Wrong password should fail SCRAM auth");
    }

    #[tokio::test]
    async fn test_pgwire_scram_fallback_to_cleartext() {
        // User not in RBAC but cleartext password is configured → falls back to cleartext
        let rbac = std::sync::Arc::new(crate::rbac::RBACManager::new());
        // Don't add any users — unknown_user won't have SCRAM creds

        let config = PgWireConfig {
            auth_enabled: true,
            auth_password: Some("fallback_pass".to_string()),
            rbac_manager: Some(rbac),
            ..Default::default()
        };

        // Build input with cleartext password flow
        let mut input_data = build_startup_message("unknown_user", "testdb");
        input_data.extend_from_slice(&build_password_message("fallback_pass"));
        let mut input = std::io::Cursor::new(input_data);
        let mut output = Vec::new();

        let result = startup_handshake(&mut input, &mut output, &config).await;
        assert!(
            result.is_ok(),
            "Should fall back to cleartext auth: {:?}",
            result
        );

        // First R message should be type 3 (cleartext), not type 10 (SASL)
        let (auth_type, _, _) = parse_r_message(&output, 0);
        assert_eq!(auth_type, 3, "Should use cleartext auth for unknown user");
    }

    #[tokio::test]
    async fn test_pgwire_scram_credentials_lookup() {
        let rbac = std::sync::Arc::new(crate::rbac::RBACManager::new());

        // User with SCRAM credentials
        let mut user = crate::rbac::User::new("scram_user", "scram_user");
        let scram_creds = crate::scram::generate_credentials("test_pass");
        let scram_json = crate::scram::credentials_to_json(&scram_creds);
        user.metadata
            .insert("password_hash".to_string(), scram_json);
        rbac.create_user(user).unwrap();

        // User with old-format SHA-256 hash (no SCRAM)
        let mut user2 = crate::rbac::User::new("legacy_user", "legacy_user");
        user2
            .metadata
            .insert("password_hash".to_string(), "abc123def456".to_string());
        rbac.create_user(user2).unwrap();

        // SCRAM user → should get credentials
        let creds = get_user_scram_credentials(&rbac, "scram_user");
        assert!(creds.is_some(), "SCRAM user should have credentials");

        // Legacy user → should get None (falls back to cleartext)
        let creds = get_user_scram_credentials(&rbac, "legacy_user");
        assert!(
            creds.is_none(),
            "Legacy user should not have SCRAM credentials"
        );

        // Unknown user → should get None
        let creds = get_user_scram_credentials(&rbac, "nonexistent");
        assert!(
            creds.is_none(),
            "Unknown user should not have SCRAM credentials"
        );
    }

    #[tokio::test]
    async fn test_pgwire_scram_do_auth_roundtrip() {
        // Test do_scram_auth directly with pipe
        let creds = crate::scram::generate_credentials("mypassword");
        let (client_stream, server_stream) = tokio::io::duplex(8192);
        let (mut client_reader, mut client_writer) = tokio::io::split(client_stream);

        let creds_clone = creds.clone();
        let server_handle = tokio::spawn(async move {
            let (server_reader, server_writer) = tokio::io::split(server_stream);
            let mut reader = BufReader::new(server_reader);
            let mut writer = BufWriter::new(server_writer);
            do_scram_auth(&mut reader, &mut writer, &creds_clone).await
        });

        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        // Read AuthenticationSASL (type 10)
        let tag = client_reader.read_u8().await.unwrap();
        assert_eq!(tag, b'R');
        let len = client_reader.read_i32().await.unwrap() as usize;
        let auth_type = client_reader.read_i32().await.unwrap();
        assert_eq!(auth_type, 10);
        let remaining = len - 8;
        let mut sasl_data = vec![0u8; remaining];
        client_reader.read_exact(&mut sasl_data).await.unwrap();

        // Send SASLInitialResponse
        let mut scram_client = crate::scram::ScramClient::new("user", "mypassword");
        let client_first = scram_client.client_first();
        let sasl_initial = build_sasl_initial_response("SCRAM-SHA-256", &client_first);
        client_writer.write_all(&sasl_initial).await.unwrap();
        client_writer.flush().await.unwrap();

        // Read SASLContinue (type 11)
        let tag = client_reader.read_u8().await.unwrap();
        assert_eq!(tag, b'R');
        let len = client_reader.read_i32().await.unwrap() as usize;
        let auth_type = client_reader.read_i32().await.unwrap();
        assert_eq!(auth_type, 11);
        let remaining = len - 8;
        let mut sf_bytes = vec![0u8; remaining];
        client_reader.read_exact(&mut sf_bytes).await.unwrap();
        let server_first = String::from_utf8_lossy(&sf_bytes).to_string();

        // Send SASLResponse (client-final)
        let client_final = scram_client.client_final(&server_first).unwrap();
        let sasl_response = build_sasl_response(&client_final);
        client_writer.write_all(&sasl_response).await.unwrap();
        client_writer.flush().await.unwrap();

        // Read SASLFinal (type 12)
        let tag = client_reader.read_u8().await.unwrap();
        assert_eq!(tag, b'R');
        let len = client_reader.read_i32().await.unwrap() as usize;
        let auth_type = client_reader.read_i32().await.unwrap();
        assert_eq!(auth_type, 12);
        let remaining = len - 8;
        let mut final_bytes = vec![0u8; remaining];
        client_reader.read_exact(&mut final_bytes).await.unwrap();
        let server_final = String::from_utf8_lossy(&final_bytes).to_string();
        assert!(server_final.starts_with("v="));

        let result = server_handle.await.unwrap();
        assert!(result.is_ok(), "do_scram_auth should succeed: {:?}", result);
    }

    /// Build a SASLInitialResponse matching real libpq format exactly:
    /// 'p' + msg_length(4) + mechanism\0 + response_length(4) + response_data
    fn build_sasl_initial_response_libpq(mechanism: &str, client_first: &str) -> Vec<u8> {
        let mech_bytes = mechanism.as_bytes();
        let cf_bytes = client_first.as_bytes();
        let body_len = mech_bytes.len() + 1 + 4 + cf_bytes.len();
        let msg_len = 4 + body_len;
        let mut msg = Vec::new();
        msg.push(b'p');
        msg.extend_from_slice(&(msg_len as i32).to_be_bytes());
        msg.extend_from_slice(mech_bytes);
        msg.push(0);
        msg.extend_from_slice(&(cf_bytes.len() as i32).to_be_bytes());
        msg.extend_from_slice(cf_bytes);
        msg
    }

    /// Build a SASLInitialResponse with no initial data (length = -1)
    fn build_sasl_initial_response_no_data(mechanism: &str) -> Vec<u8> {
        let mech_bytes = mechanism.as_bytes();
        let body_len = mech_bytes.len() + 1 + 4; // mechanism\0 + length(-1)
        let msg_len = 4 + body_len;
        let mut msg = Vec::new();
        msg.push(b'p');
        msg.extend_from_slice(&(msg_len as i32).to_be_bytes());
        msg.extend_from_slice(mech_bytes);
        msg.push(0);
        msg.extend_from_slice(&(-1i32).to_be_bytes()); // -1 = no initial data
        msg
    }

    #[tokio::test]
    async fn test_pgwire_scram_libpq_format_compatibility() {
        // Test with exact libpq wire format: mechanism\0 + length(4) + data
        let creds = crate::scram::generate_credentials("testpass");
        let (client_stream, server_stream) = tokio::io::duplex(8192);
        let (mut client_reader, mut client_writer) = tokio::io::split(client_stream);

        let creds_clone = creds.clone();
        let server_handle = tokio::spawn(async move {
            let (server_reader, server_writer) = tokio::io::split(server_stream);
            let mut reader = BufReader::new(server_reader);
            let mut writer = BufWriter::new(server_writer);
            do_scram_auth(&mut reader, &mut writer, &creds_clone).await
        });

        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        // Read AuthenticationSASL (type 10)
        let tag = client_reader.read_u8().await.unwrap();
        assert_eq!(tag, b'R');
        let len = client_reader.read_i32().await.unwrap() as usize;
        let _auth_type = client_reader.read_i32().await.unwrap();
        let remaining = len - 8;
        let mut sasl_data = vec![0u8; remaining];
        client_reader.read_exact(&mut sasl_data).await.unwrap();

        // Send SASLInitialResponse in exact libpq format (with 4-byte length prefix)
        let mut scram_client = crate::scram::ScramClient::new("user", "testpass");
        let client_first = scram_client.client_first();
        let sasl_initial = build_sasl_initial_response_libpq("SCRAM-SHA-256", &client_first);
        client_writer.write_all(&sasl_initial).await.unwrap();
        client_writer.flush().await.unwrap();

        // Read SASLContinue (type 11)
        let tag = client_reader.read_u8().await.unwrap();
        assert_eq!(tag, b'R');
        let len = client_reader.read_i32().await.unwrap() as usize;
        let _auth_type = client_reader.read_i32().await.unwrap();
        let remaining = len - 8;
        let mut sf_bytes = vec![0u8; remaining];
        client_reader.read_exact(&mut sf_bytes).await.unwrap();
        let server_first = String::from_utf8_lossy(&sf_bytes).to_string();

        // Send SASLResponse (client-final)
        let client_final = scram_client.client_final(&server_first).unwrap();
        let sasl_response = build_sasl_response(&client_final);
        client_writer.write_all(&sasl_response).await.unwrap();
        client_writer.flush().await.unwrap();

        // Read SASLFinal (type 12)
        let tag = client_reader.read_u8().await.unwrap();
        assert_eq!(tag, b'R');
        let len = client_reader.read_i32().await.unwrap() as usize;
        let _auth_type = client_reader.read_i32().await.unwrap();
        let remaining = len - 8;
        let mut final_bytes = vec![0u8; remaining];
        client_reader.read_exact(&mut final_bytes).await.unwrap();
        let server_final = String::from_utf8_lossy(&final_bytes).to_string();
        assert!(
            server_final.starts_with("v="),
            "Server final should be v=signature"
        );

        let result = server_handle.await.unwrap();
        assert!(
            result.is_ok(),
            "libpq-format SCRAM should succeed: {:?}",
            result
        );
    }

    #[tokio::test]
    async fn test_pgwire_scram_no_initial_response() {
        // Test that length=-1 (no initial response) is handled gracefully
        let creds = crate::scram::generate_credentials("testpass");
        let (client_stream, server_stream) = tokio::io::duplex(8192);
        let (mut client_reader, mut client_writer) = tokio::io::split(client_stream);

        let creds_clone = creds.clone();
        let server_handle = tokio::spawn(async move {
            let (server_reader, server_writer) = tokio::io::split(server_stream);
            let mut reader = BufReader::new(server_reader);
            let mut writer = BufWriter::new(server_writer);
            do_scram_auth(&mut reader, &mut writer, &creds_clone).await
        });

        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        // Read AuthenticationSASL (type 10)
        let tag = client_reader.read_u8().await.unwrap();
        assert_eq!(tag, b'R');
        let len = client_reader.read_i32().await.unwrap() as usize;
        let _auth_type = client_reader.read_i32().await.unwrap();
        let remaining = len - 8;
        let mut sasl_data = vec![0u8; remaining];
        client_reader.read_exact(&mut sasl_data).await.unwrap();

        // Send SASLInitialResponse with length=-1 (no data)
        let sasl_initial = build_sasl_initial_response_no_data("SCRAM-SHA-256");
        client_writer.write_all(&sasl_initial).await.unwrap();
        client_writer.flush().await.unwrap();

        // Server should return an error (empty client-first is invalid for SCRAM)
        let result = server_handle.await.unwrap();
        assert!(
            result.is_err(),
            "No initial response should fail SCRAM: {:?}",
            result
        );
    }

    // --- TLS Tests ---

    #[cfg(feature = "tls")]
    mod tls_tests {
        use super::*;

        fn generate_self_signed_cert() -> (String, String) {
            let cert = rcgen::generate_simple_self_signed(vec!["localhost".to_string()]).unwrap();
            let cert_pem = cert.cert.pem();
            let key_pem = cert.key_pair.serialize_pem();
            (cert_pem, key_pem)
        }

        fn create_tls_acceptor_from_pem(
            cert_pem: &str,
            key_pem: &str,
        ) -> tokio_rustls::TlsAcceptor {
            let certs: Vec<rustls::pki_types::CertificateDer<'static>> =
                rustls_pemfile::certs(&mut cert_pem.as_bytes())
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap();
            let key = rustls_pemfile::private_key(&mut key_pem.as_bytes())
                .unwrap()
                .unwrap();
            let config = rustls::ServerConfig::builder()
                .with_no_client_auth()
                .with_single_cert(certs, key)
                .unwrap();
            tokio_rustls::TlsAcceptor::from(std::sync::Arc::new(config))
        }

        #[test]
        fn test_pgwire_tls_config_wiring() {
            let (cert_pem, key_pem) = generate_self_signed_cert();
            let acceptor = create_tls_acceptor_from_pem(&cert_pem, &key_pem);
            let config = PgWireConfig {
                tls_acceptor: Some(acceptor),
                ..Default::default()
            };
            assert!(config.tls_acceptor.is_some());

            let config_no_tls = PgWireConfig::default();
            assert!(config_no_tls.tls_acceptor.is_none());
        }

        #[tokio::test]
        async fn test_pgwire_tls_ssl_request_accepted() {
            // Simulate: client sends SSL_REQUEST, server has TLS → responds with 'S'
            let (cert_pem, key_pem) = generate_self_signed_cert();
            let acceptor = create_tls_acceptor_from_pem(&cert_pem, &key_pem);

            // Start a listener, connect a client
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();

            let server_handle = tokio::spawn(async move {
                let (stream, _) = listener.accept().await.unwrap();
                stream.set_nodelay(true).ok();

                // Read 8 bytes (SSL request)
                let mut buf = [0u8; 8];
                let mut stream = stream;
                use tokio::io::AsyncReadExt;
                stream.read_exact(&mut buf).await.unwrap();

                let version = i32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]);
                assert_eq!(version, SSL_REQUEST);

                // Server would respond 'S' when TLS is configured
                use tokio::io::AsyncWriteExt;
                stream.write_all(&[b'S']).await.unwrap();
                stream.flush().await.unwrap();

                // TLS handshake would happen here, but we just verify the 'S' response
                true
            });

            // Client sends SSL request
            let client = tokio::net::TcpStream::connect(addr).await.unwrap();
            let (_, mut client_writer) = tokio::io::split(client);
            let mut ssl_request = Vec::new();
            ssl_request.extend_from_slice(&8i32.to_be_bytes());
            ssl_request.extend_from_slice(&SSL_REQUEST.to_be_bytes());
            use tokio::io::AsyncWriteExt;
            client_writer.write_all(&ssl_request).await.unwrap();

            assert!(server_handle.await.unwrap());
        }

        #[tokio::test]
        async fn test_pgwire_tls_ssl_request_declined_no_config() {
            // No TLS configured → server responds 'N'
            let config = PgWireConfig::default();
            assert!(config.tls_acceptor.is_none());

            // Build SSL_REQUEST as input
            let mut input_data = Vec::new();
            input_data.extend_from_slice(&8i32.to_be_bytes());
            input_data.extend_from_slice(&SSL_REQUEST.to_be_bytes());
            // After 'N' response, client sends a real startup:
            let startup = build_startup_message("user", "db");
            input_data.extend_from_slice(&startup);

            // In startup_handshake, SSL_REQUEST triggers 'N' + recursive call
            let mut input = std::io::Cursor::new(input_data);
            let mut output = Vec::new();

            let result = startup_handshake(&mut input, &mut output, &config).await;
            assert!(result.is_ok());
            // First byte of output should be 'N' (SSL declined)
            assert_eq!(output[0], b'N');
        }

        #[tokio::test]
        async fn test_pgwire_tls_handshake_succeeds() {
            // Full end-to-end TLS test: client→SSL_REQUEST→'S'→TLS handshake→startup→query
            let (cert_pem, key_pem) = generate_self_signed_cert();
            let acceptor = create_tls_acceptor_from_pem(&cert_pem, &key_pem);

            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();

            // Create a mock executor
            let dir = tempfile::tempdir().unwrap();
            let store = joule_db_amorphic::DurableAmorphicStore::open(dir.path()).unwrap();
            let amorphic =
                std::sync::Arc::new(crate::amorphic_adapter::AmorphicTableStorage::new(store));
            let executor: std::sync::Arc<dyn crate::query::QueryExecutor> =
                std::sync::Arc::new(crate::query::SimpleQueryExecutor::with_amorphic(amorphic));

            let config = PgWireConfig {
                tls_acceptor: Some(acceptor),
                ..Default::default()
            };

            let server_executor = executor.clone();
            let server_config = config.clone();
            let server_handle = tokio::spawn(async move {
                let (stream, _) = listener.accept().await.unwrap();
                handle_connection(
                    stream,
                    server_executor,
                    &server_config,
                    &PgWireStats::default(),
                )
                .await
            });

            // Client: send SSL request, do TLS handshake, then send startup + query
            let stream = tokio::net::TcpStream::connect(addr).await.unwrap();
            let mut stream = stream;

            // Send SSL request
            let mut ssl_request = Vec::new();
            ssl_request.extend_from_slice(&8i32.to_be_bytes());
            ssl_request.extend_from_slice(&SSL_REQUEST.to_be_bytes());
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            stream.write_all(&ssl_request).await.unwrap();
            stream.flush().await.unwrap();

            // Read response
            let response = stream.read_u8().await.unwrap();
            assert_eq!(response, b'S', "Server should accept SSL");

            // Now do TLS handshake as client
            let mut root_store = rustls::RootCertStore::empty();
            let certs: Vec<rustls::pki_types::CertificateDer<'static>> =
                rustls_pemfile::certs(&mut cert_pem.as_bytes())
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap();
            for cert in &certs {
                root_store.add(cert.clone()).unwrap();
            }
            let client_config = rustls::ClientConfig::builder()
                .with_root_certificates(root_store)
                .with_no_client_auth();
            let connector = tokio_rustls::TlsConnector::from(std::sync::Arc::new(client_config));
            let server_name = rustls::pki_types::ServerName::try_from("localhost").unwrap();
            let mut tls_stream = connector.connect(server_name, stream).await.unwrap();

            // Send startup message over TLS
            let startup = build_startup_message("test_user", "testdb");
            tls_stream.write_all(&startup).await.unwrap();
            tls_stream.flush().await.unwrap();

            // Read AuthenticationOk (R + 8 bytes)
            let tag = tls_stream.read_u8().await.unwrap();
            assert_eq!(tag, b'R');
            let len = tls_stream.read_i32().await.unwrap();
            assert_eq!(len, 8);
            let auth_type = tls_stream.read_i32().await.unwrap();
            assert_eq!(auth_type, 0, "Should get AuthenticationOk");

            // Send Terminate to close cleanly
            tls_stream.write_all(&[b'X']).await.unwrap();
            tls_stream.write_all(&4i32.to_be_bytes()).await.unwrap();
            tls_stream.flush().await.unwrap();

            // Server should complete without error
            let result = server_handle.await.unwrap();
            assert!(
                result.is_ok(),
                "Server should handle TLS connection: {:?}",
                result
            );
        }

        #[tokio::test]
        async fn test_pgwire_tls_query_over_tls() {
            let (cert_pem, key_pem) = generate_self_signed_cert();
            let acceptor = create_tls_acceptor_from_pem(&cert_pem, &key_pem);

            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();

            let dir = tempfile::tempdir().unwrap();
            let store = joule_db_amorphic::DurableAmorphicStore::open(dir.path()).unwrap();
            let amorphic =
                std::sync::Arc::new(crate::amorphic_adapter::AmorphicTableStorage::new(store));
            let executor: std::sync::Arc<dyn crate::query::QueryExecutor> =
                std::sync::Arc::new(crate::query::SimpleQueryExecutor::with_amorphic(amorphic));

            let config = PgWireConfig {
                tls_acceptor: Some(acceptor),
                ..Default::default()
            };

            let server_executor = executor.clone();
            let server_config = config.clone();
            let server_handle = tokio::spawn(async move {
                let (stream, _) = listener.accept().await.unwrap();
                handle_connection(
                    stream,
                    server_executor,
                    &server_config,
                    &PgWireStats::default(),
                )
                .await
            });

            // Client setup
            let stream = tokio::net::TcpStream::connect(addr).await.unwrap();
            let mut stream = stream;

            use tokio::io::{AsyncReadExt, AsyncWriteExt};

            // SSL request
            let mut ssl_request = Vec::new();
            ssl_request.extend_from_slice(&8i32.to_be_bytes());
            ssl_request.extend_from_slice(&SSL_REQUEST.to_be_bytes());
            stream.write_all(&ssl_request).await.unwrap();
            let response = stream.read_u8().await.unwrap();
            assert_eq!(response, b'S');

            // TLS handshake
            let mut root_store = rustls::RootCertStore::empty();
            let certs: Vec<rustls::pki_types::CertificateDer<'static>> =
                rustls_pemfile::certs(&mut cert_pem.as_bytes())
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap();
            for cert in &certs {
                root_store.add(cert.clone()).unwrap();
            }
            let client_config = rustls::ClientConfig::builder()
                .with_root_certificates(root_store)
                .with_no_client_auth();
            let connector = tokio_rustls::TlsConnector::from(std::sync::Arc::new(client_config));
            let server_name = rustls::pki_types::ServerName::try_from("localhost").unwrap();
            let mut tls_stream = connector.connect(server_name, stream).await.unwrap();

            // Startup
            let startup = build_startup_message("test_user", "testdb");
            tls_stream.write_all(&startup).await.unwrap();
            tls_stream.flush().await.unwrap();

            // Consume startup response (AuthOk + ParameterStatus + BackendKeyData + ReadyForQuery)
            let mut response_buf = vec![0u8; 4096];
            let n = tls_stream.read(&mut response_buf).await.unwrap();
            assert!(n > 0);

            // Send a simple query: SELECT 1 AS value
            let sql = b"SELECT 1 AS value\0";
            let mut query_msg = Vec::new();
            query_msg.push(b'Q');
            query_msg.extend_from_slice(&((sql.len() as i32) + 4).to_be_bytes());
            query_msg.extend_from_slice(sql);
            tls_stream.write_all(&query_msg).await.unwrap();
            tls_stream.flush().await.unwrap();

            // Read response — should contain row data
            let mut resp = vec![0u8; 4096];
            let n = tls_stream.read(&mut resp).await.unwrap();
            assert!(n > 0, "Should receive query response over TLS");

            // Find 'T' (RowDescription) or 'D' (DataRow) in response
            let has_row_data = resp[..n].iter().any(|&b| b == b'T' || b == b'D');
            assert!(
                has_row_data,
                "Response should contain row description or data"
            );

            // Terminate
            tls_stream.write_all(&[b'X']).await.unwrap();
            tls_stream.write_all(&4i32.to_be_bytes()).await.unwrap();
            tls_stream.flush().await.unwrap();

            let result = server_handle.await.unwrap();
            assert!(result.is_ok());
        }
    }

    // ── Parameter substitution tests ─────────────────────────────────

    #[test]
    fn test_substitute_params_basic() {
        let sql = "SELECT * FROM users WHERE id = $1 AND name = $2";
        let params = vec![serde_json::json!(42), serde_json::json!("alice")];
        let result = substitute_params(sql, &params);
        assert_eq!(
            result,
            "SELECT * FROM users WHERE id = 42 AND name = 'alice'"
        );
    }

    #[test]
    fn test_substitute_params_null_and_bool() {
        let sql = "INSERT INTO t VALUES ($1, $2, $3)";
        let params = vec![
            serde_json::Value::Null,
            serde_json::json!(true),
            serde_json::json!(false),
        ];
        let result = substitute_params(sql, &params);
        assert_eq!(result, "INSERT INTO t VALUES (NULL, TRUE, FALSE)");
    }

    #[test]
    fn test_substitute_params_sql_injection_escaped() {
        let sql = "SELECT * FROM users WHERE name = $1";
        let params = vec![serde_json::json!("O'Brien")];
        let result = substitute_params(sql, &params);
        assert_eq!(result, "SELECT * FROM users WHERE name = 'O''Brien'");
    }

    #[test]
    fn test_substitute_params_inside_string_literal_untouched() {
        let sql = "SELECT '$1' AS literal, $1 AS param";
        let params = vec![serde_json::json!(99)];
        let result = substitute_params(sql, &params);
        assert_eq!(result, "SELECT '$1' AS literal, 99 AS param");
    }

    #[test]
    fn test_substitute_params_empty() {
        let sql = "SELECT 1";
        let result = substitute_params(sql, &[]);
        assert_eq!(result, "SELECT 1");
    }

    #[test]
    fn test_substitute_params_multi_digit() {
        let sql = "SELECT $1, $10, $2";
        let params: Vec<serde_json::Value> = (1..=10).map(|i| serde_json::json!(i)).collect();
        let result = substitute_params(sql, &params);
        assert_eq!(result, "SELECT 1, 10, 2");
    }

    #[test]
    fn split_csv_parallel_matches_sequential() {
        let mut d = String::new();
        for i in 0..60_000 {
            d.push_str(&format!("{i},,u{},{}.5\r\n", i % 13, i));
            if i % 977 == 0 {
                d.push('\n');
            }
        }
        d.push_str("last,1");
        assert!(d.len() >= 1 << 20);
        assert_eq!(split_csv(&d, ',', ""), split_csv_seq(&d, ',', ""));
    }

    #[test]
    fn copy_parse_and_fields() {
        let c = parse_copy("COPY t (a, b) FROM STDIN WITH (FORMAT csv, HEADER true)").unwrap();
        assert!(c.from_stdin && c.csv && c.header && c.columns == vec!["a", "b"]);
        let o = parse_copy("COPY (SELECT 1) TO STDOUT").unwrap();
        assert!(o.is_query && !o.from_stdin && o.delimiter == '\t');
        assert!(parse_copy("COPY t FROM '/etc/passwd'").is_none());
        let f = parse_copy("COPY t FROM '/d/x.parquet'").unwrap();
        assert!(
            f.from_stdin && f.file.as_ref().unwrap().1 == crate::file_formats::FileFormat::Parquet
        );
        let g = parse_copy("COPY (SELECT 1) TO 'out.bin' (FORMAT arrow)").unwrap();
        assert!(!g.from_stdin && g.file.unwrap().1 == crate::file_formats::FileFormat::ArrowFile);
        assert_eq!(
            split_copy_text("1\t\\N\ta\\tb", '\t', "\\N"),
            vec![Some("1".into()), None, Some("a\tb".into())]
        );
        let rows = split_csv("1,\"x,y\",\n2,\"q\"\"\",z\n", ',', "");
        assert_eq!(rows[0], vec![Some("1".into()), Some("x,y".into()), None]);
        assert_eq!(
            rows[1],
            vec![Some("2".into()), Some("q\"".into()), Some("z".into())]
        );
        assert_eq!(sql_literal(&Some("007".into())), "'007'");
        assert_eq!(sql_literal(&Some("2.5".into())), "2.5");
        assert_eq!(sql_literal(&Some("o'k".into())), "'o''k'");
    }

    #[test]
    fn params_decode_by_oid_and_format() {
        assert_eq!(decode_param(b"42", 0, 23), serde_json::json!(42));
        assert_eq!(decode_param(b"1.5", 0, 701), serde_json::json!(1.5));
        assert_eq!(decode_param(b"42", 0, 0), serde_json::json!("42"));
        assert_eq!(
            decode_param(&7i32.to_be_bytes(), 1, 23),
            serde_json::json!(7)
        );
        assert_eq!(
            decode_param(&2.5f64.to_be_bytes(), 1, 701),
            serde_json::json!(2.5)
        );
        assert_eq!(decode_param(b"t", 0, 16), serde_json::json!(true));
    }

    #[test]
    fn column_oids_are_consistent() {
        let rows = vec![
            vec![serde_json::json!(1), serde_json::json!(1.5)],
            vec![serde_json::json!(5_000_000_000i64), serde_json::json!(2)],
        ];
        assert_eq!(column_oids(&rows, 2, &[]), vec![20, 701]);
        assert_eq!(
            strip_pg_catalog(
                "select pg_catalog.version(), 'pg_catalog.x' from pg_catalog.pg_class"
            ),
            "select version(), 'pg_catalog.x' from pg_class"
        );
        // multi-byte text must not split a char (stress_pgwire unicode regression)
        assert_eq!(
            strip_pg_catalog("SELECT 'héllo 世界 🎉' FROM t"),
            "SELECT 'héllo 世界 🎉' FROM t"
        );
        assert_eq!(
            strip_pg_catalog("SELECT 世界, pg_catalog.version()"),
            "SELECT 世界, version()"
        );
        assert!(
            returns_rows("  WITH a AS (SELECT 1) SELECT * FROM a")
                && !returns_rows("INSERT INTO t VALUES (1)")
        );
        assert_eq!(count_placeholders("SELECT $1, $3"), 3);
    }
}
