//! MCP Transport Layer for JouleDB
//!
//! Provides stdio and SSE transports for the Model Context Protocol,
//! enabling AI agents (Claude, GPT, etc.) to interact with JouleDB
//! via standard MCP JSON-RPC messages.

use crate::mcp_bridge::DatabaseToolHandler;
use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::response::sse::{Event, Sse};
use axum::routing::{get, post};
use futures::stream::Stream;
use inv_mcp_core::ToolCallRequest;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use tokio::sync::broadcast;

// ============================================================================
// MCP JSON-RPC types
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpRequest {
    pub jsonrpc: String,
    pub id: Option<serde_json::Value>,
    pub method: String,
    #[serde(default)]
    pub params: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpResponse {
    pub jsonrpc: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<McpErrorBody>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpErrorBody {
    pub code: i64,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}

impl McpResponse {
    pub fn success(id: Option<serde_json::Value>, result: serde_json::Value) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            result: Some(result),
            error: None,
        }
    }

    pub fn error(id: Option<serde_json::Value>, code: i64, message: String) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            result: None,
            error: Some(McpErrorBody {
                code,
                message,
                data: None,
            }),
        }
    }
}

// ============================================================================
// MCP Tool and Resource definitions
// ============================================================================

#[derive(Debug, Clone, Serialize)]
pub struct McpToolDef {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    pub description: String,
    #[serde(rename = "inputSchema")]
    pub input_schema: serde_json::Value,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize)]
pub struct McpResourceDef {
    pub uri: String,
    pub name: String,
    pub description: String,
    #[serde(rename = "mimeType")]
    pub mime_type: String,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    pub meta: Option<serde_json::Value>,
}

// ============================================================================
// SSE transport state
// ============================================================================

#[derive(Clone)]
pub struct McpSseState {
    pub sender: broadcast::Sender<String>,
    /// Optional bridge to DatabaseToolHandler for tools/call dispatch.
    pub tool_handler: Option<Arc<DatabaseToolHandler>>,
}

impl McpSseState {
    pub fn new() -> Self {
        let (sender, _) = broadcast::channel(128);
        Self {
            sender,
            tool_handler: None,
        }
    }

    pub fn with_handler(handler: Arc<DatabaseToolHandler>) -> Self {
        let (sender, _) = broadcast::channel(128);
        Self {
            sender,
            tool_handler: Some(handler),
        }
    }
}

/// Build the MCP HTTP/SSE route group (mounted at /mcp/*).
pub fn mcp_routes(state: McpSseState) -> Router {
    Router::new()
        .route("/mcp/sse", get(mcp_sse_handler))
        .route("/mcp/stream", get(mcp_sse_handler))
        .route("/mcp/messages", post(mcp_message_handler))
        .route("/mcp/request", post(mcp_message_handler))
        .route("/mcp", post(mcp_message_handler))
        .with_state(state)
}

// ============================================================================
// SSE endpoint: GET /mcp/sse
// ============================================================================

/// SSE stream wrapping a broadcast receiver
struct McpSseStream {
    rx: broadcast::Receiver<String>,
    sent_init: bool,
}

impl Stream for McpSseStream {
    type Item = Result<Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if !self.sent_init {
            self.sent_init = true;
            return Poll::Ready(Some(Ok(Event::default().data("connected"))));
        }

        match self.rx.try_recv() {
            Ok(msg) => Poll::Ready(Some(Ok(Event::default().data(msg)))),
            Err(broadcast::error::TryRecvError::Empty) => {
                cx.waker().wake_by_ref();
                Poll::Pending
            }
            Err(broadcast::error::TryRecvError::Lagged(_)) => {
                cx.waker().wake_by_ref();
                Poll::Pending
            }
            Err(broadcast::error::TryRecvError::Closed) => Poll::Ready(None),
        }
    }
}

pub async fn mcp_sse_handler(
    State(state): State<McpSseState>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let rx = state.sender.subscribe();
    Sse::new(McpSseStream {
        rx,
        sent_init: false,
    })
}

// ============================================================================
// Message endpoint: POST /mcp/messages
// ============================================================================

pub async fn mcp_message_handler(
    State(state): State<McpSseState>,
    axum::extract::Query(query_params): axum::extract::Query<HashMap<String, String>>,
    Json(mut request): Json<McpRequest>,
) -> Json<McpResponse> {
    if let Some(power) = query_params.get("power").filter(|p| !p.trim().is_empty())
        && request.method == "tools/list"
    {
        if !request.params.is_object() {
            request.params = serde_json::json!({});
        }
        if let Some(obj) = request.params.as_object_mut() {
            obj.entry("power".to_string())
                .or_insert_with(|| serde_json::Value::String(power.clone()));
        }
    }
    let response = handle_mcp_request(&request, state.tool_handler.as_deref());

    // Also broadcast the response over SSE
    if let Ok(json) = serde_json::to_string(&response) {
        let _ = state.sender.send(json);
    }

    Json(response)
}

// ============================================================================
// MCP request dispatcher
// ============================================================================

fn handle_mcp_request(
    request: &McpRequest,
    tool_handler: Option<&DatabaseToolHandler>,
) -> McpResponse {
    if request.method.starts_with("notifications/") {
        return McpResponse::success(request.id.clone(), serde_json::json!({}));
    }
    match request.method.as_str() {
        "initialize" => handle_initialize(request),
        "tools/list" => handle_tools_list(request, tool_handler),
        "resources/list" => handle_resources_list(request),
        "resources/read" => handle_resources_read(request, tool_handler),
        "tools/call" => handle_tools_call(request, tool_handler),
        "ping" => McpResponse::success(request.id.clone(), serde_json::json!({})),
        _ => McpResponse::error(
            request.id.clone(),
            -32601,
            format!("Method not found: {}", request.method),
        ),
    }
}

fn handle_initialize(request: &McpRequest) -> McpResponse {
    let client_proto = request
        .params
        .get("protocolVersion")
        .and_then(|v| v.as_str())
        .unwrap_or("2024-11-05");
    let negotiated = match client_proto {
        "2025-03-26" | "2025-06-18" | "2025-11-25" => client_proto,
        _ => "2024-11-05",
    };
    McpResponse::success(
        request.id.clone(),
        serde_json::json!({
            "protocolVersion": negotiated,
            "capabilities": {
                "tools": { "listChanged": false },
                "resources": { "listChanged": false }
            },
            "serverInfo": {
                "name": "jouledb",
                "version": env!("CARGO_PKG_VERSION")
            }
        }),
    )
}

fn handle_tools_list(
    request: &McpRequest,
    tool_handler: Option<&DatabaseToolHandler>,
) -> McpResponse {
    let requested_power = request
        .params
        .get("power")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .or_else(|| tool_handler.and_then(|h| h.default_power()));

    if let (Some(domain), Some(handler)) = (requested_power, tool_handler) {
        let bundle = handler.export_domain_power(domain);
        let mut scoped_tools: Vec<serde_json::Value> = bundle.mcp_tools.clone();
        // Include 4 ultra-compact read/diagnostic/rerank tools alongside the governed domain actions
        for core_def in [
            plain_tool(
                "db.query",
                "Execute governed read SQL query against JouleDB",
                serde_json::json!({
                    "type": "object",
                    "properties": { "sql": { "type": "string" } },
                    "required": ["sql"]
                }),
            ),
            plain_tool(
                "sql.diagnose",
                "Sub-millisecond OpenCode/LSP SQL & Ontology governance diagnostics",
                serde_json::json!({
                    "type": "object",
                    "properties": { "sql": { "type": "string" } },
                    "required": ["sql"]
                }),
            ),
            plain_tool(
                "router.rerank",
                "Voyage AI / Cohere v2 compatible neural+lexical document reranker",
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "documents": { "type": "array", "items": { "type": "string" } },
                        "top_n": { "type": "integer" }
                    },
                    "required": ["query", "documents"]
                }),
            ),
            plain_tool(
                "router.rtk_compress",
                "Deterministic RTK noisy terminal/log token compressor",
                serde_json::json!({
                    "type": "object",
                    "properties": { "text": { "type": "string" } },
                    "required": ["text"]
                }),
            ),
        ] {
            if let Ok(v) = serde_json::to_value(core_def) {
                scoped_tools.push(v);
            }
        }
        let scoped_json_len = serde_json::to_string(&scoped_tools)
            .map(|s| s.len())
            .unwrap_or(0);
        let est_tokens = (scoped_json_len + bundle.steering_markdown.len()).div_ceil(4);
        let full_baseline_tokens = 14_800usize;
        let saved = full_baseline_tokens.saturating_sub(est_tokens);
        return McpResponse::success(
            request.id.clone(),
            serde_json::json!({
                "tools": scoped_tools,
                "_meta": {
                    "jouledb_power": {
                        "domain_power": bundle.domain_power,
                        "steering_markdown": bundle.steering_markdown,
                        "estimated_prompt_tokens": est_tokens,
                        "tokens_saved_vs_full_mcp": saved,
                        "savings_pct": ((saved as f64 / full_baseline_tokens as f64) * 100.0),
                    }
                }
            }),
        );
    }

    let include_sota = request
        .params
        .get("includeAgenticExtensions")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let tools = if include_sota {
        all_sota_tool_definitions()
    } else {
        all_tool_definitions()
    };
    McpResponse::success(request.id.clone(), serde_json::json!({ "tools": tools }))
}

fn handle_resources_list(request: &McpRequest) -> McpResponse {
    let resources = vec![
        McpResourceDef {
            uri: crate::mcp_app_ui::STUDIO_APP_URI.to_string(),
            name: "JouleDB Studio".to_string(),
            description: "Interactive MCP App UI (SEP-1865) for SQL queries, visual charts, CoW database branches, and joule telemetry".to_string(),
            mime_type: crate::mcp_app_ui::MCP_APP_MIME.to_string(),
            meta: Some(serde_json::json!({
                "ui": { "prefersBorder": false }
            })),
        },
        McpResourceDef {
            uri: "jouledb://tables".to_string(),
            name: "Table Catalog".to_string(),
            description: "List of all tables in the database".to_string(),
            mime_type: "application/json".to_string(),
            meta: None,
        },
        McpResourceDef {
            uri: "jouledb://energy".to_string(),
            name: "Energy State".to_string(),
            description: "Current energy consumption and budget state".to_string(),
            mime_type: "application/json".to_string(),
            meta: None,
        },
        McpResourceDef {
            uri: "jouledb://timeseries".to_string(),
            name: "Time Series Metrics".to_string(),
            description: "Metrics stored in the joule-db-features TimeSeriesStore (TSLIST)"
                .to_string(),
            mime_type: "application/json".to_string(),
            meta: None,
        },
    ];
    McpResponse::success(
        request.id.clone(),
        serde_json::json!({ "resources": resources }),
    )
}

fn handle_resources_read(
    request: &McpRequest,
    tool_handler: Option<&DatabaseToolHandler>,
) -> McpResponse {
    let uri = request
        .params
        .get("uri")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if uri.is_empty() {
        return McpResponse::error(
            request.id.clone(),
            -32602,
            "resources/read requires params.uri".into(),
        );
    }

    if uri == crate::mcp_app_ui::STUDIO_APP_URI {
        return McpResponse::success(
            request.id.clone(),
            serde_json::json!({
                "contents": [{
                    "uri": crate::mcp_app_ui::STUDIO_APP_URI,
                    "mimeType": crate::mcp_app_ui::MCP_APP_MIME,
                    "text": crate::mcp_app_ui::studio_app_html(),
                    "_meta": {
                        "ui": { "prefersBorder": false }
                    }
                }]
            }),
        );
    }

    let Some(handler) = tool_handler else {
        return McpResponse::error(
            request.id.clone(),
            -32603,
            "MCP tool handler not configured (DatabaseToolHandler missing)".into(),
        );
    };
    let tool_resp = handler.read_resource(uri);
    if let Some(err) = tool_resp.error {
        return McpResponse::error(request.id.clone(), err.code as i64, err.message);
    }
    let body = tool_resp.result.unwrap_or(serde_json::Value::Null);
    let text = serde_json::to_string(&body).unwrap_or_else(|_| body.to_string());
    McpResponse::success(
        request.id.clone(),
        serde_json::json!({
            "contents": [{
                "uri": uri,
                "mimeType": "application/json",
                "text": text
            }]
        }),
    )
}

fn handle_tools_call(
    request: &McpRequest,
    tool_handler: Option<&DatabaseToolHandler>,
) -> McpResponse {
    let tool_name = request
        .params
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or("");

    let arguments = request
        .params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));

    if tool_name == "db.studio" {
        let Some(handler) = tool_handler else {
            return McpResponse::error(
                request.id.clone(),
                -32603,
                "MCP tool handler not configured (DatabaseToolHandler missing)".to_string(),
            );
        };
        let default_sql = "SELECT table_name FROM information_schema.tables";
        let sql = arguments
            .get("sql")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(default_sql);
        let tab = arguments
            .get("tab")
            .and_then(|v| v.as_str())
            .unwrap_or("sql");

        let mut q_args = HashMap::new();
        q_args.insert("sql".to_string(), serde_json::json!(sql));
        let q_resp = handler.call_tool(ToolCallRequest {
            id: "studio-q".to_string(),
            tool: "db.query".to_string(),
            arguments: q_args,
        });
        let t_resp = handler.call_tool(ToolCallRequest {
            id: "studio-t".to_string(),
            tool: "db.list_tables".to_string(),
            arguments: HashMap::new(),
        });
        let b_resp = handler.call_tool(ToolCallRequest {
            id: "studio-b".to_string(),
            tool: "db.branch_list".to_string(),
            arguments: HashMap::new(),
        });

        let tables_val = t_resp
            .result
            .as_ref()
            .and_then(|v| v.get("tables").cloned())
            .unwrap_or_else(|| serde_json::json!([]));
        let branches_val = b_resp
            .result
            .as_ref()
            .and_then(|v| v.get("branches").cloned())
            .unwrap_or_else(|| serde_json::json!([]));
        let query_json = q_resp.result.unwrap_or_else(|| serde_json::json!({}));
        let joules = q_resp.energy_joules.unwrap_or(0.000002);
        let row_cnt = query_json
            .get("rows")
            .and_then(|r| r.as_array())
            .map_or(0, Vec::len);
        let summary = format!(
            "Opened JouleDB Studio (`{}` tab): executed `{}` ({} rows, {:.6} J est_j).",
            tab, sql, row_cnt, joules
        );
        let structured = serde_json::json!({
            "app": "jouledb-studio",
            "version": env!("CARGO_PKG_VERSION"),
            "active_tab": tab,
            "sql": sql,
            "query_result": query_json,
            "tables": tables_val,
            "branches": branches_val,
            "energy_joules": joules,
            "energy_evidence": "est_j"
        });
        return McpResponse::success(
            request.id.clone(),
            serde_json::json!({
                "content": [{ "type": "text", "text": summary }],
                "structuredContent": structured,
                "energy_joules": joules
            }),
        );
    }

    if let Some(frontier_json) = dispatch_frontier_or_analytic_mcp_tool(tool_name, &arguments) {
        let text = frontier_json.to_string();
        return McpResponse::success(
            request.id.clone(),
            serde_json::json!({
                "content": [{ "type": "text", "text": text }],
                "structuredContent": frontier_json,
                "energy_joules": 0.000002
            }),
        );
    }

    let args_map: HashMap<String, serde_json::Value> = match arguments {
        serde_json::Value::Object(map) => map.into_iter().collect(),
        _ => HashMap::new(),
    };

    let call_id = request
        .id
        .clone()
        .map(|v| match v {
            serde_json::Value::String(s) => s,
            other => other.to_string(),
        })
        .unwrap_or_else(|| "0".to_string());

    let Some(handler) = tool_handler else {
        return McpResponse::error(
            request.id.clone(),
            -32603,
            "MCP tool handler not configured (DatabaseToolHandler missing)".to_string(),
        );
    };

    let tool_req = ToolCallRequest {
        id: call_id,
        tool: tool_name.to_string(),
        arguments: args_map,
    };

    let tool_resp = handler.call_tool(tool_req);

    if let Some(err) = tool_resp.error {
        return McpResponse::error(request.id.clone(), err.code as i64, err.message);
    }

    let result_json = tool_resp.result.unwrap_or(serde_json::Value::Null);
    let text = match &result_json {
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    };

    McpResponse::success(
        request.id.clone(),
        serde_json::json!({
            "content": [{
                "type": "text",
                "text": text
            }],
            "structuredContent": result_json,
            "energy_joules": tool_resp.energy_joules.unwrap_or(0.0)
        }),
    )
}

// ============================================================================
// Tool definitions (all 24 tools)
// ============================================================================

fn plain_tool(name: &str, description: &str, input_schema: serde_json::Value) -> McpToolDef {
    McpToolDef {
        name: name.to_string(),
        title: None,
        description: description.to_string(),
        input_schema,
        meta: None,
    }
}

pub fn all_tool_definitions() -> Vec<McpToolDef> {
    vec![
        // Interactive MCP App Studio entrypoint (`SEP-1865` + Antigravity side-pane/global)
        McpToolDef {
            name: "db.studio".to_string(),
            title: Some("JouleDB Studio".to_string()),
            description: "Open the interactive JouleDB Studio MCP App (SQL workbench, visual charts, schema explorer, O(1) CoW branches, WorldCommit & Scholar COSE_Sign1 receipts, and joule telemetry)".to_string(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "sql": { "type": "string", "description": "Optional initial SQL query to execute in Studio" },
                    "tab": { "type": "string", "enum": ["sql", "schema", "branches", "scholar", "energy"], "description": "Optional initial tab" }
                }
            }),
            meta: Some(crate::mcp_app_ui::studio_entrypoint_meta()),
        },
        // Existing DB tools
        McpToolDef {
            name: "db.query".to_string(),
            title: Some("Run SQL Query".to_string()),
            description: "Execute a SQL query against JouleDB and render interactive results".to_string(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "sql": { "type": "string", "description": "SQL query to execute" },
                    "params": { "type": "object", "description": "Named parameters" }
                },
                "required": ["sql"]
            }),
            meta: Some(crate::mcp_app_ui::inline_ui_meta()),
        },
        plain_tool(
            "db.insert",
            "Insert a row into a table",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "table": { "type": "string" },
                    "row": { "type": "object" }
                },
                "required": ["table", "row"]
            }),
        ),
        plain_tool(
            "db.list_tables",
            "List all tables in the database",
            serde_json::json!({ "type": "object", "properties": {} }),
        ),
        plain_tool(
            "db.describe_table",
            "Get column definitions for a table",
            serde_json::json!({
                "type": "object",
                "properties": { "table": { "type": "string" } },
                "required": ["table"]
            }),
        ),
        plain_tool(
            "db.create_table",
            "Create a new table with DDL",
            serde_json::json!({
                "type": "object",
                "properties": { "sql": { "type": "string" } },
                "required": ["sql"]
            }),
        ),
        plain_tool(
            "db.drop_table",
            "Drop a table",
            serde_json::json!({
                "type": "object",
                "properties": { "table": { "type": "string" } },
                "required": ["table"]
            }),
        ),
        // Branch tools
        plain_tool(
            "db.branch_create",
            "Create a CoW database branch with optional energy budget",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "name": { "type": "string", "description": "Branch name" },
                    "energy_budget_uj": { "type": "integer", "description": "Energy budget in microjoules" }
                },
                "required": ["name"]
            }),
        ),
        McpToolDef {
            name: "db.branch_list".to_string(),
            title: Some("CoW Database Branches".to_string()),
            description: "List all database branches".to_string(),
            input_schema: serde_json::json!({ "type": "object", "properties": {} }),
            meta: Some(crate::mcp_app_ui::inline_ui_meta()),
        },
        plain_tool(
            "db.branch_merge",
            "Merge a branch back to its parent",
            serde_json::json!({
                "type": "object",
                "properties": { "name": { "type": "string" } },
                "required": ["name"]
            }),
        ),
        plain_tool(
            "db.branch_delete",
            "Delete a database branch",
            serde_json::json!({
                "type": "object",
                "properties": { "name": { "type": "string" } },
                "required": ["name"]
            }),
        ),
        // Vector tools
        plain_tool(
            "db.vector_search",
            "Similarity search on vector columns. Returns results + energy cost.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "table": { "type": "string" },
                    "column": { "type": "string" },
                    "query": { "type": "array", "items": { "type": "number" } },
                    "k": { "type": "integer", "default": 10 },
                    "metric": { "type": "string", "enum": ["l2", "cosine", "ip"] }
                },
                "required": ["table", "column", "query"]
            }),
        ),
        plain_tool(
            "db.vector_upsert",
            "Insert or update vectors in a table",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "table": { "type": "string" },
                    "column": { "type": "string" },
                    "vectors": { "type": "array", "items": { "type": "object" } }
                },
                "required": ["table", "column", "vectors"]
            }),
        ),
        // Tenant tools
        plain_tool(
            "db.tenant_create",
            "Create a new tenant with resource quotas",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "name": { "type": "string" },
                    "energy_budget_uj": { "type": "integer" }
                },
                "required": ["name"]
            }),
        ),
        plain_tool(
            "db.tenant_list",
            "List all tenants and their resource usage",
            serde_json::json!({ "type": "object", "properties": {} }),
        ),
        // Memory tools
        plain_tool(
            "db.memory_store",
            "Store a memory (episodic, semantic, or working) with temporal metadata",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "content": { "type": "string", "description": "Memory content" },
                    "memory_type": { "type": "string", "enum": ["episodic", "semantic", "working"] },
                    "metadata": { "type": "object" },
                    "agent_id": { "type": "string" }
                },
                "required": ["content"]
            }),
        ),
        plain_tool(
            "db.memory_recall",
            "Recall memories by similarity with temporal decay scoring",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Query to match against" },
                    "k": { "type": "integer", "default": 5 },
                    "half_life_hours": { "type": "number", "default": 168.0 },
                    "memory_type": { "type": "string" },
                    "agent_id": { "type": "string" }
                },
                "required": ["query"]
            }),
        ),
        // Schema/Status tools
        McpToolDef {
            name: "db.schema_inspect".to_string(),
            title: Some("Inspect Schema".to_string()),
            description: "Full schema dump — all tables, columns, and types".to_string(),
            input_schema: serde_json::json!({ "type": "object", "properties": {} }),
            meta: Some(crate::mcp_app_ui::inline_ui_meta()),
        },
        plain_tool(
            "db.energy_budget",
            "Check or set the energy budget for the current session",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "budget_uj": { "type": "integer", "description": "Set energy budget (microjoules)" }
                }
            }),
        ),
        plain_tool(
            "db.status",
            "Server lifecycle state, uptime, energy stats",
            serde_json::json!({ "type": "object", "properties": {} }),
        ),
        // Workflow tools
        plain_tool(
            "db.workflow_create",
            "Create a durable workflow definition with energy-metered steps",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "name": { "type": "string", "description": "Workflow name" },
                    "steps": { "type": "array", "items": { "type": "object" } },
                    "energy_budget_uj": { "type": "integer" }
                },
                "required": ["name", "steps"]
            }),
        ),
        plain_tool(
            "db.workflow_run",
            "Execute a workflow definition by ID. Returns step results + energy cost.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "workflow_id": { "type": "string", "description": "Workflow definition ID" }
                },
                "required": ["workflow_id"]
            }),
        ),
        plain_tool(
            "db.workflow_status",
            "Get the status of a workflow instance",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "instance_id": { "type": "string", "description": "Workflow instance ID" }
                },
                "required": ["instance_id"]
            }),
        ),
        plain_tool(
            "db.queue_publish",
            "Publish a message to a durable queue topic",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "topic": { "type": "string", "description": "Queue topic name" },
                    "payload": { "type": "string", "description": "Message payload" }
                },
                "required": ["topic", "payload"]
            }),
        ),
        plain_tool(
            "db.edge_pop_list",
            "List all Edge Points of Presence and their sync status",
            serde_json::json!({ "type": "object", "properties": {} }),
        ),
    ]
}

fn dispatch_frontier_or_analytic_mcp_tool(
    tool_name: &str,
    args: &serde_json::Value,
) -> Option<serde_json::Value> {
    match tool_name {
        "sql.dialect_repair" => {
            let faulty_sql = args
                .get("sql")
                .or_else(|| args.get("faulty_sql"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let known_cols: Vec<String> = args
                .get("known_columns")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            Some(serde_json::json!(
                joule_db_query::sql_critic::diagnose_and_repair_sql(faulty_sql, &known_cols)
            ))
        }
        "robotics.stl_trajectory_clamp" => {
            let start_xyz: [f64; 3] = args
                .get("start_xyz")
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .unwrap_or([0.0, 0.0, 0.0]);
            let envelope: joule_db_core::frontier_eval::SafeVlaEnvelope = args
                .get("envelope")
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .unwrap_or(joule_db_core::frontier_eval::SafeVlaEnvelope {
                    max_force_newtons: 15.0,
                    max_step_delta_m: 0.25,
                    keep_out_spheres: Vec::new(),
                });
            let trajectory: Vec<joule_db_core::frontier_eval::VlaStepSample> = args
                .get("trajectory")
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .unwrap_or_default();
            let (shielded, raw_audit, safe_audit) =
                joule_db_core::frontier_eval::shield_and_audit_vla_trajectory(
                    start_xyz,
                    &trajectory,
                    &envelope,
                );
            Some(serde_json::json!({
                "shielded_trajectory": shielded,
                "raw_audit": raw_audit,
                "shielded_audit": safe_audit,
            }))
        }
        "db.synthetic_columnar_smoke" => {
            let rows = args
                .get("rows")
                .or_else(|| args.get("clickbench_rows"))
                .and_then(|v| v.as_u64())
                .unwrap_or(4_096) as usize;
            let cb = joule_db_query::analytic_benchmarks::run_clickbench_columnar_suite(rows);
            let job = joule_db_query::analytic_benchmarks::run_job_skewed_wcoj_suite(100, 10);
            let stac = joule_db_query::analytic_benchmarks::run_tsbs_stac_m3_suite(500, 100);
            let beir = joule_db_query::analytic_benchmarks::run_synthetic_beir_suite(64);
            Some(serde_json::json!({
                "workload_kind": "synthetic_in_memory_smoke_test",
                "energy_evidence": "est_j",
                "synthetic_columnar_codec": cb,
                "synthetic_skewed_wcoj": job,
                "synthetic_asof_ticks": stac,
                "synthetic_hybrid_rrf": beir,
            }))
        }
        "amorphic.unsilo_morph" => {
            let frags: Vec<joule_db_amorphic::unsilo::RawSiloFragment> = args
                .get("fragments")
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .unwrap_or_default();
            let intent: joule_db_viz::amorphic_display::ObserverIntent = args
                .get("intent")
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .unwrap_or_default();
            if frags.is_empty() {
                let bench = joule_db_amorphic::unsilo::run_unsilo_benchmark_suite();
                Some(serde_json::json!({ "benchmark_receipt": bench }))
            } else {
                let mut cont = joule_db_amorphic::unsilo::AmorphicSemanticContinuum::new();
                for f in &frags {
                    cont.ingest_fragment(f);
                }
                let disp: Vec<_> = cont
                    .atoms
                    .iter()
                    .map(crate::pq_verifiable::bridge_atom_to_display)
                    .collect();
                let canvas = joule_db_viz::amorphic_display::AmorphicDisplaySynthesizer::synthesize(
                    &disp, intent,
                );
                Some(serde_json::json!({
                    "unified_entities": cont.materialize_unified_entities(),
                    "canvas_spec": canvas,
                }))
            }
        }
        "sovereign.continual_plasticity" => {
            let tasks = args.get("num_tasks").and_then(|v| v.as_u64()).unwrap_or(8) as usize;
            joule_db_weights::continual_plasticity::run_continual_plasticity_suite(
                32, 8, tasks, 250, 12,
            )
            .ok()
            .map(|r| serde_json::json!(r))
        }
        "sovereign.temporal_graph_smoke" => joule_db_query::rel_rfm::run_relbench_suite()
            .ok()
            .map(|(churn, ltv)| serde_json::json!({ "synthetic_only": true, "user_churn": churn, "user_ltv": ltv })),
        "sovereign.pq_verifiable_attest" => {
            crate::pq_verifiable::execute_wave28_global_sota_suite()
                .ok()
                .map(|v| v["b25_post_quantum_verifiable_sovereign"].clone())
        }
        "sovereign.multilingual_span_smoke" => Some(serde_json::json!({
            "synthetic_only": true,
            "energy_evidence": "est_j",
            "report": joule_db_core::multilingual_global::run_global_mmlu_12script_suite()
        })),
        "amorphic.morph_rules_and_lens" => {
            let frags: Vec<joule_db_amorphic::unsilo::RawSiloFragment> = args
                .get("fragments")
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .unwrap_or_default();
            let morph_dsl = args.get("morph_dsl").and_then(|v| v.as_str());
            let lens_dsl = args.get("custom_lens_dsl").and_then(|v| v.as_str());
            if frags.is_empty() && morph_dsl.is_none() {
                Some(serde_json::json!({
                    "morph_benchmark_receipt": joule_db_amorphic::morph_rules::run_programmable_morph_suite().ok()
                }))
            } else {
                let mut cont = joule_db_amorphic::unsilo::AmorphicSemanticContinuum::new();
                for f in &frags {
                    cont.ingest_fragment(f);
                }
                let rules = morph_dsl
                    .and_then(|d| {
                        joule_db_amorphic::morph_rules::MorphRuleEngine::parse_dsl(d).ok()
                    })
                    .unwrap_or_default();
                let (morphed, rep) = joule_db_amorphic::morph_rules::MorphRuleEngine::apply_rules(
                    &cont.atoms,
                    &rules,
                );
                let disp: Vec<_> = morphed
                    .iter()
                    .map(crate::pq_verifiable::bridge_atom_to_display)
                    .collect();
                let compiled_lens = lens_dsl
                    .and_then(|ld| {
                        joule_db_viz::custom_lens::CustomLensCompiler::parse_dsl(ld).ok()
                    })
                    .map(|spec| {
                        joule_db_viz::custom_lens::CustomLensCompiler::compile(&disp, &spec)
                    });
                Some(serde_json::json!({
                    "morph_report": rep,
                    "custom_lens": compiled_lens,
                }))
            }
        }
        "amorphic.stream_corpus_scale" => {
            let target_bytes = args
                .get("target_bytes")
                .and_then(|v| v.as_u64())
                .unwrap_or(2_500_000);
            let n_ent = args
                .get("num_unique_entities")
                .and_then(|v| v.as_u64())
                .unwrap_or(64) as usize;
            let scratch =
                std::env::temp_dir().join(format!("jouledb_mcp_stream_{}", std::process::id()));
            let rec =
                joule_db_amorphic::streaming_continuum::generate_and_stream_heterogeneous_corpus(
                    &scratch,
                    target_bytes,
                    n_ent,
                    &[],
                )
                .ok();
            let _ = std::fs::remove_dir_all(&scratch);
            Some(serde_json::json!({ "streaming_receipt": rec }))
        }
        "bridge.entity_merge_smoke" => {
            Some(crate::universal_bridge::run_universal_bridge_certification())
        }
        "trust.security_controls_self_test" => {
            crate::trust_compliance::execute_full_trust_and_compliance_suite()
                .ok()
                .map(|v| serde_json::json!(v))
        }
        "trust.sbom_cyclonedx" => {
            Some(crate::trust_compliance::generate_cyclonedx_sbom_and_aibom())
        }
        "migrate.shadow_cutover" => {
            Some(crate::live_migration::run_all_ecosystems_migration_certification())
        }
        "core.tlv_and_pitr_smoke" => {
            joule_db_core::v1_stability_and_pitr::certify_v1_abi_stability_and_pitr()
                .ok()
                .map(|r| serde_json::json!(r))
        }
        "query.window_cube_aqe_smoke" => Some(serde_json::json!(
            joule_db_query::sql2023_powerhouse::run_sql2023_powerhouse_certification()
        )),
        "cluster.in_memory_partition_sim" => Some(serde_json::json!(
            crate::distributed_jepsen_consensus::run_geo_raft_jepsen_certification()
        )),
        "deploy.iac_blueprint" => {
            let tier = args.get("tier").and_then(|v| v.as_u64()).unwrap_or(5) as u8;
            Some(crate::distributed_jepsen_consensus::generate_iac_compliance_blueprint(tier))
        }
        "bench.subsystem_smoke" => {
            Some(crate::distributed_jepsen_consensus::run_v1_global_powerhouse_suite())
        }
        _ => None,
    }
}

pub fn all_sota_tool_definitions() -> Vec<McpToolDef> {
    let mut tools = all_tool_definitions();
    for (name, desc) in [
        (
            "db.branch_diff",
            "Compute 3-way structural file/KV/SQL diff vs parent",
        ),
        (
            "db.workflow_checkpoint",
            "Persist or idempotently replay a durable agentic workflow step checkpoint",
        ),
        (
            "db.workflow_resume",
            "Inspect completed durable workflow step checkpoints for crash-proof resume",
        ),
        (
            "ledger.create_account",
            "Create an exact 128-bit double-entry financial ledger account with optional overdraft floor",
        ),
        (
            "ledger.transfer",
            "Execute an atomic double-entry transfer with mandatory idempotency_key",
        ),
        (
            "ledger.transfer_batch",
            "Execute a high-throughput single-fdatasync batch of double-entry transfers (atomic or per-item clearing)",
        ),
        (
            "ledger.hold",
            "Place a two-phase pending authorization hold reserving funds atomically",
        ),
        (
            "ledger.post_hold",
            "Capture (full or partial) a pending financial hold with idempotency_key",
        ),
        (
            "ledger.void_hold",
            "Void a pending financial hold and release reserved balance",
        ),
        (
            "ledger.verify",
            "Verify the SHA-256 hash chain and global double-entry conservation across the ledger",
        ),
        (
            "db.agentfs_write",
            "Write a virtual file into a branch-isolated JouleAgentFS workspace",
        ),
        (
            "db.agentfs_read",
            "Read a virtual file from a branch-isolated JouleAgentFS workspace",
        ),
        (
            "db.agentfs_list",
            "List virtual files under a directory prefix on a JouleAgentFS branch",
        ),
        (
            "db.memory_inhibit",
            "Record explicit negative knowledge / inhibit superseded facts",
        ),
        (
            "db.explain_energy",
            "Return pre-execution CascadeTier and analytical energy estimate (est_j)",
        ),
        (
            "sql.dialect_repair",
            "Rewrite SQL dialect helpers (SAFE_DIVIDE, IFNULL), NOT IN (NULL) guards, and column typos",
        ),
        (
            "robotics.stl_trajectory_clamp",
            "Clamp 3D trajectory points against force, step-delta, and keep-out sphere constraints",
        ),
        (
            "db.synthetic_columnar_smoke",
            "Run synthetic in-memory ALP/FSST codec, skewed WCOJ, ASOF, and hybrid RRF smoke checks",
        ),
        (
            "amorphic.unsilo_morph",
            "Extract semantic atoms from JSON/CSV/Prose/Triples into 10,240-bit HDC vectors & visual lenses",
        ),
        (
            "sovereign.continual_plasticity",
            "Run synthetic small-matrix orthogonal continual update & CoW rollback smoke check",
        ),
        (
            "sovereign.temporal_graph_smoke",
            "Run synthetic temporal relational graph chronological-filter smoke check",
        ),
        (
            "sovereign.pq_verifiable_attest",
            "Issue & verify hybrid Ed25519 + NIST FIPS 204 ML-DSA-65 Merkle-rooted execution envelopes",
        ),
        (
            "sovereign.multilingual_span_smoke",
            "Run 12-script UTF-8 span tokenization & analytical (est_j) token-fertility smoke check",
        ),
        (
            "amorphic.morph_rules_and_lens",
            "Execute declarative MorphRule DSL unit harmonization, VSA role unbinding, and custom chart specs",
        ),
        (
            "amorphic.stream_corpus_scale",
            "Stream multi-format heterogeneous records (JSONL/CSV/XML/k=v/Prose/Triples) in bounded memory",
        ),
        (
            "bridge.entity_merge_smoke",
            "Run in-process 5-fragment entity merge and 4D vector lookup smoke check",
        ),
        (
            "trust.security_controls_self_test",
            "Run self-tests of implemented technical security controls (hash chain, WORM flag, DEK zeroization, Luhn redaction, MAC lattice; unaudited)",
        ),
        (
            "trust.sbom_cyclonedx",
            "Generate CycloneDX v1.6 JSON SBOM and loaded model manifest",
        ),
        (
            "migrate.shadow_cutover",
            "Run multi-format record import and multiset BLAKE3 reconciliation smoke check",
        ),
        (
            "core.tlv_and_pitr_smoke",
            "Run binary TLV/CRC-32 framing and WAL LSN/timestamp point-in-time recovery smoke check",
        ),
        (
            "query.window_cube_aqe_smoke",
            "Run SQL window frames, 3D CUBE, recursive CTE, and runtime AQE join-switch unit check",
        ),
        (
            "cluster.in_memory_partition_sim",
            "Run scripted 5-struct in-memory partition and HLC monotonicity unit simulation (not TCP Raft or Jepsen)",
        ),
        (
            "deploy.iac_blueprint",
            "Return starter Helm & Terraform configuration flags for control profiles 0..5 (unaudited)",
        ),
        (
            "bench.subsystem_smoke",
            "Run the 6 fast in-process deterministic subsystem smoke checks (v0.6.0)",
        ),
        (
            "ontology.register_object",
            "Register a governed OntologyObject mapped to a JouleDB backing SQL table",
        ),
        (
            "ontology.register_action",
            "Register a governed KineticAction with EARS preconditions & optional FinancialLedger hook",
        ),
        (
            "ontology.execute_action",
            "Execute a KineticAction on main or inside a pure-RAM CoW branch dry-run",
        ),
        (
            "ontology.domain_power",
            "Export dynamically scoped Kiro Power MCP toolset + steering bundle for a domain",
        ),
        (
            "sql.diagnose",
            "Run sub-millisecond OpenCode/LSP SQL syntax, catalog, blast-radius, and ontology diagnostics",
        ),
        (
            "router.rtk_compress",
            "Run deterministic RTK context token compression on noisy CLI/agent logs",
        ),
        (
            "router.rerank",
            "Rank candidate documents via Voyage AI / Cohere v2 compatible neural+lexical reranker",
        ),
        (
            "synapse.compose_super_adapter",
            "Compose orthogonal specialist Harness LoRA adapters via rank concatenation",
        ),
        (
            "world.fork",
            "Fork an atomic WorldCommit workspace unifying VFS + OCI + SQL + FinancialLedger + OpLog in <1ms",
        ),
        (
            "world.vfs_write",
            "Write a capability-checked, secret-scrubbed virtual POSIX file into a WorldCommit workspace",
        ),
        (
            "world.diff",
            "Compute unified multi-sorted 3-way diff across VFS files, SQL tables, Ledger, and KineticOutbox",
        ),
        (
            "world.merge",
            "Execute 4-sort algebraic MERGE WORLD (VFS region + SQL cell-level + commutative Ledger + Outbox release)",
        ),
        (
            "world.undo",
            "Non-destructively revert the last VFS or KineticOutbox operation on a WorldCommit workspace (jj undo)",
        ),
        (
            "world.mount_nfs",
            "Start zero-daemon loopback RFC 1813 NFSv3 + MOUNTv3 server exposing in-RAM WorldCommit workspaces to POSIX tools",
        ),
        (
            "world.exec",
            "Execute an unmodified POSIX binary or WASI module over a WorldCommit CoW VFS overlay with zero ambient authority",
        ),
        (
            "world.webdav_info",
            "List active NFSv3, RFC 4918 WebDAV (/dav/worlds/*), and WORLD EXEC mount endpoints across WorldCommit workspaces",
        ),
        (
            "world.snapshot",
            "Capture a content-addressed BLAKE3 Wasm linear-memory + globals + WorldCommit agent snapshot in <0.2ms",
        ),
        (
            "world.resume_snapshot",
            "Resume a content-addressed Wasm agent snapshot on its original or forked WorldCommit branch in <0.2ms",
        ),
        (
            "world.diff_snapshots",
            "Compute an O(changed_4k_chunks) structural diff across two Wasm snapshots (linear-memory pages, globals, VFS/commit lineage)",
        ),
        (
            "world.verify_snapshot",
            "Cryptographically verify BLAKE3 4 KiB chunk integrity and optional dual-branch deterministic replay equivalence of a Wasm snapshot",
        ),
        (
            "world.fanout_snapshot",
            "Speculatively fan out a content-addressed Wasm snapshot across K isolated CoW child worlds in parallel and optionally 4-sort merge winners",
        ),
        (
            "world.prune_snapshots",
            "Reclaim older content-addressed Wasm 4 KiB snapshot pages while retaining the newest K snapshots per world",
        ),
        (
            "world.tournament_snapshot",
            "Run a K-branch CoW Wasm snapshot counterfactual tournament, score each branch via SQL, compute the (score, energy_uj) Pareto frontier, and optionally 4-sort merge the winner",
        ),
        (
            "world.list_tournaments",
            "List immutable BLAKE3-attested counterfactual WorldCommit snapshot tournament receipts (sys_world_tournaments)",
        ),
        (
            "scholar.ingest_seam",
            "Ingest Scholar /api/ask JSON, Podcasting 2.0 RSS XML, WebVTT speaker captions, or Bilibili subtitle JSON into JouleDB's content-addressed deformable attractor store",
        ),
        (
            "scholar.distinguish",
            "Resolve multi-axis content-native spoken/media distinctions with non-arbiter contradiction dipoles and emit a Merkle-chained PricePerDistinctionReceipt (sys_distinction_receipts)",
        ),
        (
            "scholar.list_receipts",
            "List Merkle-chained PricePerDistinctionReceipt records and COSE_Sign1 envelopes showing joules vs states distinguished (sys_distinction_receipts)",
        ),
        (
            "scholar.verify_receipt",
            "Verify an RFC 9052 COSE_Sign1 (Ed25519, scholar-jouledb-ppd/1) PricePerDistinctionReceipt envelope and enforce non_arbiter = true",
        ),
        (
            "scholar.ingest_tv_seam",
            "Ingest OpenIE Research TV (155 plain-language films, 9:16/16:9 cuts, WCAG 2.2 AA, EU AI Act Art. 50 synthetic speech, Audio Description, Braille HTML, Easy Read) into main or a WorldCommit branch",
        ),
        (
            "scholar.checkpoint_status",
            "Atomically checkpoint (JMS1 + BLAKE3) or inspect mitotic sub-basin, accessibility, and 5th-sort WorldCommit status of the Scholar × JouleDB Morphic store (sys_morphic_status)",
        ),
        (
            "world.put_chunked_blob",
            "Ingest FastCDC (32/64/256 KiB) or canonical Fixed-chunk binary & zero-Hole sparse blobs into WorldCommit CAS or read sparse O(log N) byte ranges (sys_world_fragments)",
        ),
        (
            "world.lock_asset",
            "Acquire, release, or list causal SuccessorLocks and named LockScopes (ChainLatest linear lineage per LEP 2026-06-19) on unmergeable binary assets (sys_world_locks)",
        ),
        (
            "world.obliterate",
            "Execute crash-safe two-phase GDPR / leaked-secret fragment OBLITERATE (Present -> PayloadObliterating -> PayloadObliterated) with active-world impact analysis",
        ),
        (
            "world.compose_tree",
            "Configure committed cross-world WorldLinks (auto_follow), ephemeral machine-local WorldLayers, or view-independent sparse .lore/view glob projections (sys_world_links, sys_world_layers)",
        ),
        (
            "world.partition_fork",
            "Execute O(1) snapshot-isolated Copy-on-Read 16-byte multi-tenant Partition forks (knows-the-hash safe) or JLFP\\x01 fragment packfile checkpoints",
        ),
        (
            "world.ingest_lore_seam",
            "Ingest EpicGames/lore-shaped revision/fragment/scope/view seam packets into a WorldCommit branch or replay recorded access-trace prefetches",
        ),
        (
            "world.index_binary_media",
            "Zero-tag index all 13 binary software/media/CAD/AI/DB formats (.wav, .ppm, .bmp, .png, .glb, .obj, .stl, .step, .safetensors, .gguf, .mp4, .pdf, .sqlite) in a WorldCommit branch into sys_world_media_spans and ScholarMorphicRuntime with seekable WebDAV HTTP 206 citations",
        ),
        (
            "world.list_media_spans",
            "List indexed sub-chunk binary media, 3D/CAD geometry, GGUF/safetensors tensors, MP4 boxes, PDF pages, and SQLite B-tree rootpage spans with seekable HTTP 206 citation URIs (sys_world_media_spans)",
        ),
        (
            "scholar.ingest_batch_fast",
            "Batch-ingest MorphicClaimInput states into main or a WorldCommit branch via the 100% bit-exact Vertical Bit-Sliced Ripple-Carry VSA + Rayon multi-core pipeline",
        ),
    ] {
        tools.push(plain_tool(
            name,
            desc,
            serde_json::json!({ "type": "object", "properties": {} }),
        ));
    }
    tools.push(plain_tool(
        "world.inspect_binary_header",
        "Zero-ETL sparse magic/header/span inspector for any file in a WorldCommit branch across 67 formats (.mkv/.webm, .avif/.heic, .icc/.icm, .vmdk/.vhdx, .sqfs/.snap, .sst/.ldb, .blosc/.b2nd, .cbor/.msgpack, .psd/.psb, .ttf/.otf/.woff2, .mp3, .7z/.xz, .qcow2, .dwg, .bson, .deb/.rpm, .onnx, .fbx, .blend, .orc, .zst/.zstd, .ogg/.opus/.oga, .webp, .class/.dex, .mcap, .las, .ply 3DGS, .ktx2, .usdc OpenUSD, .bam, .bcf, .vcd, .macho/.dylib/.bundle, .exe/.dll/.sys, .h5/.hdf5/.nc4, .nc/.cdf, .pcap/.pcapng, .exr, .avro, .mid/.midi, .gguf, .safetensors, .npy, .fits, .nii, .dcm, .gds/.gds2, .parquet, .arrow, .stl, .step, .glb, .obj, .mp4, .wav, .flac, .png, .jpg/.jpeg, .tiff, .bmp, .ppm, .pdf, .sqlite, .wasm, .elf, .zip/.whl/.jar/.apk/.mcpb/.usdz/.epub/.docx, .tar), reading only header/footer chunks without full reassembly",
        serde_json::json!({
            "type": "object",
            "required": ["path"],
            "properties": {
                "world": { "type": "string", "description": "WorldCommit branch name (default 'main')" },
                "path": { "type": "string", "description": "Virtual file path inside the world (e.g. '/models/llama.gguf')" }
            }
        }),
    ));
    tools.push(plain_tool(
        "world.list_binary_formats",
        "List all 43 zero-tag binary formats natively indexed by BinaryMediaCAS (magic signatures, extensions, and domains covering MCAP robotics, LAS LiDAR, PLY 3D Gaussian Splatting, KTX2 GPU textures, OpenUSD Crate .usdc, BAM/BCF genomics, IEEE 1364 VCD RTL waveforms, Mach-O/PE/ELF/WASM executables, HDF5/NetCDF/NumPy/FITS/NIfTI/DICOM science & medical, PCAP/PCAPNG network traces, OpenEXR/JPEG/GeoTIFF/MIDI/FLAC/WAV/MP4 media, Avro/Parquet/Arrow columnar, GDSII VLSI EDA, CAD/3D, ML weights, PDF, SQLite, ZIP/USDZ/MCPB, and POSIX TAR OCI/WebDataset shards)",
        serde_json::json!({ "type": "object", "properties": {} }),
    ));
    tools.push(plain_tool(
        "world.inspect_package_spans",
        "Sparse archive, bytecode, and columnar span inspector for .zip/.whl/.jar/.apk/.mcpb/.usdz/.epub/.docx Central Directories, .wasm LEB128 sections, .parquet/.arrow footers, and .elf headers with seekable WebDAV HTTP 206 byte-range URIs",
        serde_json::json!({
            "type": "object",
            "required": ["path"],
            "properties": {
                "world": { "type": "string", "description": "WorldCommit branch name (default 'main')" },
                "path": { "type": "string", "description": "Virtual package/archive/module path inside the world" },
                "max_spans": { "type": "integer", "description": "Optional cap on returned sub-file spans (default 64)" }
            }
        }),
    ));
    tools.push(plain_tool(
        "world.stat_directory_tree",
        "O(log N + K) lexicographic FlatDirIndex prefix directory summary (immediate child files/dirs, logical bytes, fragment refs, sparse hole bytes) for cold workspace/mount stat() and sys_world_dir_stats inspection",
        serde_json::json!({
            "type": "object",
            "properties": {
                "world": { "type": "string", "description": "WorldCommit branch name (default 'main')" },
                "prefix": { "type": "string", "description": "Directory prefix path (default '/')" }
            }
        }),
    ));
    tools.push(plain_tool(
        "graph.personalized_pagerank",
        "Execute NeurIPS/ICML HippoRAG Personalized PageRank (GRAPH_PPR) over any SQL edge table (src, dst [, weight]) from a seed entity for multi-hop associative memory retrieval",
        serde_json::json!({
            "type": "object",
            "required": ["table", "seed"],
            "properties": {
                "table": { "type": "string", "description": "SQL edge table with (src, dst [, weight]) columns" },
                "seed": { "type": "string", "description": "Seed entity node identifier" },
                "alpha": { "type": "number", "description": "Damping factor in (0, 1) (default 0.85)" },
                "top_k": { "type": "integer", "description": "Maximum ranked entities to return (default 16)" }
            }
        }),
    ));
    tools.push(plain_tool(
        "vector.acorn_filtered_search",
        "Execute SIGMOD 2024 ACORN-2 predicate-agnostic 2-hop filtered ANN vector search (SELECT * FROM table WHERE ... ORDER BY column <=> query LIMIT k) preserving high recall under selective SQL predicates",
        serde_json::json!({
            "type": "object",
            "required": ["table", "query"],
            "properties": {
                "table": { "type": "string", "description": "SQL table containing the indexed vector column" },
                "column": { "type": "string", "description": "Vector column name (default 'embedding')" },
                "query": { "type": "array", "description": "Query embedding vector", "items": { "type": "number" } },
                "where_clause": { "type": "string", "description": "Optional SQL WHERE predicate pushed into ACORN-2 2-hop graph traversal" },
                "k": { "type": "integer", "description": "Number of nearest neighbors to return (default 10)" }
            }
        }),
    ));
    tools.push(plain_tool(
        "vector.extended_rabitq_search",
        "Execute SIGMOD 2025 Extended RaBitQ multi-bit (1/2/4/8-bit) FWHT lattice-quantized vector search with optional on-the-fly CREATE INDEX ... USING extended_rabitq WITH (bits = B) creation",
        serde_json::json!({
            "type": "object",
            "required": ["table", "query"],
            "properties": {
                "table": { "type": "string", "description": "SQL table containing the vector column" },
                "column": { "type": "string", "description": "Vector column name (default 'embedding')" },
                "query": { "type": "array", "description": "Query embedding vector", "items": { "type": "number" } },
                "bits": { "type": "integer", "description": "Extended RaBitQ bit-width per dimension: 1, 2, 4, or 8 (default 4)" },
                "ensure_index": { "type": "boolean", "description": "Ensure an extended_rabitq index exists before querying (default false)" },
                "where_clause": { "type": "string", "description": "Optional SQL WHERE filter" },
                "k": { "type": "integer", "description": "Number of nearest neighbors to return (default 10)" }
            }
        }),
    ));
    tools.push(plain_tool(
        "semantic.lotus_cascade",
        "Execute VLDB 2025 LOTUS calibrated two-threshold (tau_low, tau_high) semantic confidence cascade via SEM_CASCADE(table, column, query, tau_low, tau_high, top_k) or inline candidate pairs, reporting tier decisions and oracle calls saved",
        serde_json::json!({
            "type": "object",
            "required": ["query"],
            "properties": {
                "table": { "type": "string", "description": "SQL table name (optional when `candidates` array is supplied)" },
                "column": { "type": "string", "description": "Text column name (default 'body')" },
                "candidates": { "type": "array", "description": "Optional inline [{id, text}] candidate documents", "items": { "type": "object" } },
                "query": { "type": "string", "description": "Natural-language semantic hypothesis or search query" },
                "tau_low": { "type": "number", "description": "Lower proxy threshold below which candidates are pruned at Tier 0 (default 0.18)" },
                "tau_high": { "type": "number", "description": "Upper proxy threshold above which candidates are accepted at Tier 0 without Tier 2 oracle (default 0.68)" },
                "top_k": { "type": "integer", "description": "Maximum ranked matches to return (default 16)" }
            }
        }),
    ));
    tools.push(plain_tool(
        "morphic.distinguish_claims",
        "Ingest and distinguish claims in MorphicClaimStore across 5 orthogonal VSA axes (Semantic, Time, Frequency, Spatial, Stance), returning distinguished states, non-arbiter contradictions_surfaced, retracted_count, basin_id, and MorphicFootprint",
        serde_json::json!({
            "type": "object",
            "properties": {
                "query": { "type": "string", "description": "Semantic query text" },
                "top_k": { "type": "integer", "description": "Maximum distinguished states to return (default 8)" },
                "claims": { "type": "array", "description": "Optional claim atoms to ingest before querying", "items": { "type": "object" } },
                "media_url": { "type": "string", "description": "Optional media URL for Time-axis binding" },
                "time_window_ms": { "type": "array", "description": "Optional [t_start_ms, t_end_ms] probe window", "items": { "type": "integer" } },
                "frequency_band_hz": { "type": "array", "description": "Optional [low_hz, high_hz] spectral probe", "items": { "type": "integer" } },
                "saliency_hint": { "type": "number", "description": "Optional structural/PBP saliency hint in [0, 1]" },
                "spatial": { "type": "object", "description": "Optional SpatialLocator (page/region, bbox2d, or 3D mm)" },
                "stance_polarity": { "type": "string", "description": "Optional stance probe (support|challenge|observation|synthesis|question)" },
                "speaker": { "type": "string", "description": "Optional speaker filter for Stance-axis probe" },
                "bilibili_seam": { "type": "object", "description": "Optional Bilibili PBP + XML danmaku packet" },
                "podcast_seam": { "type": "object", "description": "Optional Podcasting 2.0 / WAI-1 transcript packet" }
            }
        }),
    ));
    tools.push(plain_tool(
        "ledger.verify_ppd_receipt",
        "Verify a scholar-jouledb-ppd/1 COSE_Sign1 hex envelope against an Ed25519 verifying_key_hex, returning the verified PricePerDistinctionReceipt, kid, orthogonal joules (measured_j, reported_j, est_j, unmetered), and Signed Provenance · Self-Checked",
        serde_json::json!({
            "type": "object",
            "required": ["cose_sign1_hex", "verifying_key_hex"],
            "properties": {
                "cose_sign1_hex": { "type": "string", "description": "Hex-encoded RFC 9052 COSE_Sign1 Tag 18 envelope" },
                "verifying_key_hex": { "type": "string", "description": "32-byte Ed25519 public verifying key in hex" }
            }
        }),
    ));
    tools.push(plain_tool(
        "query.free_join_exec",
        "Execute SIGMOD 2023 Free Join with Column-Oriented Lazy Tries (COLT) over cyclic and hybrid cyclic+acyclic hypergraphs (triangles, 4-cycles C4, diamonds, 4-cliques K4) via live SQL tables or inline integer relations, preserving exact SQL bag multiplicities",
        serde_json::json!({
            "type": "object",
            "required": ["spec"],
            "properties": {
                "spec": { "type": "string", "description": "Datalog-style hypergraph spec, e.g. 'edges(x,y); edges(y,z); edges(z,w); edges(w,x)'" },
                "relations": { "type": "array", "description": "Optional inline [{name, arity, rows}] relations (otherwise loads live SQL tables)", "items": { "type": "object" } },
                "output_vars": { "type": "array", "description": "Optional projected variable names", "items": { "type": "string" } },
                "max_rows": { "type": "integer", "description": "Maximum rows to materialize (0 for exact bag COUNT(*), default 1000)" }
            }
        }),
    ));
    tools.push(plain_tool(
        "semantic.palimpzest_plan",
        "Execute CIDR 2025 Palimpzest / Abacus 3D Pareto semantic query planner & executor (Quality, Energy uJ, Latency ms) across physical lexical/RaBitQ-2b/RaBitQ-4b/LOTUS/Tier-2-Oracle pipelines with rank-metric predicate ordering",
        serde_json::json!({
            "type": "object",
            "properties": {
                "table": { "type": "string", "description": "SQL table name (optional when `candidates` array is provided)" },
                "column": { "type": "string", "description": "Text column name (default 'body')" },
                "candidates": { "type": "array", "description": "Optional inline [{id, text}] candidate documents", "items": { "type": "object" } },
                "query": { "type": "string", "description": "Declarative semantic filter pipeline, e.g. 'telemetry @ 0.25 && battery fault @ 0.35'" },
                "predicates": { "type": "array", "description": "Optional structured [{criterion, threshold}] predicates", "items": { "type": "object" } },
                "min_quality": { "type": "number", "description": "Minimum expected recall/quality constraint in [0, 1] (default 0.90)" },
                "max_energy_uj": { "type": "number", "description": "Optional maximum expected microjoule ceiling" },
                "max_latency_ms": { "type": "number", "description": "Optional maximum expected latency ceiling in ms" },
                "policy": { "type": "string", "description": "Pareto selection policy: min_energy | max_quality | min_latency | balanced_pareto" },
                "top_k": { "type": "integer", "description": "Maximum ranked matches to return (default 25)" }
            }
        }),
    ));
    tools.push(plain_tool(
        "world.inspect_eda_science_header",
        "Sparse zero-tag structural inspector for scientific, medical, semiconductor EDA, native executable, climate/ocean, network forensics, VFX HDR, streaming container, and OCI/WebDataset tar shards (.macho, .exe/.dll, .h5/.hdf5, .nc, .pcap/.pcapng, .exr, .avro, .mid, .npy, .fits, .nii, .dcm, .gds/.gds2, .jpg/.jpeg, .tar, plus all 35 BinaryMediaCAS formats), returning physical/spatial metadata and seekable WebDAV HTTP 206 byte-range URIs",
        serde_json::json!({
            "type": "object",
            "required": ["path"],
            "properties": {
                "world": { "type": "string", "description": "WorldCommit branch name (default 'main')" },
                "path": { "type": "string", "description": "Virtual file path inside the world (e.g. '/eda/chip_top.gds' or '/neuro/brain.nii')" }
            }
        }),
    ));
    tools.push(plain_tool(
        "db.oltp_combiner_stats",
        "Snapshot live Hendler et al. (SPAA 2010) Flat-Combining MVCC + WAL + Amorphic OLTP commit-wave telemetry (waves_executed, txns_submitted, txns_committed, txns_coalesced_followers, max_wave_size, avg_wave_size, lock_acquisitions_saved)",
        serde_json::json!({ "type": "object", "properties": {} }),
    ));
    tools.push(plain_tool(
        "vector.acorn_rabitq_upsert",
        "Build or dynamically upsert vectors, metadata attributes, and optional proximity edges into a named Fused ACORN-RaBitQ index (SIGMOD 2024 ACORN-gamma 2-hop predicate graph + SIGMOD 2025 Extended RaBitQ 1/2/4/8-bit FWHT lattice codes)",
        serde_json::json!({
            "type": "object",
            "required": ["index", "nodes"],
            "properties": {
                "index": { "type": "string", "description": "Named ACORN-RaBitQ index handle" },
                "dim": { "type": "integer", "description": "Embedding dimensionality (auto-inferred from first vector when omitted)" },
                "ex_bits": { "type": "integer", "description": "Quantization bit-width per dimension: 1, 2, 4, or 8 (default 2)" },
                "max_degree": { "type": "integer", "description": "ACORN-gamma expanded proximity graph out-degree (default 24)" },
                "exact_rerank": { "type": "boolean", "description": "Whether to keep raw vectors for Stage-2 exact top-k rescoring (default true)" },
                "nodes": { "type": "array", "description": "Array of {id, vector, attributes, neighbors?}", "items": { "type": "object" } }
            }
        }),
    ));
    tools.push(plain_tool(
        "vector.acorn_rabitq_search",
        "Execute predicate-filtered 2-hop ACORN-gamma greedy beam search over 1/2/4/8-bit Extended RaBitQ quantized codes with zero distance evaluations on filtered-out bridge nodes",
        serde_json::json!({
            "type": "object",
            "required": ["index", "query"],
            "properties": {
                "index": { "type": "string", "description": "Named ACORN-RaBitQ index handle" },
                "query": { "type": "array", "description": "Query embedding float vector", "items": { "type": "number" } },
                "filter": { "type": "string", "description": "Compact filter spec, e.g. 'tenant=acme;tier=prod,staging;score=0.5..1.0'" },
                "predicates": { "type": "array", "description": "Optional structured AttributePredicate array", "items": { "type": "object" } },
                "top_k": { "type": "integer", "description": "Maximum nearest neighbors to return (default 10)" },
                "ef_search": { "type": "integer", "description": "Beam width (default max(6 * top_k, 32))" }
            }
        }),
    ));
    tools.push(plain_tool(
        "graph.ppr_incremental_init",
        "Initialize a stateful Zhang et al. (SIGMOD 2016) / Bahmani et al. (VLDB) Signed Forward-Push (estimate, residual) Personalized PageRank session with exact stationary verification",
        serde_json::json!({
            "type": "object",
            "required": ["session"],
            "properties": {
                "session": { "type": "string", "description": "Stateful Incremental PPR session name" },
                "nodes": { "type": "array", "description": "Optional node IDs", "items": { "type": "integer" } },
                "edges": { "type": "array", "description": "Directed [src, dst] edges", "items": { "type": "array" } },
                "seed_weights": { "type": "object", "description": "Seed node ID -> positive teleportation weight map" },
                "damping": { "type": "number", "description": "Teleportation damping factor alpha in [0.05, 0.99] (default 0.85)" },
                "epsilon": { "type": "number", "description": "Degree-normalized Forward-Push residual threshold (default 1e-7)" },
                "top_k": { "type": "integer", "description": "Top-k nodes to return immediately (default 10)" }
            }
        }),
    ));
    tools.push(plain_tool(
        "graph.ppr_incremental_delta",
        "Apply dynamic streaming edge insertions and deletions to an Incremental PPR session in O(|Delta|) local Forward-Push steps without full-graph Power Iteration recomputation",
        serde_json::json!({
            "type": "object",
            "required": ["session"],
            "properties": {
                "session": { "type": "string", "description": "Stateful Incremental PPR session name" },
                "added_edges": { "type": "array", "description": "Directed [src, dst] edges to insert", "items": { "type": "array" } },
                "removed_edges": { "type": "array", "description": "Directed [src, dst] edges to delete", "items": { "type": "array" } },
                "top_k": { "type": "integer", "description": "Top-k updated nodes to return (default 10)" }
            }
        }),
    ));
    tools.push(plain_tool(
        "sql.reg_vm_eval",
        "Compile and evaluate multi-projection numeric arithmetic expressions via JouleDB's Umbra/Velox-style 512-lane L1 SSA Register Expression VM with Common Subexpression Elimination (CSE) and fused MulOneMinus/MulOnePlus SIMD peepholes",
        serde_json::json!({
            "type": "object",
            "required": ["expressions"],
            "properties": {
                "expressions": { "type": "string", "description": "Semicolon-separated '[alias=]infix_expr;...' outputs (e.g. 'disc=price*(1-disc);charge=price*(1-disc)*(1+tax)')" },
                "filters": { "type": "string", "description": "Optional filter spec ('col:lo..hi' or 'col<=val;...')" },
                "table": { "type": "string", "description": "Optional SQL table name to scan" },
                "columns": { "type": "object", "description": "Optional inline column_name -> [f64] arrays" }
            }
        }),
    ));
    tools.push(plain_tool(
        "dbsp.join_delta_init",
        "Initialize a Budiu et al. (VLDB 2023 Best Paper) bilinear indexed Z-set join + GROUP BY incremental view maintenance session (Delta(A join B) = DeltaA join B + A join DeltaB + DeltaA join DeltaB)",
        serde_json::json!({
            "type": "object",
            "required": ["session"],
            "properties": {
                "session": { "type": "string", "description": "Stateful DBSP join IVM session name" },
                "measure_op": { "type": "string", "description": "Measure combination mode: 'product' (default), 'sum', 'left', or 'right'" },
                "use_right_group_key": { "type": "boolean", "description": "Group by right-side tuple group_key (default true)" },
                "initial_left": { "type": "array", "description": "Initial Z-set tuples for left relation A", "items": { "type": "object" } },
                "initial_right": { "type": "array", "description": "Initial Z-set tuples for right relation B", "items": { "type": "object" } },
                "verify_exact": { "type": "boolean", "description": "Verify 0.0 error against full join recomputation (default true)" }
            }
        }),
    ));
    tools.push(plain_tool(
        "dbsp.join_delta_apply",
        "Apply signed Z-set insertion (+w) and retraction (-w) tuple deltas to an active bilinear DBSP join session in O(|Delta|) work without rescanning untouched keys",
        serde_json::json!({
            "type": "object",
            "required": ["session"],
            "properties": {
                "session": { "type": "string", "description": "Stateful DBSP join IVM session name" },
                "delta_left": { "type": "array", "description": "Signed Z-set deltas for left relation A", "items": { "type": "object" } },
                "delta_right": { "type": "array", "description": "Signed Z-set deltas for right relation B", "items": { "type": "object" } },
                "verify_exact": { "type": "boolean", "description": "Verify 0.0 error against full join recomputation (default true)" }
            }
        }),
    ));
    tools.push(plain_tool(
        "semantic.abacus_calibrate",
        "Calibrate and route declarative AI / semantic SQL physical operator arms via CIDR 2025 Palimpzest / Abacus Welford empirical-variance UCB1-Tuned multi-armed bandit optimization",
        serde_json::json!({
            "type": "object",
            "required": ["session"],
            "properties": {
                "session": { "type": "string", "description": "Stateful Abacus bandit calibrator session name" },
                "exploration_c": { "type": "number", "description": "UCB1-Tuned exploration multiplier c (default 0.8)" },
                "arms": { "type": "array", "description": "Candidate physical operator arms ({arm_id, model_tier, est_cost_usd, est_latency_ms, est_joules, prior_quality})", "items": { "type": "object" } },
                "observations": { "type": "array", "description": "Runtime quality/joule/latency observations ({arm_id, quality, joules, latency_ms})", "items": { "type": "object" } },
                "min_quality": { "type": "number", "description": "Target minimum quality threshold in [0.0, 1.0] (default 0.85)" },
                "max_joules": { "type": "number", "description": "Optional per-invocation Joule ceiling" },
                "max_cost_usd": { "type": "number", "description": "Optional per-invocation USD cost ceiling" }
            }
        }),
    ));
    tools.push(plain_tool(
        "dbsp.join_sync_tables",
        "Automatically diff live SQL base tables (INSERT / in-place UPDATE / DELETE) into signed Z-set deltas and advance a VLDB 2023 DBSP bilinear join + GROUP BY incremental view with verified 0.0 drift",
        serde_json::json!({
            "type": "object",
            "required": [
                "session",
                "left_table", "left_id_col", "left_join_col", "left_group_col", "left_measure_col",
                "right_table", "right_id_col", "right_join_col", "right_group_col", "right_measure_col"
            ],
            "properties": {
                "session": { "type": "string", "description": "Stateful DBSP join IVM session name" },
                "left_table": { "type": "string", "description": "Left SQL base table name" },
                "left_id_col": { "type": "string", "description": "Primary/row ID column on left table" },
                "left_join_col": { "type": "string", "description": "Join key column on left table" },
                "left_group_col": { "type": "string", "description": "Group key column on left table" },
                "left_measure_col": { "type": "string", "description": "Numeric measure column on left table" },
                "right_table": { "type": "string", "description": "Right SQL base table name" },
                "right_id_col": { "type": "string", "description": "Primary/row ID column on right table" },
                "right_join_col": { "type": "string", "description": "Join key column on right table" },
                "right_group_col": { "type": "string", "description": "Group key column on right table" },
                "right_measure_col": { "type": "string", "description": "Numeric measure column on right table" },
                "measure_op": { "type": "string", "description": "Measure combination mode: product (default), sum, left_only, right_only" },
                "use_right_group_key": { "type": "boolean", "description": "Group by right relation's group_key (default true)" },
                "verify_exact": { "type": "boolean", "description": "Verify 0.0 drift vs full recomputation (default true)" }
            }
        }),
    ));
    tools.push(plain_tool(
        "index.roaring_upsert",
        "Build or update a named SPE 2018 3-container hybrid RoaringBitmap32 (Array <= 4096, 65536-bit Bitmap, and RLE Runs) from integer IDs, [start,end] ranges, or range spec strings",
        serde_json::json!({
            "type": "object",
            "required": ["name"],
            "properties": {
                "name": { "type": "string", "description": "Bitmap index name" },
                "ids": { "type": "array", "description": "Array of u32 row/entity IDs", "items": { "type": "integer" } },
                "ranges": { "type": "array", "description": "Inclusive [start, end] u32 ranges", "items": { "type": "array" } },
                "spec": { "type": "string", "description": "Compact range/id spec such as '1..50000, 90000'" },
                "replace": { "type": "boolean", "description": "Replace existing bitmap if true (default false)" }
            }
        }),
    ));
    tools.push(plain_tool(
        "index.roaring_intersect",
        "Execute multi-bitmap AND / OR / AND NOT set algebra, POPCNT cardinality, and Jaccard similarity over named 3-container RoaringBitmap32 indexes",
        serde_json::json!({
            "type": "object",
            "required": ["bitmaps"],
            "properties": {
                "bitmaps": { "type": "array", "description": "Named positive RoaringBitmap32 operands", "items": { "type": "string" } },
                "exclude_bitmaps": { "type": "array", "description": "Optional named bitmaps to subtract via AND NOT", "items": { "type": "string" } },
                "op": { "type": "string", "description": "Set operation: 'and' (default) or 'or'" },
                "sample_limit": { "type": "integer", "description": "Max matching u32 IDs returned in sample_ids (default 32)" }
            }
        }),
    ));
    tools.push(plain_tool(
        "world.inspect_dcc_ml_spans",
        "Inspect zero-ETL binary headers and seekable sub-chunk byte spans for 3D DCC, ML inference, lakehouse, audio, raster, and bytecode formats (.onnx, .fbx, .blend, .orc, .zst, .ogg/.opus, .webp, .class/.dex) across all 67 supported Binary CAS formats",
        serde_json::json!({
            "type": "object",
            "required": ["path"],
            "properties": {
                "world": { "type": "string", "description": "World branch name (default 'main')" },
                "path": { "type": "string", "description": "Virtual file path inside WorldCommit CAS" }
            }
        }),
    ));
    tools.push(plain_tool(
        "index.range_filter_build",
        "Build a SIGMOD 2024 Grafite / SuRF-class block-contracted Elias-Fano SuccinctRangeFilter (~10.5-13.3 bits/key, 0 false negatives) from i64 keys, compact range specs, or a live SQL table + column",
        serde_json::json!({
            "type": "object",
            "required": ["name"],
            "properties": {
                "name": { "type": "string", "description": "SuccinctRangeFilter index name" },
                "keys": { "type": "array", "description": "Optional explicit i64 keys", "items": { "type": "integer" } },
                "spec": { "type": "string", "description": "Optional compact range/key spec such as '100..500:5, 10000'" },
                "table": { "type": "string", "description": "Optional SQL base table name for direct column indexing" },
                "column": { "type": "string", "description": "Optional SQL integer column name when `table` is provided" },
                "partition_rows": { "type": "integer", "description": "Row-group partition size (0 = single global filter; default 1024 for table columns)" },
                "resolution_bits": { "type": "integer", "description": "Gap resolution bits per key in [4, 16] (default 10)" }
            }
        }),
    ));
    tools.push(plain_tool(
        "index.range_filter_probe",
        "Probe a named SuccinctRangeFilter over closed interval [lo, hi] with 0 false negatives, returning surviving vs pruned partitions alongside Zone-Map [min, max] candidates",
        serde_json::json!({
            "type": "object",
            "required": ["name", "lo", "hi"],
            "properties": {
                "name": { "type": "string", "description": "Registered SuccinctRangeFilter index name" },
                "lo": { "type": "integer", "description": "Inclusive lower i64 bound" },
                "hi": { "type": "integer", "description": "Inclusive upper i64 bound" }
            }
        }),
    ));
    tools.push(plain_tool(
        "dbsp.cdc_watcher_stats",
        "Inspect zero-scan O(|Delta|) DBSP_JOIN_SYNC base-table CDC watcher watermarks, epochs, buffered ring counts, and total DML mutations recorded vs drained",
        serde_json::json!({
            "type": "object",
            "properties": {}
        }),
    ));
    tools.push(plain_tool(
        "world.inspect_creative_vm_pkg_spans",
        "Inspect zero-ETL binary headers and seekable sub-chunk byte spans for creative studio, typography, cloud VM disk, CAD, document, and OS package formats (.psd/.psb, .ttf/.otf/.woff2, .mp3, .7z/.xz, .qcow2, .dwg, .bson, .deb/.rpm) across all 67 supported Binary CAS formats",
        serde_json::json!({
            "type": "object",
            "required": ["path"],
            "properties": {
                "world": { "type": "string", "description": "World branch name (default 'main')" },
                "path": { "type": "string", "description": "Virtual file path inside WorldCommit CAS" }
            }
        }),
    ));
    tools.push(plain_tool(
        "index.fastlanes_encode",
        "Encode a SQL integer column or explicit i64 slice into SIGMOD 2023 FastLanes-1024 16-lane transposed sub-byte bit-planes (0..=64 bits/val with O(1) constant-block elision)",
        serde_json::json!({
            "type": "object",
            "required": ["handle"],
            "properties": {
                "handle": { "type": "string", "description": "Registered FastLanes-1024 column handle" },
                "values": { "type": "array", "description": "Optional explicit i64 array", "items": { "type": "integer" } },
                "table": { "type": "string", "description": "Optional SQL base table name" },
                "column": { "type": "string", "description": "Optional SQL integer column name when `table` is provided" }
            }
        }),
    ));
    tools.push(plain_tool(
        "index.fastlanes_scan",
        "Execute a fused WHERE val BETWEEN lo AND hi + exact i128 SUM scan over a FastLanes-1024 transposed integer column with O(1) disjoint-block skip and O(1) full-cover block SUM",
        serde_json::json!({
            "type": "object",
            "required": ["handle", "lo", "hi"],
            "properties": {
                "handle": { "type": "string", "description": "Registered FastLanes-1024 column handle" },
                "lo": { "type": "integer", "description": "Inclusive lower i64 bound" },
                "hi": { "type": "integer", "description": "Inclusive upper i64 bound" }
            }
        }),
    ));
    tools.push(plain_tool(
        "dbsp.multi_join_sync",
        "Synchronize a multi-way (2..=6 tables) telescoping zero-scan CDC DBSP Z-Set chain/star equi-join + GROUP BY IVM session (0.0 drift vs full multi-table SQL JOIN)",
        serde_json::json!({
            "type": "object",
            "required": ["session", "specs"],
            "properties": {
                "session": { "type": "string", "description": "Multi-way DBSP IVM session name" },
                "specs": {
                    "type": "array",
                    "description": "Ordered 2..=6 relation specs {table, id_col, in_join_col, out_join_col, group_col, measure_col}",
                    "items": { "type": "object" }
                },
                "group_table_idx": { "type": "integer", "description": "0-based relation index supplying GROUP BY key (default 0)" },
                "measure_op": { "type": "string", "description": "product | sum | left | right (default product)" },
                "verify_exact": { "type": "boolean", "description": "Verify exact 0.0 drift against full N-way join" }
            }
        }),
    ));
    tools.push(plain_tool(
        "world.inspect_ebml_sstable_vm_spans",
        "Inspect zero-ETL binary headers and seekable sub-chunk byte spans for Matroska/WebM EBML (.mkv/.webm), AVIF/HEIC HDR (.avif/.heic), ICC color profiles (.icc/.icm), VMware/Hyper-V VM disks (.vmdk/.vhdx), SquashFS rootfs (.sqfs/.snap), RocksDB/LevelDB SSTables (.sst/.ldb), Blosc/Zarr arrays (.blosc/.b2nd), and CBOR/MessagePack (.cbor/.msgpack) across all 75 Binary CAS formats",
        serde_json::json!({
            "type": "object",
            "required": ["path"],
            "properties": {
                "world": { "type": "string", "description": "World branch name (default 'main')" },
                "path": { "type": "string", "description": "Virtual file path inside WorldCommit CAS" }
            }
        }),
    ));
    tools.push(plain_tool(
        "index.pgm_build",
        "Build a VLDB 2020 Optimal Piecewise Geometric Model Learned Index (PGM-Index) via O(N) shrinking-cone convex-hull PLA segmentation over a SQL table column or explicit i64 keys",
        serde_json::json!({
            "type": "object",
            "required": ["name"],
            "properties": {
                "name": { "type": "string", "description": "Learned PGM-Index handle name" },
                "epsilon": { "type": "integer", "description": "Maximum rank prediction error bound epsilon >= 1 (default 64)" },
                "keys": {
                    "type": "array",
                    "description": "Explicit i64 keys when not building from a SQL table column",
                    "items": { "type": "integer" }
                },
                "table": { "type": "string", "description": "Optional source SQL table name" },
                "column": { "type": "string", "description": "Optional source integer column name" }
            }
        }),
    ));
    tools.push(plain_tool(
        "index.pgm_query",
        "Query a registered PGM-Index for exact O(log_epsilon U + log2 epsilon) range COUNT and exact i128 SUM over [lo, hi] with zero false positives or negatives",
        serde_json::json!({
            "type": "object",
            "required": ["name", "lo", "hi"],
            "properties": {
                "name": { "type": "string", "description": "Registered PGM-Index handle name" },
                "lo": { "type": "integer", "description": "Inclusive lower i64 bound" },
                "hi": { "type": "integer", "description": "Inclusive upper i64 bound" }
            }
        }),
    ));
    tools.push(plain_tool(
        "dbsp.multi_join_checkpoint",
        "Atomically save or cold-restore a multi-way (2..=6 tables) DBSP Z-Set IVM session using a durable JMJD\\x01 + SHA-256 + CRC-32 NVMe snapshot (0 SQL rows scanned on cold restart)",
        serde_json::json!({
            "type": "object",
            "required": ["session"],
            "properties": {
                "session": { "type": "string", "description": "Multi-way DBSP IVM session name" },
                "action": { "type": "string", "description": "save | restore (default 'save')" },
                "path": { "type": "string", "description": "Optional custom .jmjd checkpoint file path" }
            }
        }),
    ));
    tools.push(plain_tool(
        "world.inspect_gis_ml_vortex_spans",
        "Inspect zero-ETL binary headers, spatial MBR centroids, and seekable WebDAV HTTP 206 byte spans for Vector GIS (.shp/.fgb), Edge ML (.tflite), Vortex columnar (.vortex), LMDB/BoltDB CoW KV (.mdb/.bolt/.bbolt), Alembic/Draco 3D (.abc/.drc), JPEG XL/DjVu (.jxl/.djvu), AIFF/AVI (.aiff/.avi), and gzip/bzip2/lz4 (.gz/.bz2/.lz4) across all 83 Binary CAS formats",
        serde_json::json!({
            "type": "object",
            "properties": {
                "world": { "type": "string", "description": "World branch name (default 'main')" },
                "path": { "type": "string", "description": "Optional virtual file path inside WorldCommit CAS" },
                "path_prefix": { "type": "string", "description": "Optional directory prefix when scanning world files (default '/')" },
                "max_spans": { "type": "integer", "description": "Maximum spans/files to return (default 64)" }
            }
        }),
    ));
    tools.push(plain_tool(
        "index.dynamic_pgm_mutate",
        "Seed, stream-upsert, delete keys from, or compact a VLDB 2020 §4 DynamicPGM-Index (logarithmic LSM cascade of epsilon-optimal PGM-Index runs with signed Z-set prefix weights and DPG1 serialization)",
        serde_json::json!({
            "type": "object",
            "required": ["name"],
            "properties": {
                "name": { "type": "string", "description": "DynamicPGM-Index handle name" },
                "op": { "type": "string", "description": "seed | upsert | delete | compact (default 'upsert')" },
                "epsilon": { "type": "integer", "description": "PLA rank prediction error bound epsilon >= 1 (default 64)" },
                "pairs": {
                    "type": "array",
                    "description": "Array of [key_i64, value_f64] pairs for seed or upsert",
                    "items": { "type": "array" }
                },
                "keys": {
                    "type": "array",
                    "description": "Array of i64 keys (for seed, upsert with value=key, or delete)",
                    "items": { "type": "integer" }
                },
                "table": { "type": "string", "description": "Optional SQL table name for seed/upsert" },
                "key_column": { "type": "string", "description": "Optional SQL integer key column name" },
                "value_column": { "type": "string", "description": "Optional SQL numeric measure column name" }
            }
        }),
    ));
    tools.push(plain_tool(
        "index.dynamic_pgm_query",
        "Execute an exact O(log N * log_epsilon N) inclusive [lo, hi] range COUNT + SUM + live min/max query on a mutable VLDB 2020 §4 DynamicPGM-Index (0 drift vs SQL BETWEEN across live inserts and deletes)",
        serde_json::json!({
            "type": "object",
            "required": ["name", "lo", "hi"],
            "properties": {
                "name": { "type": "string", "description": "Registered DynamicPGM-Index handle name" },
                "lo": { "type": "integer", "description": "Inclusive lower i64 bound" },
                "hi": { "type": "integer", "description": "Inclusive upper i64 bound" }
            }
        }),
    ));
    tools.push(plain_tool(
        "dbsp.multi_join_delta_checkpoint",
        "Append a sub-millisecond JMDL\\x01 Z-set delta-log checkpoint frame (SHA-256 hash-chained + CRC-32 + auto-compacting into JMJD\\x01), cold-replay with 0 SQL scans, or inspect delta-log status for a multi-way DBSP IVM session",
        serde_json::json!({
            "type": "object",
            "required": ["session"],
            "properties": {
                "session": { "type": "string", "description": "Multi-way DBSP IVM session name" },
                "action": { "type": "string", "description": "append | replay | status (default 'append')" },
                "base_path": { "type": "string", "description": "Optional custom .jmjd base checkpoint path" },
                "delta_path": { "type": "string", "description": "Optional custom .jmdl append-only delta-log path" },
                "max_delta_frames": { "type": "integer", "description": "Auto-compact into base JMJD\\x01 after this many delta frames (default 16)" },
                "force_compact": { "type": "boolean", "description": "Force full JMJD\\x01 base compaction now (default false)" }
            }
        }),
    ));
    tools.push(plain_tool(
        "world.inspect_lakehouse_firmware_bim_spans",
        "Inspect zero-ETL binary headers, spatial BIM centroids, flash address maps, and seekable WebDAV HTTP 206 byte spans for Lance (.lance), DuckDB (.duckdb), Core ML (.mlmodel), Cinema DPX/Cineon (.dpx/.cin), 3MF & IFC BIM (.3mf/.ifc), Cap'n Proto & FlatBuffers (.capnp/.fb/.binfb), MCU Firmware (.uf2/.hex/.srec), and RRDtool/Whisper TSDB (.rrd/.wsp) across all 100 Binary CAS formats",
        serde_json::json!({
            "type": "object",
            "required": ["path"],
            "properties": {
                "world": { "type": "string", "description": "World branch name (default 'main')" },
                "path": { "type": "string", "description": "Virtual file path inside WorldCommit CAS" },
                "max_spans": { "type": "integer", "description": "Maximum spans to extract (default 64)" }
            }
        }),
    ));
    tools.push(plain_tool(
        "index.multidim_pgm_build",
        "Build a PVLDB 2020 §5 Multi-Dimensional Z-Order Learned PGM Spatial Index (21-bit monotonic axis quantization -> 63-bit 3D Morton Z-curve + epsilon-bounded PLA PgmIndex + Tropf-Herzog BIGMIN octant pruning + MPG1 CRC-32 serialization)",
        serde_json::json!({
            "type": "object",
            "required": ["name"],
            "properties": {
                "name": { "type": "string", "description": "MultiDimPGM-Index handle name" },
                "epsilon": { "type": "integer", "description": "PLA rank prediction error bound epsilon >= 1 (default 64)" },
                "points": {
                    "type": "array",
                    "description": "Array of [x_i64, y_i64, z_i64, value_f64] 3D points",
                    "items": { "type": "array" }
                },
                "table": { "type": "string", "description": "Optional SQL table name to populate 3D points from" },
                "x_column": { "type": "string", "description": "Optional SQL X integer column name" },
                "y_column": { "type": "string", "description": "Optional SQL Y integer column name" },
                "z_column": { "type": "string", "description": "Optional SQL Z integer column name" },
                "value_column": { "type": "string", "description": "Optional SQL numeric measure column name (defaults to 1.0)" }
            }
        }),
    ));
    tools.push(plain_tool(
        "index.multidim_pgm_query",
        "Execute an exact 3D orthogonal box [x_lo..=x_hi] x [y_lo..=y_hi] x [z_lo..=z_hi] COUNT + SUM query on a PVLDB 2020 §5 MultiDimPGM-Index using learned PGM rank bounds and Tropf-Herzog BIGMIN Z-order octant jumps (0 drift vs SQL 3D BETWEEN)",
        serde_json::json!({
            "type": "object",
            "required": ["name", "x_lo", "x_hi", "y_lo", "y_hi", "z_lo", "z_hi"],
            "properties": {
                "name": { "type": "string", "description": "Registered MultiDimPGM-Index handle name" },
                "x_lo": { "type": "integer", "description": "Inclusive lower X bound" },
                "x_hi": { "type": "integer", "description": "Inclusive upper X bound" },
                "y_lo": { "type": "integer", "description": "Inclusive lower Y bound" },
                "y_hi": { "type": "integer", "description": "Inclusive upper Y bound" },
                "z_lo": { "type": "integer", "description": "Inclusive lower Z bound" },
                "z_hi": { "type": "integer", "description": "Inclusive upper Z bound" }
            }
        }),
    ));
    tools.push(plain_tool(
        "index.fastlanes_cascade_scan",
        "Encode into or range-scan a SIGMOD 2023 x BtrBlocks Cascaded FastLanes-1024 column (JFL3\\x01 frame auto-selecting Constant, RLE, DictFastLanes, DeltaFastLanes, or ForFastLanes per 1,024-row block with O(1) disjoint/full-cover skip and 0 drift vs SQL BETWEEN)",
        serde_json::json!({
            "type": "object",
            "required": ["handle"],
            "properties": {
                "handle": { "type": "string", "description": "FastLanesCascade column handle name" },
                "action": { "type": "string", "description": "encode | scan | encode_and_scan (default 'encode_and_scan')" },
                "values": {
                    "type": "array",
                    "description": "Optional array of i64 values to compress into JFL3\\x01",
                    "items": { "type": "integer" }
                },
                "table": { "type": "string", "description": "Optional SQL table name to compress from" },
                "column": { "type": "string", "description": "Optional SQL integer column name" },
                "lo": { "type": "integer", "description": "Inclusive lower i64 bound for range scan" },
                "hi": { "type": "integer", "description": "Inclusive upper i64 bound for range scan" }
            }
        }),
    ));
    tools.push(plain_tool(
        "world.inspect_protobuf_openvdb_ebpf_spans",
        "Inspect zero-ETL binary headers, voxel tree topologies, raw EXIF sensor frames, and seekable WebDAV HTTP 206 byte spans for Protobuf (.pb/.desc/.fds), PyTorch/NPZ (.pt/.pth/.ckpt/.npz), OpenVDB & Blender BPHYS (.vdb/.bphys), Camera RAW (.dng/.cr3/.arw/.nef), PCB Gerber/DEF/LEF (.gbr/.gtl/.def/.lef), Linux eBPF/BTF (.btf/.bpf), Redis RDB/AOF (.rdb/.aof), and WMO GRIB2 (.grib2/.grb2) across all 100 Binary CAS formats",
        serde_json::json!({
            "type": "object",
            "required": ["path"],
            "properties": {
                "world": { "type": "string", "description": "World branch name (default 'main')" },
                "path": { "type": "string", "description": "Virtual file path inside WorldCommit CAS" },
                "max_spans": { "type": "integer", "description": "Maximum spans to extract (default 64)" }
            }
        }),
    ));
    tools.push(plain_tool(
        "index.flood_build",
        "Build a SIGMOD 2020 Flood 2D Quantile Grid + 1D Shrinking-Cone PLA Learned Multi-Dimensional Index (auto-selects sort axis, JFLD\\x01 + CRC-32 serialization)",
        serde_json::json!({
            "type": "object",
            "required": ["name"],
            "properties": {
                "name": { "type": "string", "description": "FloodIndex handle name" },
                "grid_bins_0": { "type": "integer", "description": "Grid bins along first partition axis (default 16, 1..=256)" },
                "grid_bins_1": { "type": "integer", "description": "Grid bins along second partition axis (default 16, 1..=256)" },
                "sort_axis": { "type": "integer", "description": "Optional explicit sort axis (0=X, 1=Y, 2=Z); omit for auto cardinality selection" },
                "epsilon": { "type": "integer", "description": "Per-cell PLA rank prediction error bound epsilon >= 1 (default 32)" },
                "points": {
                    "type": "array",
                    "description": "Array of [x_i64, y_i64, z_i64, value_f64] 3D points",
                    "items": { "type": "array" }
                },
                "table": { "type": "string", "description": "Optional SQL table name to populate 3D points from" },
                "x_column": { "type": "string", "description": "Optional SQL X integer column name" },
                "y_column": { "type": "string", "description": "Optional SQL Y integer column name" },
                "z_column": { "type": "string", "description": "Optional SQL Z integer column name" },
                "value_column": { "type": "string", "description": "Optional SQL numeric measure column name (defaults to 1.0)" }
            }
        }),
    ));
    tools.push(plain_tool(
        "index.flood_query",
        "Execute an exact 3D orthogonal box [x_lo..=x_hi] x [y_lo..=y_hi] x [z_lo..=z_hi] COUNT + SUM query on a SIGMOD 2020 FloodIndex with O(1) interior sort-slice prefix sums (0.0 drift vs SQL 3D BETWEEN)",
        serde_json::json!({
            "type": "object",
            "required": ["name", "x_lo", "x_hi", "y_lo", "y_hi", "z_lo", "z_hi"],
            "properties": {
                "name": { "type": "string", "description": "Registered FloodIndex handle name" },
                "x_lo": { "type": "integer", "description": "Inclusive lower X bound" },
                "x_hi": { "type": "integer", "description": "Inclusive upper X bound" },
                "y_lo": { "type": "integer", "description": "Inclusive lower Y bound" },
                "y_hi": { "type": "integer", "description": "Inclusive upper Y bound" },
                "z_lo": { "type": "integer", "description": "Inclusive lower Z bound" },
                "z_hi": { "type": "integer", "description": "Inclusive upper Z bound" }
            }
        }),
    ));
    tools.push(plain_tool(
        "index.jcol_v3_scan",
        "Persist into or out-of-core range-scan a .jcol v3 Multi-Segment JFL3\\x01 Cascaded Store (ZoneMap segment skip, O(1) full-cover zero-pread short-circuit, & boundary-only JFL3\\x01 pread + CRC-32 verification)",
        serde_json::json!({
            "type": "object",
            "required": ["handle"],
            "properties": {
                "handle": { "type": "string", "description": "JcolV3CascadeStore handle name" },
                "action": { "type": "string", "description": "encode | scan | encode_and_scan (default 'encode_and_scan')" },
                "values": {
                    "type": "array",
                    "description": "Optional array of i64 values to persist into .jcol v3 JFL3\\x01 segments",
                    "items": { "type": "integer" }
                },
                "table": { "type": "string", "description": "Optional SQL table name to read column values from" },
                "column": { "type": "string", "description": "Optional SQL integer column name" },
                "seg_rows": { "type": "integer", "description": "Rows per immutable .jfl3 disk segment (default 16384)" },
                "lo": { "type": "integer", "description": "Inclusive lower i64 bound for out-of-core scan" },
                "hi": { "type": "integer", "description": "Inclusive upper i64 bound for out-of-core scan" }
            }
        }),
    ));
    tools.push(plain_tool(
        "world.inspect_quantum_cad_proteomics_spans",
        "Inspect zero-ETL binary headers, 3D molecular centroids, QPY circuits, and seekable WebDAV HTTP 206 byte spans for Quantum QPY/Stim (.qpy/.stim), Tandem MS mzML/MGF (.mzml/.imzml/.mgf), Molecular SDF/PDB/mmCIF (.sdf/.mol/.pdb/.mmcif), RF Touchstone/SPICE (.s2p/.s4p/.rawspice), Parasolid/IGES CAD (.x_b/.x_t/.igs/.iges), CAN BLF/MDF4 (.blf/.mf4), Seismic SEG-Y/miniSEED (.sgy/.segy/.mseed), Continuous Profiling JFR/pprof (.jfr/.pprof), and Forensic EVTX/systemd journal (.evtx/.journal) across all 100 Binary CAS formats",
        serde_json::json!({
            "type": "object",
            "required": ["path"],
            "properties": {
                "world": { "type": "string", "description": "World branch name (default 'main')" },
                "path": { "type": "string", "description": "Virtual file path inside WorldCommit CAS" },
                "max_spans": { "type": "integer", "description": "Maximum spans to extract (default 64)" }
            }
        }),
    ));
    tools
}

// ============================================================================
// Stdio transport (for Claude Desktop / Claude Code / Antigravity / local agents)
// ============================================================================

/// Run the MCP stdio transport — reads JSON-RPC from stdin, writes to stdout.
/// Per JSON-RPC 2.0 & MCP spec, client notifications (`id` absent, e.g.
/// `notifications/initialized`) MUST NOT emit a response frame on stdout.
pub async fn run_stdio_transport(tool_handler: Option<Arc<DatabaseToolHandler>>) {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut reader = BufReader::new(stdin);
    let mut line = String::new();

    loop {
        line.clear();
        match reader.read_line(&mut line).await {
            Ok(0) => break, // EOF
            Ok(_) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }

                let response = match serde_json::from_str::<McpRequest>(trimmed) {
                    Ok(request) => {
                        if request.id.is_none() {
                            // Notification (e.g. `notifications/initialized`) — no reply frame
                            continue;
                        }
                        handle_mcp_request(&request, tool_handler.as_deref())
                    }
                    Err(e) => McpResponse::error(None, -32700, format!("Parse error: {}", e)),
                };

                if let Ok(json) = serde_json::to_string(&response) {
                    let _ = stdout.write_all(json.as_bytes()).await;
                    let _ = stdout.write_all(b"\n").await;
                    let _ = stdout.flush().await;
                }
            }
            Err(e) => {
                tracing::error!("MCP stdio read error: {}", e);
                break;
            }
        }
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_initialize() {
        let req = McpRequest {
            jsonrpc: "2.0".to_string(),
            id: Some(serde_json::json!(1)),
            method: "initialize".to_string(),
            params: serde_json::json!({}),
        };
        let resp = handle_mcp_request(&req, None);
        assert!(resp.result.is_some());
        let result = resp.result.unwrap();
        assert_eq!(result["protocolVersion"], "2024-11-05");
        assert_eq!(result["serverInfo"]["name"], "jouledb");
    }

    #[test]
    fn test_tools_list() {
        let req = McpRequest {
            jsonrpc: "2.0".to_string(),
            id: Some(serde_json::json!(2)),
            method: "tools/list".to_string(),
            params: serde_json::json!({}),
        };
        let resp = handle_mcp_request(&req, None);
        let result = resp.result.unwrap();
        let tools = result["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 25);

        // Verify all tools have required fields and db.studio exposes SEP-1865 UI metadata
        for tool in tools {
            assert!(tool["name"].is_string());
            assert!(tool["description"].is_string());
            assert!(tool["inputSchema"].is_object());
        }
        let studio = tools
            .iter()
            .find(|t| t["name"] == "db.studio")
            .expect("db.studio tool");
        assert_eq!(
            studio["_meta"]["ui"]["resourceUri"],
            crate::mcp_app_ui::STUDIO_APP_URI
        );
    }

    #[test]
    fn test_resources_list() {
        let req = McpRequest {
            jsonrpc: "2.0".to_string(),
            id: Some(serde_json::json!(3)),
            method: "resources/list".to_string(),
            params: serde_json::json!({}),
        };
        let resp = handle_mcp_request(&req, None);
        let result = resp.result.unwrap();
        let resources = result["resources"].as_array().unwrap();
        assert_eq!(resources.len(), 4);
        let uris: Vec<&str> = resources.iter().filter_map(|r| r["uri"].as_str()).collect();
        assert!(uris.contains(&crate::mcp_app_ui::STUDIO_APP_URI));
        assert!(uris.contains(&"jouledb://tables"));
        assert!(uris.contains(&"jouledb://energy"));
        assert!(uris.contains(&"jouledb://timeseries"));

        // Verify SEP-1865 UI HTML resource reads cleanly with text/html;profile=mcp-app
        let read_ui = McpRequest {
            jsonrpc: "2.0".to_string(),
            id: Some(serde_json::json!(31)),
            method: "resources/read".to_string(),
            params: serde_json::json!({ "uri": crate::mcp_app_ui::STUDIO_APP_URI }),
        };
        let ui_resp = handle_mcp_request(&read_ui, None);
        let ui_res = ui_resp.result.expect("ui result");
        assert_eq!(
            ui_res["contents"][0]["mimeType"],
            crate::mcp_app_ui::MCP_APP_MIME
        );
        let html = ui_res["contents"][0]["text"].as_str().expect("html");
        assert!(html.contains("ui/initialize"));
        assert!(html.contains("ui/notifications/initialized"));
    }

    #[test]
    fn test_ping() {
        let req = McpRequest {
            jsonrpc: "2.0".to_string(),
            id: Some(serde_json::json!(4)),
            method: "ping".to_string(),
            params: serde_json::json!({}),
        };
        let resp = handle_mcp_request(&req, None);
        assert!(resp.result.is_some());
        assert!(resp.error.is_none());
    }

    #[test]
    fn test_unknown_method() {
        let req = McpRequest {
            jsonrpc: "2.0".to_string(),
            id: Some(serde_json::json!(5)),
            method: "nonexistent/method".to_string(),
            params: serde_json::json!({}),
        };
        let resp = handle_mcp_request(&req, None);
        assert!(resp.error.is_some());
        assert_eq!(resp.error.unwrap().code, -32601);
    }

    #[test]
    fn test_tools_call_without_handler_errors() {
        let req = McpRequest {
            jsonrpc: "2.0".to_string(),
            id: Some(serde_json::json!(6)),
            method: "tools/call".to_string(),
            params: serde_json::json!({ "name": "db.energy" }),
        };
        let resp = handle_mcp_request(&req, None);
        assert!(resp.error.is_some());
        assert_eq!(resp.error.unwrap().code, -32603);
    }

    #[test]
    fn test_tools_call_dispatches_to_bridge() {
        use crate::mcp_bridge::DatabaseToolHandler;
        use crate::query::{QueryErrorResponse, QueryExecutor, QueryRequest, QueryResponse};
        use std::collections::HashMap as StdHashMap;

        struct MockExec;
        impl QueryExecutor for MockExec {
            fn execute(&self, request: &QueryRequest) -> Result<QueryResponse, QueryErrorResponse> {
                Ok(QueryResponse {
                    columns: vec!["result".into()],
                    rows: vec![vec![serde_json::json!(format!(
                        "executed: {}",
                        request.sql
                    ))]],
                    affected_rows: Some(1),
                    execution_time_ms: 1,
                    truncated: false,
                    warnings: vec![],
                    energy_joules: Some(0.001),
                    power_watts: Some(5.0),
                    device_target: Some("cpu".into()),
                    algorithm_type: Some("btree".into()),
                    session_id: None,
                    viz_hint: None,
                    energy_receipt: None,
                })
            }
        }

        let handler = DatabaseToolHandler::new(Arc::new(MockExec));
        let req = McpRequest {
            jsonrpc: "2.0".to_string(),
            id: Some(serde_json::json!(7)),
            method: "tools/call".to_string(),
            params: serde_json::json!({
                "name": "db.query",
                "arguments": { "sql": "SELECT 1" }
            }),
        };
        let resp = handle_mcp_request(&req, Some(&handler));
        assert!(resp.error.is_none(), "unexpected error: {:?}", resp.error);
        let result = resp.result.expect("result");
        assert!(result["content"].is_array());
        assert!(result["structuredContent"].is_object() || result["structuredContent"].is_array());
        assert!(result["energy_joules"].as_f64().unwrap_or(0.0) > 0.0);

        // Unknown tool must not pretend success (db.status is a real tool now).
        let bad = McpRequest {
            jsonrpc: "2.0".to_string(),
            id: Some(serde_json::json!(8)),
            method: "tools/call".to_string(),
            params: serde_json::json!({ "name": "db.no_such_tool" }),
        };
        let bad_resp = handle_mcp_request(&bad, Some(&handler));
        assert!(bad_resp.error.is_some());
        let _ = StdHashMap::<String, serde_json::Value>::new();
    }

    #[test]
    fn test_all_tool_definitions_complete() {
        let tools = all_tool_definitions();
        let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();

        // Verify key tools exist
        assert!(names.contains(&"db.query"));
        assert!(names.contains(&"db.branch_create"));
        assert!(names.contains(&"db.vector_search"));
        assert!(names.contains(&"db.tenant_create"));
        assert!(names.contains(&"db.memory_store"));
        assert!(names.contains(&"db.memory_recall"));
        assert!(names.contains(&"db.schema_inspect"));
        assert!(names.contains(&"db.status"));
    }

    #[test]
    fn test_resources_read_uses_catalog_sql() {
        use crate::mcp_bridge::DatabaseToolHandler;
        use crate::query::{QueryErrorResponse, QueryExecutor, QueryRequest, QueryResponse};

        struct MockExec;
        impl QueryExecutor for MockExec {
            fn execute(&self, request: &QueryRequest) -> Result<QueryResponse, QueryErrorResponse> {
                Ok(QueryResponse {
                    columns: vec!["sql".into()],
                    rows: vec![vec![serde_json::json!(request.sql.clone())]],
                    affected_rows: None,
                    execution_time_ms: 1,
                    truncated: false,
                    warnings: vec![],
                    energy_joules: Some(0.0004),
                    power_watts: Some(1.0),
                    device_target: Some("cpu".into()),
                    algorithm_type: Some("catalog".into()),
                    session_id: None,
                    viz_hint: None,
                    energy_receipt: None,
                })
            }
        }

        let missing = McpRequest {
            jsonrpc: "2.0".into(),
            id: Some(serde_json::json!(9)),
            method: "resources/read".into(),
            params: serde_json::json!({ "uri": "jouledb://tables" }),
        };
        let missing_resp = handle_mcp_request(&missing, None);
        assert_eq!(missing_resp.error.unwrap().code, -32603);

        let handler = DatabaseToolHandler::new(Arc::new(MockExec));
        let req = McpRequest {
            jsonrpc: "2.0".into(),
            id: Some(serde_json::json!(10)),
            method: "resources/read".into(),
            params: serde_json::json!({ "uri": "jouledb://tables" }),
        };
        let resp = handle_mcp_request(&req, Some(&handler));
        assert!(resp.error.is_none(), "{:?}", resp.error);
        let text = resp.result.unwrap()["contents"][0]["text"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(text.contains("information_schema.tables"), "{text}");

        let series = McpRequest {
            jsonrpc: "2.0".into(),
            id: Some(serde_json::json!(11)),
            method: "resources/read".into(),
            params: serde_json::json!({ "uri": "jouledb://timeseries/cpu?start=0&end=10" }),
        };
        let series_resp = handle_mcp_request(&series, Some(&handler));
        let series_text = series_resp.result.unwrap()["contents"][0]["text"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(series_text.contains("TSQUERY cpu 0 10"), "{series_text}");

        let unknown = McpRequest {
            jsonrpc: "2.0".into(),
            id: Some(serde_json::json!(12)),
            method: "resources/read".into(),
            params: serde_json::json!({ "uri": "jouledb://nope" }),
        };
        let unknown_resp = handle_mcp_request(&unknown, Some(&handler));
        assert_eq!(unknown_resp.error.unwrap().code, -32002);
    }
}
