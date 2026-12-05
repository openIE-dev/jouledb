//! Bridge to invisible-os `McpToolHandler` trait.
//!
//! Adapts joule-db-server's query and storage surface to the shared
//! `inv-mcp-core` protocol, enabling any layer to call database tools
//! via the `db.*` namespace:
//!
//! - `db.query` — execute SQL (SELECT, INSERT, UPDATE, DELETE, DDL)
//! - `db.get` — KV retrieve by key
//! - `db.put` — KV store with optional TTL
//! - `db.delete` — KV delete by key
//! - `db.semantic_search` — vector similarity search
//! - `db.energy` — energy metrics snapshot

use crate::agent_memory::{MemoryManager, RecallMemoryRequest, StoreMemoryRequest};
use crate::edge_pop::EdgePopManager;
use crate::query::{QueryExecutor, QueryRequest, QueryResponse};
use crate::scale_to_zero::ActivityTracker;
use crate::tenant::{CreateTenantRequest, TenantManager, TenantQuotas};
use crate::workflow::{WorkflowManager, WorkflowStep};
use inv_mcp_core::{
    Layer, McpError, McpToolHandler, ParameterSchema, ToolCallRequest, ToolCallResponse,
    ToolDefinition,
};
use joule_db_branch::CreateBranchRequest;
use joule_db_branch::manager::BranchManager;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// MCP tool handler for the database layer.
///
/// Wraps a `QueryExecutor` for SQL operations and provides KV access
/// through SQL commands (GET/SET are mapped to SELECT/INSERT).
pub struct DatabaseToolHandler {
    query_executor: Arc<dyn QueryExecutor>,
    branches: Arc<BranchManager>,
    tenants: Arc<TenantManager>,
    memory: Arc<MemoryManager>,
    workflows: Arc<WorkflowManager>,
    edge: Arc<EdgePopManager>,
    activity: Arc<ActivityTracker>,
    kinetic_ontology: Arc<crate::kinetic_ontology::KineticOntologyRuntime>,
    five_axis_claims: Arc<std::sync::RwLock<joule_db_amorphic::scholar_morphic::MorphicClaimStore>>,
    joule_route: Option<Arc<crate::joule_route::JouleRouteRuntime>>,
    default_power: Option<String>,
    /// Session energy budget in microjoules. Stored and reported; never a gate.
    reported_budget_uj: AtomicU64,
}

impl DatabaseToolHandler {
    pub fn new(query_executor: Arc<dyn QueryExecutor>) -> Self {
        let kinetic_ontology = crate::kinetic_ontology::KineticOntologyRuntime::new(
            query_executor.clone(),
            Arc::new(crate::financial_ledger::FinancialLedger::new_in_memory()),
        );
        Self {
            query_executor,
            branches: Arc::new(BranchManager::new(0)),
            tenants: Arc::new(TenantManager::new()),
            memory: Arc::new(MemoryManager::new()),
            workflows: Arc::new(WorkflowManager::new()),
            edge: Arc::new(EdgePopManager::new()),
            activity: Arc::new(ActivityTracker::new()),
            kinetic_ontology,
            five_axis_claims: Arc::new(std::sync::RwLock::new(
                joule_db_amorphic::scholar_morphic::MorphicClaimStore::new(),
            )),
            joule_route: None,
            default_power: None,
            reported_budget_uj: AtomicU64::new(0),
        }
    }

    pub fn with_five_axis_claims(
        mut self,
        claims: Arc<std::sync::RwLock<joule_db_amorphic::scholar_morphic::MorphicClaimStore>>,
    ) -> Self {
        self.five_axis_claims = claims;
        self
    }

    pub fn with_ontology(
        mut self,
        ont: Arc<crate::kinetic_ontology::KineticOntologyRuntime>,
    ) -> Self {
        self.kinetic_ontology = ont;
        self
    }

    pub fn with_router(mut self, rt: Arc<crate::joule_route::JouleRouteRuntime>) -> Self {
        self.joule_route = Some(rt);
        self
    }

    pub fn with_default_power(mut self, power: Option<String>) -> Self {
        self.default_power = power.filter(|s| !s.trim().is_empty());
        self
    }

    pub fn default_power(&self) -> Option<&str> {
        self.default_power.as_deref()
    }

    pub fn export_domain_power(
        &self,
        domain: &str,
    ) -> crate::kinetic_ontology::ScopedOntologyPowerBundle {
        self.kinetic_ontology.export_domain_power(domain)
    }

    fn handle_query(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let sql = match request.arguments.get("sql").and_then(|v| v.as_str()) {
            Some(s) => s,
            None => {
                return ToolCallResponse::error(
                    request.id.clone(),
                    McpError {
                        code: McpError::INVALID_PARAMS,
                        message: "missing required parameter: sql".into(),
                        data: None,
                    },
                );
            }
        };

        let params = request
            .arguments
            .get("params")
            .and_then(|v| v.as_object())
            .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();

        let args = request
            .arguments
            .get("args")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();

        let query_req = QueryRequest {
            sql: sql.to_string(),
            params,
            args,
            explain: request
                .arguments
                .get("explain")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            limit: request
                .arguments
                .get("limit")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize),
            session_id: request
                .arguments
                .get("session_id")
                .and_then(|v| v.as_str())
                .map(String::from),
            query_timeout_ms: None,
            branch_id: request
                .arguments
                .get("branch")
                .or_else(|| request.arguments.get("branch_id"))
                .and_then(|v| v.as_str())
                .map(String::from),
            tenant_id: request
                .arguments
                .get("tenant_id")
                .and_then(|v| v.as_str())
                .map(String::from),
        };

        match self.query_executor.execute(&query_req) {
            Ok(resp) => {
                let result = query_response_to_json(&resp);
                let mut response = ToolCallResponse::success(request.id.clone(), result);
                if let Some(joules) = resp.energy_joules {
                    response = response.with_energy(joules);
                }
                response
            }
            Err(err) => ToolCallResponse::error(
                request.id.clone(),
                McpError {
                    code: McpError::INTERNAL_ERROR,
                    message: err.message,
                    data: None,
                },
            ),
        }
    }

    fn handle_get(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let key = match request.arguments.get("key").and_then(|v| v.as_str()) {
            Some(k) => k,
            None => {
                return ToolCallResponse::error(
                    request.id.clone(),
                    McpError {
                        code: McpError::INVALID_PARAMS,
                        message: "missing required parameter: key".into(),
                        data: None,
                    },
                );
            }
        };

        let table = request
            .arguments
            .get("table")
            .and_then(|v| v.as_str())
            .unwrap_or("kv");

        // Execute as SQL: SELECT value FROM {table} WHERE key = '{key}'
        let sql = format!(
            "SELECT value FROM {} WHERE key = '{}'",
            sanitize_identifier(table),
            key.replace('\'', "''")
        );

        let query_req = QueryRequest {
            sql,
            params: Default::default(),
            args: vec![],
            explain: false,
            limit: Some(1),
            session_id: request
                .arguments
                .get("session_id")
                .and_then(|v| v.as_str())
                .map(String::from),
            query_timeout_ms: None,
            branch_id: request
                .arguments
                .get("branch")
                .or_else(|| request.arguments.get("branch_id"))
                .and_then(|v| v.as_str())
                .map(String::from),
            tenant_id: request
                .arguments
                .get("tenant_id")
                .and_then(|v| v.as_str())
                .map(String::from),
        };

        match self.query_executor.execute(&query_req) {
            Ok(resp) => {
                let value = resp.rows.first().and_then(|row| row.first()).cloned();

                let result = serde_json::json!({
                    "found": value.is_some(),
                    "value": value,
                });
                ToolCallResponse::success(request.id.clone(), result)
            }
            Err(err) => ToolCallResponse::error(
                request.id.clone(),
                McpError {
                    code: McpError::INTERNAL_ERROR,
                    message: err.message,
                    data: None,
                },
            ),
        }
    }

    fn handle_put(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let key = match request.arguments.get("key").and_then(|v| v.as_str()) {
            Some(k) => k,
            None => {
                return ToolCallResponse::error(
                    request.id.clone(),
                    McpError {
                        code: McpError::INVALID_PARAMS,
                        message: "missing required parameter: key".into(),
                        data: None,
                    },
                );
            }
        };

        let value = match request.arguments.get("value") {
            Some(v) => v,
            None => {
                return ToolCallResponse::error(
                    request.id.clone(),
                    McpError {
                        code: McpError::INVALID_PARAMS,
                        message: "missing required parameter: value".into(),
                        data: None,
                    },
                );
            }
        };

        let table = request
            .arguments
            .get("table")
            .and_then(|v| v.as_str())
            .unwrap_or("kv");

        let value_str = match value.as_str() {
            Some(s) => s.replace('\'', "''"),
            None => value.to_string().replace('\'', "''"),
        };

        // INSERT OR REPLACE
        let sql = format!(
            "INSERT INTO {} (key, value) VALUES ('{}', '{}') ON CONFLICT (key) DO UPDATE SET value = '{}'",
            sanitize_identifier(table),
            key.replace('\'', "''"),
            value_str,
            value_str,
        );

        let query_req = QueryRequest {
            sql,
            params: Default::default(),
            args: vec![],
            explain: false,
            limit: None,
            session_id: request
                .arguments
                .get("session_id")
                .and_then(|v| v.as_str())
                .map(String::from),
            query_timeout_ms: None,
            branch_id: request
                .arguments
                .get("branch")
                .or_else(|| request.arguments.get("branch_id"))
                .and_then(|v| v.as_str())
                .map(String::from),
            tenant_id: request
                .arguments
                .get("tenant_id")
                .and_then(|v| v.as_str())
                .map(String::from),
        };

        match self.query_executor.execute(&query_req) {
            Ok(resp) => {
                let mut response = ToolCallResponse::success(
                    request.id.clone(),
                    serde_json::json!({ "stored": true }),
                );
                if let Some(joules) = resp.energy_joules {
                    response = response.with_energy(joules);
                }
                response
            }
            Err(err) => ToolCallResponse::error(
                request.id.clone(),
                McpError {
                    code: McpError::INTERNAL_ERROR,
                    message: err.message,
                    data: None,
                },
            ),
        }
    }

    fn handle_delete(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let key = match request.arguments.get("key").and_then(|v| v.as_str()) {
            Some(k) => k,
            None => {
                return ToolCallResponse::error(
                    request.id.clone(),
                    McpError {
                        code: McpError::INVALID_PARAMS,
                        message: "missing required parameter: key".into(),
                        data: None,
                    },
                );
            }
        };

        let table = request
            .arguments
            .get("table")
            .and_then(|v| v.as_str())
            .unwrap_or("kv");

        let sql = format!(
            "DELETE FROM {} WHERE key = '{}'",
            sanitize_identifier(table),
            key.replace('\'', "''")
        );

        let query_req = QueryRequest {
            sql,
            params: Default::default(),
            args: vec![],
            explain: false,
            limit: None,
            session_id: request
                .arguments
                .get("session_id")
                .and_then(|v| v.as_str())
                .map(String::from),
            query_timeout_ms: None,
            branch_id: request
                .arguments
                .get("branch")
                .or_else(|| request.arguments.get("branch_id"))
                .and_then(|v| v.as_str())
                .map(String::from),
            tenant_id: request
                .arguments
                .get("tenant_id")
                .and_then(|v| v.as_str())
                .map(String::from),
        };

        match self.query_executor.execute(&query_req) {
            Ok(resp) => {
                let deleted = resp.affected_rows.unwrap_or(0) > 0;
                ToolCallResponse::success(
                    request.id.clone(),
                    serde_json::json!({ "deleted": deleted }),
                )
            }
            Err(err) => ToolCallResponse::error(
                request.id.clone(),
                McpError {
                    code: McpError::INTERNAL_ERROR,
                    message: err.message,
                    data: None,
                },
            ),
        }
    }

    fn handle_semantic_search(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let query = match request.arguments.get("query").and_then(|v| v.as_str()) {
            Some(q) => q,
            None => {
                return ToolCallResponse::error(
                    request.id.clone(),
                    McpError {
                        code: McpError::INVALID_PARAMS,
                        message: "missing required parameter: query".into(),
                        data: None,
                    },
                );
            }
        };

        let k = request
            .arguments
            .get("k")
            .and_then(|v| v.as_u64())
            .unwrap_or(5);

        let index = request
            .arguments
            .get("index")
            .and_then(|v| v.as_str())
            .unwrap_or("default");

        // Use the EMBED SIMILAR command from features_bridge
        let sql = format!(
            "EMBED SIMILAR '{}' {} {}",
            query.replace('\'', "''"),
            k,
            index
        );

        let query_req = QueryRequest {
            sql,
            params: Default::default(),
            args: vec![],
            explain: false,
            limit: None,
            session_id: request
                .arguments
                .get("session_id")
                .and_then(|v| v.as_str())
                .map(String::from),
            query_timeout_ms: None,
            branch_id: request
                .arguments
                .get("branch")
                .or_else(|| request.arguments.get("branch_id"))
                .and_then(|v| v.as_str())
                .map(String::from),
            tenant_id: request
                .arguments
                .get("tenant_id")
                .and_then(|v| v.as_str())
                .map(String::from),
        };

        match self.query_executor.execute(&query_req) {
            Ok(resp) => {
                let result = query_response_to_json(&resp);
                let mut response = ToolCallResponse::success(request.id.clone(), result);
                if let Some(joules) = resp.energy_joules {
                    response = response.with_energy(joules);
                }
                response
            }
            Err(err) => ToolCallResponse::error(
                request.id.clone(),
                McpError {
                    code: McpError::INTERNAL_ERROR,
                    message: err.message,
                    data: None,
                },
            ),
        }
    }

    fn handle_energy(&self, request: &ToolCallRequest) -> ToolCallResponse {
        // Energy status is best-effort — read from executor's last snapshot
        let sql = "SELECT 1".to_string();
        let query_req = QueryRequest {
            sql,
            params: Default::default(),
            args: vec![],
            explain: false,
            limit: Some(1),
            session_id: request
                .arguments
                .get("session_id")
                .and_then(|v| v.as_str())
                .map(String::from),
            query_timeout_ms: None,
            branch_id: request
                .arguments
                .get("branch")
                .or_else(|| request.arguments.get("branch_id"))
                .and_then(|v| v.as_str())
                .map(String::from),
            tenant_id: request
                .arguments
                .get("tenant_id")
                .and_then(|v| v.as_str())
                .map(String::from),
        };

        match self.query_executor.execute(&query_req) {
            Ok(resp) => {
                let result = serde_json::json!({
                    "energy_joules": resp.energy_joules,
                    "power_watts": resp.power_watts,
                    "device_target": resp.device_target,
                    "algorithm_type": resp.algorithm_type,
                });
                ToolCallResponse::success(request.id.clone(), result)
            }
            Err(_) => ToolCallResponse::success(
                request.id.clone(),
                serde_json::json!({ "status": "unavailable" }),
            ),
        }
    }
}

/// Convert a QueryResponse to a JSON value suitable for MCP.
fn query_response_to_json(resp: &QueryResponse) -> serde_json::Value {
    serde_json::json!({
        "columns": resp.columns,
        "rows": resp.rows,
        "affected_rows": resp.affected_rows,
        "execution_time_ms": resp.execution_time_ms,
        "truncated": resp.truncated,
        "warnings": resp.warnings,
        "energy_joules": resp.energy_joules,
        "device_target": resp.device_target,
    })
}

/// Sanitize a SQL identifier (table name) — only allow alphanumeric and underscore.
fn sanitize_identifier(name: &str) -> String {
    name.chars()
        .filter(|c| c.is_alphanumeric() || *c == '_')
        .collect()
}

/// Tool definitions for the database layer.
fn db_tool_definitions() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition {
            name: "db.query".into(),
            description: "Execute a SQL query against JouleDB. Supports SELECT, INSERT, UPDATE, \
                DELETE, CREATE TABLE, and JouleDB extensions (VECTOR, EMBED, TSQUERY, etc.). \
                Returns columns, rows, energy cost, and device target."
                .into(),
            parameters: vec![
                ParameterSchema {
                    name: "sql".into(),
                    schema_type: "string".into(),
                    description: "SQL query to execute".into(),
                    required: true,
                    default: None,
                },
                ParameterSchema {
                    name: "params".into(),
                    schema_type: "object".into(),
                    description: "Named parameters for the query".into(),
                    required: false,
                    default: None,
                },
                ParameterSchema {
                    name: "args".into(),
                    schema_type: "array".into(),
                    description: "Positional parameters ($1, $2, ...)".into(),
                    required: false,
                    default: None,
                },
                ParameterSchema {
                    name: "explain".into(),
                    schema_type: "boolean".into(),
                    description: "Return execution plan instead of results".into(),
                    required: false,
                    default: Some(serde_json::json!(false)),
                },
                ParameterSchema {
                    name: "limit".into(),
                    schema_type: "number".into(),
                    description: "Maximum rows to return".into(),
                    required: false,
                    default: None,
                },
            ],
            layer: Layer::Database,
            energy_estimate_joules: Some(0.001),
        },
        ToolDefinition {
            name: "db.get".into(),
            description: "Retrieve a value by key from a KV table.".into(),
            parameters: vec![
                ParameterSchema {
                    name: "key".into(),
                    schema_type: "string".into(),
                    description: "The key to look up".into(),
                    required: true,
                    default: None,
                },
                ParameterSchema {
                    name: "table".into(),
                    schema_type: "string".into(),
                    description: "KV table name (default: 'kv')".into(),
                    required: false,
                    default: Some(serde_json::json!("kv")),
                },
            ],
            layer: Layer::Database,
            energy_estimate_joules: Some(0.0001),
        },
        ToolDefinition {
            name: "db.put".into(),
            description: "Store a key-value pair. Creates or updates the entry.".into(),
            parameters: vec![
                ParameterSchema {
                    name: "key".into(),
                    schema_type: "string".into(),
                    description: "The key to store".into(),
                    required: true,
                    default: None,
                },
                ParameterSchema {
                    name: "value".into(),
                    schema_type: "string".into(),
                    description: "The value to store".into(),
                    required: true,
                    default: None,
                },
                ParameterSchema {
                    name: "table".into(),
                    schema_type: "string".into(),
                    description: "KV table name (default: 'kv')".into(),
                    required: false,
                    default: Some(serde_json::json!("kv")),
                },
            ],
            layer: Layer::Database,
            energy_estimate_joules: Some(0.0002),
        },
        ToolDefinition {
            name: "db.delete".into(),
            description: "Delete a key-value pair by key.".into(),
            parameters: vec![
                ParameterSchema {
                    name: "key".into(),
                    schema_type: "string".into(),
                    description: "The key to delete".into(),
                    required: true,
                    default: None,
                },
                ParameterSchema {
                    name: "table".into(),
                    schema_type: "string".into(),
                    description: "KV table name (default: 'kv')".into(),
                    required: false,
                    default: Some(serde_json::json!("kv")),
                },
            ],
            layer: Layer::Database,
            energy_estimate_joules: Some(0.0001),
        },
        ToolDefinition {
            name: "db.semantic_search".into(),
            description: "Search by meaning using JouleDB's embedding similarity engine. \
                Finds the top-k most similar entries to a natural language query."
                .into(),
            parameters: vec![
                ParameterSchema {
                    name: "query".into(),
                    schema_type: "string".into(),
                    description: "Natural language search query".into(),
                    required: true,
                    default: None,
                },
                ParameterSchema {
                    name: "k".into(),
                    schema_type: "number".into(),
                    description: "Number of results to return (default: 5)".into(),
                    required: false,
                    default: Some(serde_json::json!(5)),
                },
                ParameterSchema {
                    name: "index".into(),
                    schema_type: "string".into(),
                    description: "Embedding index name (default: 'default')".into(),
                    required: false,
                    default: Some(serde_json::json!("default")),
                },
            ],
            layer: Layer::Database,
            energy_estimate_joules: Some(0.005),
        },
        ToolDefinition {
            name: "db.energy".into(),
            description: "Get current energy metrics: power draw, thermal state, device \
                utilization. Reports the energy cost of the most recent operation."
                .into(),
            parameters: vec![],
            layer: Layer::Database,
            energy_estimate_joules: Some(0.00001),
        },
    ]
}

impl DatabaseToolHandler {
    /// Synchronously dispatch a tool call for the MCP JSON-RPC transport.
    ///
    /// Known `db.*` tools are executed via the query executor; unknown tools
    /// return a tool-not-found error (no placeholder success).
    pub fn call_tool(&self, request: ToolCallRequest) -> ToolCallResponse {
        match request.tool.as_str() {
            "db.query" => self.handle_query(&request),
            "db.get" => self.handle_get(&request),
            "db.put" => self.handle_put(&request),
            "db.delete" => self.handle_delete(&request),
            "db.semantic_search" => self.handle_semantic_search(&request),
            "db.energy" => self.handle_energy(&request),
            "db.list_tables" => self.query_sql(&request.id, "SELECT table_name FROM information_schema.tables".into()),
            "db.describe_table" => self.handle_describe_table(&request),
            "db.create_table" => self.handle_query(&request),
            "db.drop_table" => self.handle_drop_table(&request),
            "db.insert" => self.handle_insert(&request),
            "db.schema_inspect" => self.query_sql(
                &request.id,
                "SELECT table_name, column_name, data_type, ordinal_position FROM information_schema.columns".into(),
            ),
            "db.vector_search" => self.handle_vector_search(&request),
            "db.vector_upsert" => self.handle_vector_upsert(&request),
            "db.branch_create" => self.handle_branch_create(&request),
            "db.branch_list" => self.handle_branch_list(&request),
            "db.branch_merge" => self.handle_branch_merge(&request),
            "db.branch_delete" => self.handle_branch_delete(&request),
            "db.branch_diff" => self.handle_branch_diff(&request),
            "db.workflow_checkpoint" => self.handle_workflow_checkpoint(&request),
            "db.workflow_resume" => self.handle_workflow_resume(&request),
            "ledger.create_account" => self.handle_ledger_create_account(&request),
            "ledger.transfer" => self.handle_ledger_transfer(&request, false),
            "ledger.transfer_batch" => self.handle_ledger_transfer_batch(&request),
            "ledger.hold" => self.handle_ledger_transfer(&request, true),
            "ledger.post_hold" => self.handle_ledger_resolve_hold(&request, true),
            "ledger.void_hold" => self.handle_ledger_resolve_hold(&request, false),
            "ledger.verify" => self.query_sql(&request.id, "LEDGER VERIFY".into()),
            "db.tenant_create" => self.handle_tenant_create(&request),
            "db.tenant_list" => self.handle_tenant_list(&request),
            "db.memory_store" => self.handle_memory_store(&request),
            "db.memory_recall" => self.handle_memory_recall(&request),
            "db.workflow_create" => self.handle_workflow_create(&request),
            "db.workflow_run" => self.handle_workflow_run(&request),
            "db.workflow_status" => self.handle_workflow_status(&request),
            "db.queue_publish" => self.handle_queue_publish(&request),
            "db.edge_pop_list" => self.handle_edge_pop_list(&request),
            "db.energy_budget" => self.handle_energy_budget(&request),
            "db.status" => self.handle_status(&request),
            "ontology.register_object" => self.handle_ontology_register_object(&request),
            "ontology.register_action" => self.handle_ontology_register_action(&request),
            "ontology.execute_action" => self.handle_ontology_execute_action(&request, None),
            "ontology.domain_power" => self.handle_ontology_domain_power(&request),
            "sql.diagnose" => self.handle_sql_diagnose(&request),
            "router.rtk_compress" => self.handle_router_rtk_compress(&request),
            "router.rerank" => self.handle_router_rerank(&request),
            "synapse.compose_super_adapter" => self.handle_compose_super_adapter_mcp(&request),
            "world.fork" => self.handle_world_fork(&request),
            "world.vfs_write" => self.handle_world_vfs_write(&request),
            "world.diff" => self.handle_world_diff(&request),
            "world.merge" => self.handle_world_merge(&request),
            "world.undo" => self.handle_world_undo(&request),
            "world.mount_nfs" => self.handle_world_mount_nfs(&request),
            "world.exec" => self.handle_world_exec(&request),
            "world.webdav_info" => self.handle_world_webdav_info(&request),
            "world.snapshot" => self.handle_world_snapshot(&request),
            "world.resume_snapshot" => self.handle_world_resume_snapshot(&request),
            "world.diff_snapshots" => self.handle_world_diff_snapshots(&request),
            "world.verify_snapshot" => self.handle_world_verify_snapshot(&request),
            "world.fanout_snapshot" => self.handle_world_fanout_snapshot(&request),
            "world.prune_snapshots" => self.handle_world_prune_snapshots(&request),
            "world.tournament_snapshot" => self.handle_world_tournament_snapshot(&request),
            "world.list_tournaments" => self.handle_world_list_tournaments(&request),
            "scholar.ingest_seam" => self.handle_scholar_ingest_seam(&request),
            "scholar.distinguish" => self.handle_scholar_distinguish(&request),
            "scholar.list_receipts" => self.handle_scholar_list_receipts(&request),
            "morphic.distinguish_claims" => self.handle_morphic_distinguish_claims(&request),
            "ledger.verify_ppd_receipt" => self.handle_ledger_verify_ppd_receipt(&request),
            "scholar.verify_receipt" => self.handle_scholar_verify_receipt(&request),
            "scholar.ingest_tv_seam" => self.handle_scholar_ingest_tv_seam(&request),
            "scholar.checkpoint_status" => self.handle_scholar_checkpoint_status(&request),
            "world.put_chunked_blob" => self.handle_world_put_chunked_blob(&request),
            "world.lock_asset" => self.handle_world_lock_asset(&request),
            "world.obliterate" => self.handle_world_obliterate(&request),
            "world.compose_tree" => self.handle_world_compose_tree(&request),
            "world.partition_fork" => self.handle_world_partition_fork(&request),
            "world.ingest_lore_seam" => self.handle_world_ingest_lore_seam(&request),
            "world.index_binary_media" => self.handle_world_index_binary_media(&request),
            "world.list_media_spans" => self.handle_world_list_media_spans(&request),
            "scholar.ingest_batch_fast" => self.handle_scholar_ingest_batch_fast(&request),
            "world.inspect_binary_header" => self.handle_world_inspect_binary_header(&request),
            "world.list_binary_formats" => self.handle_world_list_binary_formats(&request),
            "world.inspect_package_spans" => self.handle_world_inspect_package_spans(&request),
            "world.stat_directory_tree" => self.handle_world_stat_directory_tree(&request),
            "graph.personalized_pagerank" => self.handle_graph_personalized_pagerank(&request),
            "vector.acorn_filtered_search" => self.handle_vector_acorn_filtered_search(&request),
            "vector.extended_rabitq_search" => self.handle_vector_extended_rabitq_search(&request),
            "semantic.lotus_cascade" => self.handle_semantic_lotus_cascade(&request),
            "query.free_join_exec" => self.handle_query_free_join_exec(&request),
            "semantic.palimpzest_plan" => self.handle_semantic_palimpzest_plan(&request),
            "world.inspect_eda_science_header" => {
                self.handle_world_inspect_binary_header(&request)
            }
            "db.oltp_combiner_stats" => self.handle_db_oltp_combiner_stats(&request),
            "vector.acorn_rabitq_upsert" => self.handle_vector_acorn_rabitq_upsert(&request),
            "vector.acorn_rabitq_search" => self.handle_vector_acorn_rabitq_search(&request),
            "graph.ppr_incremental_init" => self.handle_graph_ppr_incremental_init(&request),
            "graph.ppr_incremental_delta" => self.handle_graph_ppr_incremental_delta(&request),
            "sql.reg_vm_eval" => self.handle_sql_reg_vm_eval(&request),
            "dbsp.join_delta_init" => self.handle_dbsp_join_delta_init(&request),
            "dbsp.join_delta_apply" => self.handle_dbsp_join_delta_apply(&request),
            "semantic.abacus_calibrate" => self.handle_semantic_abacus_calibrate(&request),
            "dbsp.join_sync_tables" => self.handle_dbsp_join_sync_tables(&request),
            "index.roaring_upsert" => self.handle_index_roaring_upsert(&request),
            "index.roaring_intersect" => self.handle_index_roaring_intersect(&request),
            "world.inspect_dcc_ml_spans" => self.handle_world_inspect_binary_header(&request),
            "index.range_filter_build" => self.handle_index_range_filter_build(&request),
            "index.range_filter_probe" => self.handle_index_range_filter_probe(&request),
            "dbsp.cdc_watcher_stats" => self.handle_dbsp_cdc_watcher_stats(&request),
            "world.inspect_creative_vm_pkg_spans" => {
                self.handle_world_inspect_binary_header(&request)
            }
            "index.fastlanes_encode" => self.handle_index_fastlanes_encode(&request),
            "index.fastlanes_scan" => self.handle_index_fastlanes_scan(&request),
            "dbsp.multi_join_sync" => self.handle_dbsp_multi_join_sync(&request),
            "world.inspect_ebml_sstable_vm_spans" => {
                self.handle_world_inspect_binary_header(&request)
            }
            "index.pgm_build" => self.handle_index_pgm_build(&request),
            "index.pgm_query" => self.handle_index_pgm_query(&request),
            "dbsp.multi_join_checkpoint" => self.handle_dbsp_multi_join_checkpoint(&request),
            "world.inspect_gis_ml_vortex_spans" => {
                self.handle_world_inspect_gis_ml_vortex_spans(&request)
            }
            "index.dynamic_pgm_mutate" => self.handle_index_dynamic_pgm_mutate(&request),
            "index.dynamic_pgm_query" => self.handle_index_dynamic_pgm_query(&request),
            "dbsp.multi_join_delta_checkpoint" => {
                self.handle_dbsp_multi_join_delta_checkpoint(&request)
            }
            "world.inspect_lakehouse_firmware_bim_spans" => {
                self.handle_world_inspect_lakehouse_firmware_bim_spans(&request)
            }
            "index.multidim_pgm_build" => self.handle_index_multidim_pgm_build(&request),
            "index.multidim_pgm_query" => self.handle_index_multidim_pgm_query(&request),
            "index.fastlanes_cascade_scan" => self.handle_index_fastlanes_cascade_scan(&request),
            "world.inspect_protobuf_openvdb_ebpf_spans" => {
                self.handle_world_inspect_protobuf_openvdb_ebpf_spans(&request)
            }
            "index.flood_build" => self.handle_index_flood_build(&request),
            "index.flood_query" => self.handle_index_flood_query(&request),
            "index.jcol_v3_scan" => self.handle_index_jcol_v3_scan(&request),
            "world.inspect_quantum_cad_proteomics_spans" => {
                self.handle_world_inspect_quantum_cad_proteomics_spans(&request)
            }
            other if other.starts_with("ontology_action__") => {
                let act_id = other["ontology_action__".len()..].to_string();
                self.handle_ontology_execute_action(&request, Some(act_id))
            }
            _ => ToolCallResponse::error(request.id, McpError::tool_not_found(&request.tool)),
        }
    }
}

impl DatabaseToolHandler {
    fn missing(id: &str, message: &str) -> ToolCallResponse {
        ToolCallResponse::error(
            id.to_string(),
            McpError {
                code: McpError::INVALID_PARAMS,
                message: message.to_string(),
                data: None,
            },
        )
    }

    fn type_error(id: &str, err: impl std::fmt::Display) -> ToolCallResponse {
        ToolCallResponse::error(
            id.to_string(),
            McpError {
                code: McpError::INTERNAL_ERROR,
                message: err.to_string(),
                data: None,
            },
        )
    }

    fn json_ok(id: &str, value: impl serde::Serialize) -> ToolCallResponse {
        match serde_json::to_value(value) {
            Ok(v) => ToolCallResponse::success(id.to_string(), v),
            Err(err) => Self::type_error(id, err),
        }
    }

    fn handle_branch_create(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(name) = request.arguments.get("name").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: name");
        };
        let energy_budget_uj = request
            .arguments
            .get("energy_budget_uj")
            .and_then(|v| v.as_u64());
        // Also materialize the isolated SQL CoW branch in the query executor
        let sql = match energy_budget_uj {
            Some(uj) => format!("CREATE BRANCH \"{name}\" ENERGY BUDGET {uj}"),
            None => format!("CREATE BRANCH \"{name}\""),
        };
        let _ = self.query_executor.execute(&QueryRequest {
            sql,
            ..Default::default()
        });
        match self.branches.create_branch(CreateBranchRequest {
            name: name.to_string(),
            parent: None,
            at_lsn: None,
            energy_budget_uj,
            description: None,
            tags: Vec::new(),
        }) {
            Ok(info) => Self::json_ok(&request.id, info),
            Err(err) => Self::type_error(&request.id, err),
        }
    }

    fn handle_branch_list(&self, request: &ToolCallRequest) -> ToolCallResponse {
        match self.branches.list_branches() {
            Ok(list) => Self::json_ok(&request.id, list),
            Err(err) => Self::type_error(&request.id, err),
        }
    }

    fn handle_branch_merge(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(name) = request.arguments.get("name").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: name");
        };
        if let Err(sql_err) = self.query_executor.execute(&QueryRequest {
            sql: format!("MERGE BRANCH \"{name}\""),
            ..Default::default()
        }) {
            return Self::type_error(&request.id, sql_err.message);
        }
        // delete_after stays false so the branch remains queryable after the merge.
        match self.branches.merge_branch(name, false) {
            Ok(result) => Self::json_ok(&request.id, result),
            Err(err) => Self::type_error(&request.id, err),
        }
    }

    fn handle_branch_delete(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(name) = request.arguments.get("name").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: name");
        };
        let _ = self.query_executor.execute(&QueryRequest {
            sql: format!("DROP BRANCH IF EXISTS \"{name}\""),
            ..Default::default()
        });
        match self.branches.delete_branch(name) {
            Ok(info) => Self::json_ok(&request.id, info),
            Err(err) => Self::type_error(&request.id, err),
        }
    }

    fn handle_branch_diff(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(name) = request.arguments.get("name").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: name");
        };
        self.query_sql(&request.id, format!("DIFF BRANCH \"{name}\""))
    }

    fn handle_workflow_checkpoint(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(wf_id) = request
            .arguments
            .get("workflow_id")
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: workflow_id");
        };
        let Some(step_id) = request.arguments.get("step_id").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: step_id");
        };
        let status = request
            .arguments
            .get("status")
            .and_then(|v| v.as_str())
            .unwrap_or("completed");
        let output = request
            .arguments
            .get("output")
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        let out_escaped = output.to_string().replace('\'', "''");
        let sql = format!(
            "WORKFLOW CHECKPOINT '{}' STEP '{}' STATUS '{}' OUTPUT '{}'",
            wf_id.replace('\'', "''"),
            step_id.replace('\'', "''"),
            status.replace('\'', "''"),
            out_escaped
        );
        self.query_sql(&request.id, sql)
    }

    fn handle_workflow_resume(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(wf_id) = request
            .arguments
            .get("workflow_id")
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: workflow_id");
        };
        self.query_sql(
            &request.id,
            format!("WORKFLOW RESUME '{}'", wf_id.replace('\'', "''")),
        )
    }

    fn handle_ledger_create_account(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(acct) = request.arguments.get("account_id").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: account_id");
        };
        let ledger_id = request
            .arguments
            .get("ledger_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(1);
        let code = request
            .arguments
            .get("code")
            .and_then(|v| v.as_u64())
            .unwrap_or(2000);
        let scale = request
            .arguments
            .get("scale")
            .and_then(|v| v.as_u64())
            .unwrap_or(2);
        let no_overdraft = request
            .arguments
            .get("no_overdraft")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let flag_sql = if no_overdraft { " NO_OVERDRAFT" } else { "" };
        self.query_sql(
            &request.id,
            format!(
                "LEDGER CREATE ACCOUNT '{}' LEDGER {} CODE {} SCALE {}{}",
                acct.replace('\'', "''"),
                ledger_id,
                code,
                scale,
                flag_sql
            ),
        )
    }

    fn handle_ledger_transfer(&self, request: &ToolCallRequest, is_hold: bool) -> ToolCallResponse {
        let Some(from_acct) = request
            .arguments
            .get("debit_account_id")
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: debit_account_id");
        };
        let Some(to_acct) = request
            .arguments
            .get("credit_account_id")
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: credit_account_id");
        };
        let Some(amt) = request
            .arguments
            .get("amount_minor")
            .and_then(|v| v.as_i64())
        else {
            return Self::missing(&request.id, "missing required parameter: amount_minor");
        };
        let Some(idem) = request
            .arguments
            .get("idempotency_key")
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: idempotency_key");
        };
        let verb = if is_hold { "HOLD" } else { "TRANSFER" };
        let hid_clause = request
            .arguments
            .get("hold_id")
            .and_then(|v| v.as_str())
            .map(|h| format!(" HOLD_ID '{}'", h.replace('\'', "''")))
            .unwrap_or_default();
        self.query_sql(
            &request.id,
            format!(
                "LEDGER {} {} FROM '{}' TO '{}' IDEMPOTENCY KEY '{}'{}",
                verb,
                amt,
                from_acct.replace('\'', "''"),
                to_acct.replace('\'', "''"),
                idem.replace('\'', "''"),
                hid_clause
            ),
        )
    }

    fn handle_ledger_transfer_batch(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(transfers_val) = request.arguments.get("transfers") else {
            return Self::missing(&request.id, "missing required parameter: transfers");
        };
        let transfers: Vec<crate::financial_ledger::CreateTransferReq> =
            match serde_json::from_value(transfers_val.clone()) {
                Ok(v) => v,
                Err(e) => {
                    return Self::missing(&request.id, &format!("invalid transfers array: {e}"));
                }
            };
        let atomic = request
            .arguments
            .get("atomic")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let Some(ledger) = self.query_executor.financial_ledger() else {
            return Self::type_error(&request.id, "financial ledger not attached");
        };
        match ledger.submit_transfer_batch(transfers, atomic) {
            Ok(report) => Self::json_ok(&request.id, report),
            Err(err) => Self::type_error(&request.id, err),
        }
    }

    fn handle_ledger_resolve_hold(
        &self,
        request: &ToolCallRequest,
        is_post: bool,
    ) -> ToolCallResponse {
        let Some(hold_id) = request.arguments.get("hold_id").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: hold_id");
        };
        let Some(idem) = request
            .arguments
            .get("idempotency_key")
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: idempotency_key");
        };
        let verb = if is_post { "POST" } else { "VOID" };
        let amt_clause = if is_post {
            request
                .arguments
                .get("capture_amount_minor")
                .and_then(|v| v.as_i64())
                .map(|a| format!(" AMOUNT {a}"))
                .unwrap_or_default()
        } else {
            String::new()
        };
        self.query_sql(
            &request.id,
            format!(
                "LEDGER {} HOLD '{}'{} IDEMPOTENCY KEY '{}'",
                verb,
                hold_id.replace('\'', "''"),
                amt_clause,
                idem.replace('\'', "''")
            ),
        )
    }

    fn handle_tenant_create(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(name) = request.arguments.get("name").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: name");
        };
        let mut quotas = TenantQuotas::default();
        if let Some(uj) = request
            .arguments
            .get("energy_budget_uj")
            .and_then(|v| v.as_u64())
        {
            // Recorded on the tenant for reporting. Creation itself always proceeds.
            quotas.energy_budget_uj = Some(uj);
        }
        match self.tenants.create_tenant(CreateTenantRequest {
            name: name.to_string(),
            quotas: Some(quotas),
        }) {
            Ok(info) => Self::json_ok(&request.id, info),
            Err(err) => Self::type_error(&request.id, err),
        }
    }

    fn handle_tenant_list(&self, request: &ToolCallRequest) -> ToolCallResponse {
        match self.tenants.list_tenants() {
            Ok(list) => Self::json_ok(&request.id, list),
            Err(err) => Self::type_error(&request.id, err),
        }
    }

    fn handle_memory_store(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(content) = request.arguments.get("content").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: content");
        };
        let mut metadata = std::collections::HashMap::new();
        if let Some(obj) = request
            .arguments
            .get("metadata")
            .and_then(|v| v.as_object())
        {
            for (k, v) in obj {
                let text = v
                    .as_str()
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| v.to_string());
                metadata.insert(k.clone(), text);
            }
        }
        let req = StoreMemoryRequest {
            content: content.to_string(),
            memory_type: request
                .arguments
                .get("memory_type")
                .and_then(|v| v.as_str())
                .unwrap_or("episodic")
                .to_string(),
            metadata,
            agent_id: request
                .arguments
                .get("agent_id")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
            decay_rate: None,
        };
        match self.memory.store(&req, "default") {
            Ok(id) => {
                ToolCallResponse::success(request.id.clone(), serde_json::json!({ "id": id }))
            }
            Err(err) => Self::type_error(&request.id, err),
        }
    }

    fn handle_memory_recall(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(query) = request.arguments.get("query").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: query");
        };
        let req = RecallMemoryRequest {
            query: query.to_string(),
            k: request
                .arguments
                .get("k")
                .and_then(|v| v.as_u64())
                .unwrap_or(5) as usize,
            time_range_hours: None,
            half_life_hours: request
                .arguments
                .get("half_life_hours")
                .and_then(|v| v.as_f64()),
            memory_type: request
                .arguments
                .get("memory_type")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
            agent_id: request
                .arguments
                .get("agent_id")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
        };
        match self.memory.recall(&req, "default") {
            Ok(hits) => Self::json_ok(&request.id, hits),
            Err(err) => Self::type_error(&request.id, err),
        }
    }

    fn handle_workflow_create(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(name) = request.arguments.get("name").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: name");
        };
        let Some(steps_val) = request.arguments.get("steps") else {
            return Self::missing(&request.id, "missing required parameter: steps");
        };
        let steps: Vec<WorkflowStep> = match serde_json::from_value(steps_val.clone()) {
            Ok(steps) => steps,
            Err(err) => {
                return Self::missing(
                    &request.id,
                    &format!("steps could not be decoded as workflow steps: {err}"),
                );
            }
        };
        // energy_budget_uj is reported back but not installed as a run() abort.
        let reported = request
            .arguments
            .get("energy_budget_uj")
            .and_then(|v| v.as_u64());
        match self
            .workflows
            .create_definition(name.to_string(), steps, None, None)
        {
            Ok(def) => {
                let mut value = serde_json::to_value(&def).unwrap_or(serde_json::json!({}));
                if let Some(obj) = value.as_object_mut() {
                    obj.insert(
                        "reported_energy_budget_uj".into(),
                        serde_json::json!(reported),
                    );
                    obj.insert("energy_enforced".into(), serde_json::Value::Bool(false));
                }
                ToolCallResponse::success(request.id.clone(), value)
            }
            Err(err) => Self::type_error(&request.id, err),
        }
    }

    fn handle_workflow_run(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(id) = request
            .arguments
            .get("workflow_id")
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: workflow_id");
        };
        match self.workflows.run(id) {
            Ok(instance) => Self::json_ok(&request.id, instance),
            Err(err) => Self::type_error(&request.id, err),
        }
    }

    fn handle_workflow_status(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(id) = request
            .arguments
            .get("instance_id")
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: instance_id");
        };
        match self.workflows.get_instance(id) {
            Ok(instance) => Self::json_ok(&request.id, instance),
            Err(err) => Self::type_error(&request.id, err),
        }
    }

    fn handle_queue_publish(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(topic) = request.arguments.get("topic").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: topic");
        };
        let Some(payload) = request.arguments.get("payload").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: payload");
        };
        match self.workflows.publish(topic, payload.to_string()) {
            Ok(message) => Self::json_ok(&request.id, message),
            Err(err) => Self::type_error(&request.id, err),
        }
    }

    fn handle_edge_pop_list(&self, request: &ToolCallRequest) -> ToolCallResponse {
        match self.edge.list() {
            Ok(pops) => Self::json_ok(&request.id, pops),
            Err(err) => Self::type_error(&request.id, err),
        }
    }

    fn handle_energy_budget(&self, request: &ToolCallRequest) -> ToolCallResponse {
        if let Some(uj) = request.arguments.get("budget_uj").and_then(|v| v.as_u64()) {
            self.reported_budget_uj.store(uj, Ordering::Relaxed);
        }
        let budget_uj = self.reported_budget_uj.load(Ordering::Relaxed);
        // One real CPU reduction so the receipt has measured joules. Not a gate.
        let receipt =
            crate::fabric::dispatch_sum(&[1.0], joule_db_energy::AlgorithmType::BTree, true);
        ToolCallResponse::success(
            request.id.clone(),
            serde_json::json!({
                "budget_uj": budget_uj,
                "enforced": false,
                "device": receipt.device,
                "joules": receipt.joules,
                "note": "energy budget is reported, not enforced",
            }),
        )
        .with_energy(receipt.joules)
    }

    fn handle_status(&self, request: &ToolCallRequest) -> ToolCallResponse {
        self.activity.touch();
        Self::json_ok(&request.id, self.activity.status())
    }

    /// Read an MCP resource URI against the live catalog and feature stores.
    ///
    /// Supported URIs:
    /// - `jouledb://tables`
    /// - `jouledb://tables/{table}`
    /// - `jouledb://energy`
    /// - `jouledb://timeseries`
    /// - `jouledb://timeseries/{metric}?start={ns}&end={ns}`
    pub fn read_resource(&self, uri: &str) -> ToolCallResponse {
        let (path, query) = match uri.split_once('?') {
            Some((path, query)) => (path, Some(query)),
            None => (uri, None),
        };
        if path == "jouledb://tables" {
            return self.query_sql(
                "resource",
                "SELECT table_name FROM information_schema.tables".into(),
            );
        }
        if let Some(table) = path.strip_prefix("jouledb://tables/") {
            let table = sanitize_identifier(table);
            if table.is_empty() {
                return ToolCallResponse::error(
                    "resource".into(),
                    McpError {
                        code: McpError::INVALID_PARAMS,
                        message: "table name is empty after sanitization".into(),
                        data: None,
                    },
                );
            }
            return self.query_sql(
                "resource",
                format!(
                    "SELECT column_name, data_type, ordinal_position FROM information_schema.columns WHERE table_name = '{table}'"
                ),
            );
        }
        if path == "jouledb://energy" {
            let req = ToolCallRequest {
                id: "resource".into(),
                tool: "db.energy".into(),
                arguments: Default::default(),
            };
            return self.handle_energy(&req);
        }
        if path == "jouledb://timeseries" {
            return self.query_sql("resource", "TSLIST".into());
        }
        if let Some(metric) = path.strip_prefix("jouledb://timeseries/") {
            let metric = sanitize_metric(metric);
            if metric.is_empty() {
                return ToolCallResponse::error(
                    "resource".into(),
                    McpError {
                        code: McpError::INVALID_PARAMS,
                        message: "metric name is empty".into(),
                        data: None,
                    },
                );
            }
            let query = query.unwrap_or("");
            let start = query_param(query, "start");
            let end = query_param(query, "end");
            match (start, end) {
                (Some(start), Some(end))
                    if start.parse::<i64>().is_ok() && end.parse::<i64>().is_ok() =>
                {
                    return self.query_sql("resource", format!("TSQUERY {metric} {start} {end}"));
                }
                _ => {
                    return ToolCallResponse::error(
                        "resource".into(),
                        McpError {
                            code: McpError::INVALID_PARAMS,
                            message: "jouledb://timeseries/{metric} requires integer start and end query parameters (nanoseconds)".into(),
                            data: None,
                        },
                    );
                }
            }
        }
        if let Some(domain) = path.strip_prefix("jouledb://ontology/powers/") {
            let domain = sanitize_identifier(domain);
            let bundle = self.kinetic_ontology.export_domain_power(&domain);
            return Self::json_ok("resource", bundle);
        }
        ToolCallResponse::error(
            "resource".into(),
            McpError {
                code: -32002,
                message: format!("resource not found: {uri}"),
                data: None,
            },
        )
    }

    fn handle_ontology_register_object(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let val = serde_json::Value::Object(
            request
                .arguments
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        );
        match serde_json::from_value::<crate::kinetic_ontology::OntologyObject>(val) {
            Ok(obj) => {
                let name = obj.object_type.clone();
                self.kinetic_ontology.register_object(obj);
                ToolCallResponse::success(
                    request.id.clone(),
                    serde_json::json!({ "ok": true, "object_type": name }),
                )
                .with_energy(0.000001)
            }
            Err(e) => Self::missing(&request.id, &format!("invalid OntologyObject: {e}")),
        }
    }

    fn handle_ontology_register_action(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let val = serde_json::Value::Object(
            request
                .arguments
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        );
        match serde_json::from_value::<crate::kinetic_ontology::KineticAction>(val) {
            Ok(act) => {
                let id = act.action_id.clone();
                match self.kinetic_ontology.register_action(act) {
                    Ok(specs) => ToolCallResponse::success(
                        request.id.clone(),
                        serde_json::json!({
                            "ok": true,
                            "action_id": id,
                            "compiled_preconditions": specs,
                        }),
                    )
                    .with_energy(0.000002),
                    Err(e) => Self::type_error(&request.id, e),
                }
            }
            Err(e) => Self::missing(&request.id, &format!("invalid KineticAction: {e}")),
        }
    }

    fn handle_ontology_execute_action(
        &self,
        request: &ToolCallRequest,
        override_action_id: Option<String>,
    ) -> ToolCallResponse {
        let action_id = match override_action_id.or_else(|| {
            request
                .arguments
                .get("action_id")
                .and_then(|v| v.as_str())
                .map(String::from)
        }) {
            Some(id) => id,
            None => return Self::missing(&request.id, "missing required parameter: action_id"),
        };
        let actor_id = request
            .arguments
            .get("actor_id")
            .and_then(|v| v.as_str())
            .unwrap_or("mcp-agent");
        let actor_roles: Vec<String> = request
            .arguments
            .get("actor_roles")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_else(|| vec!["admin".to_string(), "treasurer".to_string()]);
        let dry_run = request
            .arguments
            .get("dry_run_on_branch")
            .or_else(|| request.arguments.get("dry_run"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let args_map: std::collections::BTreeMap<String, serde_json::Value> = if let Some(sub) =
            request
                .arguments
                .get("arguments")
                .and_then(|v| v.as_object())
        {
            sub.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
        } else {
            request
                .arguments
                .iter()
                .filter(|(k, _)| {
                    !matches!(
                        k.as_str(),
                        "action_id" | "actor_id" | "actor_roles" | "dry_run_on_branch" | "dry_run"
                    )
                })
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect()
        };

        match self.kinetic_ontology.execute_action_with(
            self.query_executor.as_ref(),
            &action_id,
            actor_id,
            &actor_roles,
            &args_map,
            dry_run,
        ) {
            Ok(rec) => {
                let joules = (rec.estimated_energy_uj as f64) * 1e-6;
                Self::json_ok(&request.id, rec).with_energy(joules)
            }
            Err((_st, sqlstate, msg)) => {
                Self::type_error(&request.id, format!("[{sqlstate}] {msg}"))
            }
        }
    }

    fn handle_ontology_domain_power(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(domain) = request.arguments.get("domain").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: domain");
        };
        let bundle = self.kinetic_ontology.export_domain_power(domain);
        Self::json_ok(&request.id, bundle).with_energy(0.000001)
    }

    fn handle_sql_diagnose(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(sql) = request.arguments.get("sql").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: sql");
        };
        let rep = self
            .kinetic_ontology
            .diagnose_sql_with(self.query_executor.as_ref(), sql);
        Self::json_ok(&request.id, rep).with_energy(0.000001)
    }

    fn handle_router_rtk_compress(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(text) = request.arguments.get("text").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: text");
        };
        let rec = crate::joule_route::compress_context_rtk(text);
        Self::json_ok(&request.id, rec).with_energy(0.000001)
    }

    fn handle_router_rerank(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(query) = request.arguments.get("query").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: query");
        };
        let Some(docs_val) = request.arguments.get("documents") else {
            return Self::missing(&request.id, "missing required parameter: documents");
        };
        let docs: Vec<crate::joule_route::RerankDocInput> =
            match serde_json::from_value(docs_val.clone()) {
                Ok(d) => d,
                Err(e) => return Self::missing(&request.id, &format!("invalid documents: {e}")),
            };
        let model = request
            .arguments
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or("jouledb-rerank-v1");
        let top_n = request
            .arguments
            .get("top_n")
            .or_else(|| request.arguments.get("top_k"))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);
        let return_docs = request
            .arguments
            .get("return_documents")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let out = crate::joule_route::rerank_documents(model, query, &docs, top_n, return_docs);
        ToolCallResponse::success(request.id.clone(), out).with_energy(0.000003)
    }

    fn handle_compose_super_adapter_mcp(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let rows = request
            .arguments
            .get("rows")
            .and_then(|v| v.as_u64())
            .unwrap_or(64) as usize;
        let cols = request
            .arguments
            .get("cols")
            .and_then(|v| v.as_u64())
            .unwrap_or(64) as usize;
        let rank = request
            .arguments
            .get("rank")
            .and_then(|v| v.as_u64())
            .unwrap_or(16) as usize;
        let harnesses: Vec<String> = request
            .arguments
            .get("harnesses")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_else(|| {
                vec![
                    "opencode".to_string(),
                    "kiro".to_string(),
                    "hermes".to_string(),
                ]
            });
        let mut specialists = Vec::with_capacity(harnesses.len());
        for (i, h) in harnesses.iter().enumerate() {
            match joule_db_weights::harness_super_adapter::HarnessLoRAAdapter::initialized_for_harness(
                format!("mcp_{h}"),
                h.clone(),
                "model.layers.0.self_attn.q_proj.weight",
                rows,
                cols,
                rank,
                64.0,
                100 + i as u64,
            ) {
                Ok(a) => specialists.push(a),
                Err(e) => return Self::type_error(&request.id, e),
            }
        }
        match joule_db_weights::harness_super_adapter::compose_super_adapter(
            "mcp_super_adapter",
            &specialists,
            None,
            joule_db_weights::harness_super_adapter::SuperAdapterCombineMode::RankConcat,
            0.12,
        ) {
            Ok((_composed, receipt)) => Self::json_ok(&request.id, receipt).with_energy(0.000005),
            Err(e) => Self::type_error(&request.id, e),
        }
    }

    fn query_sql(&self, id: &str, sql: String) -> ToolCallResponse {
        let mut arguments = std::collections::HashMap::new();
        arguments.insert("sql".into(), serde_json::Value::String(sql));
        let request = ToolCallRequest {
            id: id.to_string(),
            tool: "db.query".into(),
            arguments,
        };
        self.handle_query(&request)
    }

    fn handle_describe_table(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(table) = request.arguments.get("table").and_then(|v| v.as_str()) else {
            return ToolCallResponse::error(
                request.id.clone(),
                McpError {
                    code: McpError::INVALID_PARAMS,
                    message: "missing required parameter: table".into(),
                    data: None,
                },
            );
        };
        let table = sanitize_identifier(table);
        self.query_sql(
            &request.id,
            format!(
                "SELECT column_name, data_type, ordinal_position FROM information_schema.columns WHERE table_name = '{table}'"
            ),
        )
    }

    fn handle_drop_table(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(table) = request.arguments.get("table").and_then(|v| v.as_str()) else {
            return ToolCallResponse::error(
                request.id.clone(),
                McpError {
                    code: McpError::INVALID_PARAMS,
                    message: "missing required parameter: table".into(),
                    data: None,
                },
            );
        };
        let table = sanitize_identifier(table);
        if table.is_empty() {
            return ToolCallResponse::error(
                request.id.clone(),
                McpError {
                    code: McpError::INVALID_PARAMS,
                    message: "table name is empty after sanitization".into(),
                    data: None,
                },
            );
        }
        self.query_sql(&request.id, format!("DROP TABLE {table}"))
    }

    fn handle_insert(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(table) = request.arguments.get("table").and_then(|v| v.as_str()) else {
            return ToolCallResponse::error(
                request.id.clone(),
                McpError {
                    code: McpError::INVALID_PARAMS,
                    message: "missing required parameter: table".into(),
                    data: None,
                },
            );
        };
        let Some(row) = request.arguments.get("row").and_then(|v| v.as_object()) else {
            return ToolCallResponse::error(
                request.id.clone(),
                McpError {
                    code: McpError::INVALID_PARAMS,
                    message: "missing required parameter: row".into(),
                    data: None,
                },
            );
        };
        let table = sanitize_identifier(table);
        if table.is_empty() || row.is_empty() {
            return ToolCallResponse::error(
                request.id.clone(),
                McpError {
                    code: McpError::INVALID_PARAMS,
                    message: "insert requires a table name and at least one column".into(),
                    data: None,
                },
            );
        }
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for (key, value) in row {
            let col = sanitize_identifier(key);
            if col.is_empty() {
                continue;
            }
            cols.push(col);
            vals.push(sql_literal(value));
        }
        if cols.is_empty() {
            return ToolCallResponse::error(
                request.id.clone(),
                McpError {
                    code: McpError::INVALID_PARAMS,
                    message: "row had no usable column names".into(),
                    data: None,
                },
            );
        }
        self.query_sql(
            &request.id,
            format!(
                "INSERT INTO {table} ({}) VALUES ({})",
                cols.join(", "),
                vals.join(", ")
            ),
        )
    }

    fn handle_world_fork(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(name) = request.arguments.get("name").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: name");
        };
        let parent = request
            .arguments
            .get("parent")
            .and_then(|v| v.as_str())
            .unwrap_or("main");
        let mut sql = format!(
            "FORK WORLD '{}' FROM '{}'",
            name.replace('\'', "''"),
            parent.replace('\'', "''")
        );
        if let Some(uj) = request
            .arguments
            .get("energy_budget_uj")
            .and_then(|v| v.as_u64())
        {
            sql.push_str(&format!(" ENERGY BUDGET {uj}"));
        }
        self.query_sql(&request.id, sql)
    }

    fn handle_world_vfs_write(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(path) = request.arguments.get("path").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: path");
        };
        let content = request
            .arguments
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let world = request
            .arguments
            .get("world")
            .and_then(|v| v.as_str())
            .unwrap_or("main");
        self.query_sql(
            &request.id,
            format!(
                "WORLD WRITE FILE '{}' CONTENT '{}' ON '{}'",
                path.replace('\'', "''"),
                content.replace('\'', "''"),
                world.replace('\'', "''")
            ),
        )
    }

    fn handle_world_diff(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(world) = request
            .arguments
            .get("world")
            .or_else(|| request.arguments.get("name"))
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: world");
        };
        self.query_sql(
            &request.id,
            format!("DIFF WORLD '{}'", world.replace('\'', "''")),
        )
    }

    fn handle_world_merge(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(world) = request
            .arguments
            .get("world")
            .or_else(|| request.arguments.get("name"))
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: world");
        };
        let allow_conflicts = request
            .arguments
            .get("allow_conflicts")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let mode = if allow_conflicts {
            "ALLOW CONFLICTS"
        } else {
            "STRICT"
        };
        self.query_sql(
            &request.id,
            format!("MERGE WORLD '{}' {mode}", world.replace('\'', "''")),
        )
    }

    fn handle_world_undo(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let world = request
            .arguments
            .get("world")
            .or_else(|| request.arguments.get("name"))
            .and_then(|v| v.as_str())
            .unwrap_or("main");
        self.query_sql(
            &request.id,
            format!("UNDO WORLD '{}'", world.replace('\'', "''")),
        )
    }

    fn handle_world_mount_nfs(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let port = request
            .arguments
            .get("port")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u16;
        self.query_sql(&request.id, format!("WORLD MOUNT NFS PORT {port}"))
    }

    fn handle_world_exec(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let world = request
            .arguments
            .get("world")
            .and_then(|v| v.as_str())
            .unwrap_or("main");
        let Some(cmd) = request
            .arguments
            .get("cmd")
            .or_else(|| request.arguments.get("program"))
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: cmd");
        };
        let mut sql = format!(
            "WORLD EXEC IN '{}' CMD '{}'",
            world.replace('\'', "''"),
            cmd.replace('\'', "''")
        );
        if let Some(args_arr) = request.arguments.get("args").and_then(|v| v.as_array()) {
            let strs: Vec<String> = args_arr
                .iter()
                .filter_map(|x| x.as_str().map(String::from))
                .collect();
            if let Ok(js) = serde_json::to_string(&strs) {
                sql.push_str(&format!(" ARGS '{}'", js.replace('\'', "''")));
            }
        }
        self.query_sql(&request.id, sql)
    }

    fn handle_world_webdav_info(&self, request: &ToolCallRequest) -> ToolCallResponse {
        self.query_sql(&request.id, "SHOW WORLD MOUNTS".into())
    }

    fn handle_world_snapshot(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let world = request
            .arguments
            .get("world")
            .and_then(|v| v.as_str())
            .unwrap_or("main");
        let Some(wasm_path) = request
            .arguments
            .get("wasm_path")
            .or_else(|| request.arguments.get("module"))
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: wasm_path");
        };
        let mut sql = format!(
            "WORLD SNAPSHOT IN '{}' MODULE '{}'",
            world.replace('\'', "''"),
            wasm_path.replace('\'', "''")
        );
        if let Some(tag) = request.arguments.get("tag").and_then(|v| v.as_str()) {
            sql.push_str(&format!(" TAG '{}'", tag.replace('\'', "''")));
        }
        self.query_sql(&request.id, sql)
    }

    fn handle_world_resume_snapshot(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(snapshot_id) = request
            .arguments
            .get("snapshot_id")
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: snapshot_id");
        };
        let mut sql = format!(
            "WORLD RESUME SNAPSHOT '{}'",
            snapshot_id.replace('\'', "''")
        );
        if let Some(world) = request.arguments.get("world").and_then(|v| v.as_str()) {
            sql.push_str(&format!(" IN '{}'", world.replace('\'', "''")));
        }
        if let Some(ep) = request.arguments.get("entrypoint").and_then(|v| v.as_str()) {
            sql.push_str(&format!(" ENTRYPOINT '{}'", ep.replace('\'', "''")));
        }
        self.query_sql(&request.id, sql)
    }

    fn handle_world_diff_snapshots(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(snap_a) = request
            .arguments
            .get("snapshot_a")
            .or_else(|| request.arguments.get("a"))
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: snapshot_a");
        };
        let Some(snap_b) = request
            .arguments
            .get("snapshot_b")
            .or_else(|| request.arguments.get("b"))
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: snapshot_b");
        };
        self.query_sql(
            &request.id,
            format!(
                "WORLD DIFF SNAPSHOT '{}' '{}'",
                snap_a.replace('\'', "''"),
                snap_b.replace('\'', "''")
            ),
        )
    }

    fn handle_world_verify_snapshot(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(snapshot_id) = request
            .arguments
            .get("snapshot_id")
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: snapshot_id");
        };
        let replay = request
            .arguments
            .get("replay")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let mut sql = format!(
            "WORLD VERIFY SNAPSHOT '{}'",
            snapshot_id.replace('\'', "''")
        );
        if replay {
            sql.push_str(" REPLAY");
        }
        if let Some(ep) = request.arguments.get("entrypoint").and_then(|v| v.as_str()) {
            sql.push_str(&format!(" ENTRYPOINT '{}'", ep.replace('\'', "''")));
        }
        self.query_sql(&request.id, sql)
    }

    fn handle_world_fanout_snapshot(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(snapshot_id) = request
            .arguments
            .get("snapshot_id")
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: snapshot_id");
        };
        let mut sql = format!(
            "WORLD FANOUT SNAPSHOT '{}'",
            snapshot_id.replace('\'', "''")
        );
        if let Some(cnt) = request.arguments.get("count").and_then(|v| v.as_u64()) {
            sql.push_str(&format!(" COUNT {cnt}"));
        }
        if let Some(bw) = request.arguments.get("base_world").and_then(|v| v.as_str()) {
            sql.push_str(&format!(" FROM '{}'", bw.replace('\'', "''")));
        }
        if let Some(pfx) = request
            .arguments
            .get("branch_prefix")
            .and_then(|v| v.as_str())
        {
            sql.push_str(&format!(" PREFIX '{}'", pfx.replace('\'', "''")));
        }
        if let Some(ep) = request.arguments.get("entrypoint").and_then(|v| v.as_str()) {
            sql.push_str(&format!(" ENTRYPOINT '{}'", ep.replace('\'', "''")));
        }
        if let Some(ba) = request.arguments.get("branch_args") {
            sql.push_str(&format!(
                " ARGS_JSON '{}'",
                ba.to_string().replace('\'', "''")
            ));
        }
        if let Some(tgt) = request.arguments.get("merge_into").and_then(|v| v.as_str()) {
            sql.push_str(&format!(" MERGE INTO '{}'", tgt.replace('\'', "''")));
        }
        if request
            .arguments
            .get("cleanup_branches")
            .and_then(|v| v.as_bool())
            == Some(false)
        {
            sql.push_str(" KEEP BRANCHES");
        }
        self.query_sql(&request.id, sql)
    }

    fn handle_world_prune_snapshots(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let mut sql = "WORLD PRUNE SNAPSHOTS".to_string();
        if let Some(w) = request.arguments.get("world").and_then(|v| v.as_str()) {
            sql.push_str(&format!(" FOR '{}'", w.replace('\'', "''")));
        }
        if let Some(keep) = request
            .arguments
            .get("keep_latest")
            .and_then(|v| v.as_u64())
        {
            sql.push_str(&format!(" KEEP {keep}"));
        }
        self.query_sql(&request.id, sql)
    }

    fn handle_world_tournament_snapshot(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(snapshot_id) = request
            .arguments
            .get("snapshot_id")
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: snapshot_id");
        };
        let Some(score_sql) = request.arguments.get("score_sql").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: score_sql");
        };
        let mut sql = format!(
            "WORLD TOURNAMENT SNAPSHOT '{}' SCORE SQL '{}'",
            snapshot_id.replace('\'', "''"),
            score_sql.replace('\'', "''")
        );
        if let Some(cnt) = request.arguments.get("count").and_then(|v| v.as_u64()) {
            sql.push_str(&format!(" COUNT {cnt}"));
        }
        if let Some(dir) = request.arguments.get("direction").and_then(|v| v.as_str()) {
            if dir.eq_ignore_ascii_case("minimize") || dir.eq_ignore_ascii_case("min") {
                sql.push_str(" MINIMIZE");
            } else {
                sql.push_str(" MAXIMIZE");
            }
        }
        if let Some(cap) = request
            .arguments
            .get("max_energy_uj")
            .and_then(|v| v.as_u64())
        {
            sql.push_str(&format!(" MAX ENERGY {cap}"));
        }
        if let Some(bw) = request.arguments.get("base_world").and_then(|v| v.as_str()) {
            sql.push_str(&format!(" FROM '{}'", bw.replace('\'', "''")));
        }
        if let Some(pfx) = request
            .arguments
            .get("branch_prefix")
            .and_then(|v| v.as_str())
        {
            sql.push_str(&format!(" PREFIX '{}'", pfx.replace('\'', "''")));
        }
        if let Some(ep) = request.arguments.get("entrypoint").and_then(|v| v.as_str()) {
            sql.push_str(&format!(" ENTRYPOINT '{}'", ep.replace('\'', "''")));
        }
        if let Some(ba) = request.arguments.get("branch_args") {
            sql.push_str(&format!(
                " ARGS_JSON '{}'",
                ba.to_string().replace('\'', "''")
            ));
        }
        if let Some(tgt) = request.arguments.get("merge_into").and_then(|v| v.as_str()) {
            sql.push_str(&format!(" MERGE WINNER INTO '{}'", tgt.replace('\'', "''")));
        }
        if request
            .arguments
            .get("keep_winner")
            .and_then(|v| v.as_bool())
            == Some(true)
        {
            sql.push_str(" KEEP WINNER");
        } else if request
            .arguments
            .get("cleanup_branches")
            .and_then(|v| v.as_bool())
            == Some(false)
        {
            sql.push_str(" KEEP WORLDS");
        }
        if let Some(tms) = request.arguments.get("timeout_ms").and_then(|v| v.as_u64()) {
            sql.push_str(&format!(" TIMEOUT_MS {tms}"));
        }
        self.query_sql(&request.id, sql)
    }

    fn handle_world_list_tournaments(&self, request: &ToolCallRequest) -> ToolCallResponse {
        self.query_sql(&request.id, "SHOW WORLD TOURNAMENTS".to_string())
    }

    fn handle_scholar_ingest_seam(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let seam = request
            .arguments
            .get("seam")
            .and_then(|v| v.as_str())
            .unwrap_or("scholar_ask");
        let kind_kw = match seam.to_ascii_lowercase().as_str() {
            "podcast_rss" | "rss" => "RSS",
            "webvtt" | "vtt" => "WEBVTT",
            "bilibili" | "bilibili_wild" => "BILIBILI",
            "openie_tv" | "tv" | "wai_tv" => "OPENIE_TV",
            "state" | "claim" | "claims" => "CLAIMS",
            _ => "SCHOLAR",
        };
        let raw_payload =
            if let Some(txt) = request.arguments.get("raw_text").and_then(|v| v.as_str()) {
                txt.to_string()
            } else if let Some(p) = request.arguments.get("payload") {
                p.to_string()
            } else {
                return Self::missing(
                    &request.id,
                    "missing required parameter: payload or raw_text",
                );
            };
        let mut sql = format!(
            "MORPHIC INGEST {kind_kw} '{}'",
            raw_payload.replace('\'', "''")
        );
        if let Some(w) = request
            .arguments
            .get("world")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
        {
            sql.push_str(&format!(" IN WORLD {}", w.replace('\'', "")));
        }
        self.query_sql(&request.id, sql)
    }

    fn handle_scholar_ingest_tv_seam(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(payload) = request
            .arguments
            .get("payload")
            .or_else(|| request.arguments.get("films"))
        else {
            return Self::missing(
                &request.id,
                "missing required parameter: payload (or films)",
            );
        };
        let normalized = if request.arguments.contains_key("films")
            && !request.arguments.contains_key("payload")
        {
            serde_json::json!({ "films": payload })
        } else {
            payload.clone()
        };
        let mut sql = format!(
            "MORPHIC INGEST OPENIE_TV '{}'",
            normalized.to_string().replace('\'', "''")
        );
        if let Some(w) = request
            .arguments
            .get("world")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
        {
            sql.push_str(&format!(" IN WORLD {}", w.replace('\'', "")));
        }
        self.query_sql(&request.id, sql)
    }

    fn handle_scholar_checkpoint_status(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let do_checkpoint = request
            .arguments
            .get("checkpoint")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if do_checkpoint {
            if let Some(p) = request
                .arguments
                .get("path")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
            {
                self.query_sql(
                    &request.id,
                    format!("MORPHIC CHECKPOINT '{}'", p.replace('\'', "''")),
                )
            } else {
                self.query_sql(&request.id, "MORPHIC CHECKPOINT".to_string())
            }
        } else {
            self.query_sql(&request.id, "SHOW MORPHIC STATUS".to_string())
        }
    }

    fn handle_scholar_distinguish(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(query_text) = request
            .arguments
            .get("query_text")
            .or_else(|| request.arguments.get("query"))
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: query_text");
        };
        let mut sql = format!("MORPHIC DISTINGUISH '{}'", query_text.replace('\'', "''"));
        if let Some(lim) = request.arguments.get("limit").and_then(|v| v.as_u64()) {
            sql.push_str(&format!(" LIMIT {lim}"));
        }
        if let Some(cal) = request
            .arguments
            .get("calibrate_iters")
            .and_then(|v| v.as_u64())
        {
            sql.push_str(&format!(" CALIBRATE {cal}"));
        }
        self.query_sql(&request.id, sql)
    }

    fn handle_scholar_list_receipts(&self, request: &ToolCallRequest) -> ToolCallResponse {
        self.query_sql(&request.id, "SHOW DISTINCTION RECEIPTS".to_string())
    }

    fn handle_morphic_distinguish_claims(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let args_val =
            serde_json::to_value(&request.arguments).unwrap_or_else(|_| serde_json::json!({}));
        match crate::scholar_morphic_routes::execute_five_axis_distinguish_claims(
            &self.five_axis_claims,
            &args_val,
        ) {
            Ok(val) => ToolCallResponse::success(request.id.clone(), val),
            Err(err) => Self::missing(&request.id, &err),
        }
    }

    fn handle_ledger_verify_ppd_receipt(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(cose_hex) = request
            .arguments
            .get("cose_sign1_hex")
            .or_else(|| request.arguments.get("envelope_hex"))
            .or_else(|| request.arguments.get("cose_hex"))
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: cose_sign1_hex");
        };
        let Some(vk_hex) = request
            .arguments
            .get("verifying_key_hex")
            .or_else(|| request.arguments.get("public_key_hex"))
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: verifying_key_hex");
        };

        match joule_db_ledger::verify_ppd_cose_sign1_hex(cose_hex, vk_hex) {
            Ok(verified) => match serde_json::to_value(verified) {
                Ok(v) => ToolCallResponse::success(request.id.clone(), v),
                Err(e) => Self::missing(&request.id, &format!("serialization error: {e}")),
            },
            Err(err) => Self::missing(&request.id, &err.to_string()),
        }
    }

    fn handle_scholar_verify_receipt(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(cose_hex) = request
            .arguments
            .get("cose_sign1_hex")
            .or_else(|| request.arguments.get("cose_hex"))
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: cose_sign1_hex");
        };
        let mut sql = format!("MORPHIC VERIFY '{}'", cose_hex.replace('\'', "''"));
        if let Some(vk) = request
            .arguments
            .get("verifying_key_hex")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
        {
            sql.push_str(&format!(" KEY '{}'", vk.replace('\'', "''")));
        }
        self.query_sql(&request.id, sql)
    }

    fn handle_world_put_chunked_blob(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let mode = request
            .arguments
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("put");
        let world = request
            .arguments
            .get("world")
            .and_then(|v| v.as_str())
            .unwrap_or("main");
        let Some(path) = request.arguments.get("path").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: path");
        };
        if mode.eq_ignore_ascii_case("read_range") {
            let offset = request
                .arguments
                .get("offset")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let length = request
                .arguments
                .get("length")
                .or_else(|| request.arguments.get("len"))
                .and_then(|v| v.as_u64())
                .unwrap_or(4096);
            return self.query_sql(
                &request.id,
                format!(
                    "WORLD READ RANGE '{}' IN '{}' OFFSET {} LENGTH {}",
                    path.replace('\'', "''"),
                    world.replace('\'', "''"),
                    offset,
                    length
                ),
            );
        }
        let mut sql = format!(
            "WORLD PUT BLOB '{}' IN '{}'",
            path.replace('\'', "''"),
            world.replace('\'', "''")
        );
        if let Some(b64) = request
            .arguments
            .get("content_base64")
            .and_then(|v| v.as_str())
        {
            sql.push_str(&format!(" BASE64 '{}'", b64.replace('\'', "''")));
        } else if let Some(txt) = request
            .arguments
            .get("content")
            .or_else(|| request.arguments.get("content_utf8"))
            .and_then(|v| v.as_str())
        {
            sql.push_str(&format!(" CONTENT '{}'", txt.replace('\'', "''")));
        }
        if let Some(lsz) = request
            .arguments
            .get("logical_size")
            .and_then(|v| v.as_u64())
        {
            sql.push_str(&format!(" LOGICAL_SIZE {lsz}"));
        }
        if let Some(st) = request.arguments.get("strategy").and_then(|v| v.as_str()) {
            sql.push_str(&format!(" CHUNKING '{}'", st.replace('\'', "''")));
        }
        if request
            .arguments
            .get("unmergeable")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            sql.push_str(" UNMERGEABLE");
        }
        self.query_sql(&request.id, sql)
    }

    fn handle_world_lock_asset(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let action = request
            .arguments
            .get("action")
            .and_then(|v| v.as_str())
            .unwrap_or("acquire");
        if action.eq_ignore_ascii_case("list") {
            return self.query_sql(&request.id, "SHOW WORLD LOCKS".to_string());
        }
        if action.eq_ignore_ascii_case("create_scope") {
            let Some(sc) = request.arguments.get("scope").and_then(|v| v.as_str()) else {
                return Self::missing(&request.id, "missing required parameter: scope");
            };
            return self.query_sql(
                &request.id,
                format!("WORLD CREATE SCOPE '{}'", sc.replace('\'', "''")),
            );
        }
        let world = request
            .arguments
            .get("world")
            .and_then(|v| v.as_str())
            .unwrap_or("main");
        let Some(path) = request.arguments.get("path").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: path");
        };
        if action.eq_ignore_ascii_case("release") || action.eq_ignore_ascii_case("unlock") {
            let mut sql = format!(
                "WORLD UNLOCK '{}' IN '{}'",
                path.replace('\'', "''"),
                world.replace('\'', "''")
            );
            if request
                .arguments
                .get("force")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            {
                sql.push_str(" FORCE");
            }
            return self.query_sql(&request.id, sql);
        }
        let actor = request
            .arguments
            .get("actor")
            .and_then(|v| v.as_str())
            .unwrap_or("mcp-agent");
        let mut sql = format!(
            "WORLD LOCK '{}' IN '{}' ACTOR '{}'",
            path.replace('\'', "''"),
            world.replace('\'', "''"),
            actor.replace('\'', "''")
        );
        if let Some(ttl) = request.arguments.get("ttl_ms").and_then(|v| v.as_u64()) {
            sql.push_str(&format!(" TTL_MS {ttl}"));
        }
        self.query_sql(&request.id, sql)
    }

    fn handle_world_obliterate(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(selector) = request
            .arguments
            .get("selector")
            .or_else(|| request.arguments.get("path"))
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: selector");
        };
        let world = request
            .arguments
            .get("world")
            .and_then(|v| v.as_str())
            .unwrap_or("main");
        let mut sql = format!(
            "WORLD OBLITERATE '{}' IN '{}'",
            selector.replace('\'', "''"),
            world.replace('\'', "''")
        );
        if request
            .arguments
            .get("dry_run")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            sql.push_str(" DRY RUN");
        }
        if request
            .arguments
            .get("force")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            sql.push_str(" FORCE");
        }
        self.query_sql(&request.id, sql)
    }

    fn handle_world_compose_tree(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let kind = request
            .arguments
            .get("kind")
            .and_then(|v| v.as_str())
            .unwrap_or("link");
        let world = request
            .arguments
            .get("world")
            .and_then(|v| v.as_str())
            .unwrap_or("main");
        match kind.to_ascii_lowercase().as_str() {
            "view" => {
                let rules_str =
                    if let Some(arr) = request.arguments.get("rules").and_then(|v| v.as_array()) {
                        arr.iter()
                            .filter_map(|x| x.as_str())
                            .collect::<Vec<_>>()
                            .join("\n")
                    } else {
                        request
                            .arguments
                            .get("rules")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string()
                    };
                self.query_sql(
                    &request.id,
                    format!(
                        "WORLD VIEW IN '{}' RULES '{}'",
                        world.replace('\'', "''"),
                        rules_str.replace('\'', "''")
                    ),
                )
            }
            "layer" => {
                let Some(mount) = request
                    .arguments
                    .get("mount_prefix")
                    .and_then(|v| v.as_str())
                else {
                    return Self::missing(&request.id, "missing required parameter: mount_prefix");
                };
                let Some(src_w) = request
                    .arguments
                    .get("source_world")
                    .and_then(|v| v.as_str())
                else {
                    return Self::missing(&request.id, "missing required parameter: source_world");
                };
                let src_p = request
                    .arguments
                    .get("source_prefix")
                    .and_then(|v| v.as_str())
                    .unwrap_or("/");
                self.query_sql(
                    &request.id,
                    format!(
                        "WORLD LAYER '{}' IN '{}' FROM '{}' SOURCE '{}'",
                        mount.replace('\'', "''"),
                        world.replace('\'', "''"),
                        src_w.replace('\'', "''"),
                        src_p.replace('\'', "''")
                    ),
                )
            }
            _ => {
                let Some(mount) = request
                    .arguments
                    .get("mount_prefix")
                    .and_then(|v| v.as_str())
                else {
                    return Self::missing(&request.id, "missing required parameter: mount_prefix");
                };
                let Some(tgt_w) = request
                    .arguments
                    .get("target_world")
                    .and_then(|v| v.as_str())
                else {
                    return Self::missing(&request.id, "missing required parameter: target_world");
                };
                let src_p = request
                    .arguments
                    .get("source_prefix")
                    .and_then(|v| v.as_str())
                    .unwrap_or("/");
                self.query_sql(
                    &request.id,
                    format!(
                        "WORLD LINK '{}' IN '{}' TO '{}' SOURCE '{}'",
                        mount.replace('\'', "''"),
                        world.replace('\'', "''"),
                        tgt_w.replace('\'', "''"),
                        src_p.replace('\'', "''")
                    ),
                )
            }
        }
    }

    fn handle_world_partition_fork(&self, request: &ToolCallRequest) -> ToolCallResponse {
        if let Some(pf) = request
            .arguments
            .get("checkpoint_packfile")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
        {
            return self.query_sql(
                &request.id,
                format!("WORLD CHECKPOINT FRAGMENTS '{}'", pf.replace('\'', "''")),
            );
        }
        let Some(src_p) = request
            .arguments
            .get("src_partition")
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: src_partition");
        };
        let Some(dst_p) = request
            .arguments
            .get("dst_partition")
            .and_then(|v| v.as_str())
        else {
            return Self::missing(&request.id, "missing required parameter: dst_partition");
        };
        self.query_sql(
            &request.id,
            format!(
                "WORLD PARTITION FORK '{}' TO '{}'",
                src_p.replace('\'', "''"),
                dst_p.replace('\'', "''")
            ),
        )
    }

    fn handle_world_ingest_lore_seam(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let world = request
            .arguments
            .get("world")
            .and_then(|v| v.as_str())
            .unwrap_or("main");
        if request
            .arguments
            .get("prefetch")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            return self.query_sql(
                &request.id,
                format!("WORLD PREFETCH IN '{}'", world.replace('\'', "''")),
            );
        }
        let packet_val = request
            .arguments
            .get("packet")
            .cloned()
            .unwrap_or_else(|| serde_json::to_value(&request.arguments).unwrap_or_default());
        self.query_sql(
            &request.id,
            format!(
                "WORLD IMPORT LORE '{}' IN '{}'",
                packet_val.to_string().replace('\'', "''"),
                world.replace('\'', "''")
            ),
        )
    }

    fn handle_world_index_binary_media(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let world = request
            .arguments
            .get("world")
            .and_then(|v| v.as_str())
            .unwrap_or("main");
        let prefix = request
            .arguments
            .get("path_prefix")
            .and_then(|v| v.as_str())
            .unwrap_or("/");
        let window_ms = request
            .arguments
            .get("audio_window_ms")
            .and_then(|v| v.as_u64())
            .unwrap_or(1000);
        let max_spans = request
            .arguments
            .get("max_spans_per_file")
            .and_then(|v| v.as_u64())
            .unwrap_or(256);
        if let Some(wrt) = self.query_executor.world_runtime() {
            let scholar = self.query_executor.scholar_morphic_runtime();
            let req = crate::binary_media_cas::BinaryMediaIndexRequest {
                path_prefix: Some(prefix.to_string()),
                audio_window_ms: Some(window_ms),
                max_spans_per_file: Some(max_spans as usize),
                ingest_morphic: request
                    .arguments
                    .get("ingest_morphic")
                    .and_then(|v| v.as_bool()),
                channel_owner: request
                    .arguments
                    .get("channel_owner")
                    .and_then(|v| v.as_str())
                    .map(String::from),
            };
            return match crate::binary_media_cas::index_world_binary_media(
                &wrt,
                scholar.as_deref(),
                world,
                &req,
            ) {
                Ok(receipt) => ToolCallResponse::success(
                    request.id.clone(),
                    serde_json::to_value(receipt).unwrap_or_default(),
                )
                .with_energy(0.0005),
                Err(e) => ToolCallResponse::error(
                    request.id.clone(),
                    McpError {
                        code: McpError::INTERNAL_ERROR,
                        message: e.message,
                        data: None,
                    },
                ),
            };
        }
        self.query_sql(
            &request.id,
            format!(
                "WORLD INDEX MEDIA PREFIX '{}' WINDOW_MS {} MAX_SPANS {} IN '{}'",
                prefix.replace('\'', "''"),
                window_ms,
                max_spans,
                world.replace('\'', "''")
            ),
        )
    }

    fn handle_world_list_media_spans(&self, request: &ToolCallRequest) -> ToolCallResponse {
        if let Some(world) = request.arguments.get("world").and_then(|v| v.as_str()) {
            self.query_sql(
                &request.id,
                format!(
                    "SELECT * FROM sys_world_media_spans WHERE world = '{}'",
                    world.replace('\'', "''")
                ),
            )
        } else {
            self.query_sql(
                &request.id,
                "SELECT * FROM sys_world_media_spans".to_string(),
            )
        }
    }

    fn handle_scholar_ingest_batch_fast(&self, request: &ToolCallRequest) -> ToolCallResponse {
        if let Some(scholar) = self.query_executor.scholar_morphic_runtime() {
            let world_opt = request
                .arguments
                .get("world")
                .and_then(|v| v.as_str())
                .map(String::from);
            let claims_val = request
                .arguments
                .get("claims")
                .cloned()
                .unwrap_or_else(|| serde_json::json!([]));
            let claims: Vec<joule_db_amorphic::morphic_distinction::MorphicClaimInput> =
                serde_json::from_value(claims_val).unwrap_or_default();
            let http_req = crate::scholar_morphic_routes::ScholarIngestHttpRequest {
                seam: "claims".to_string(),
                world: world_opt,
                payload: None,
                raw_text: None,
                media_id: None,
                base_uri: None,
                channel_owner: None,
                media_duration_ms: None,
                claims,
            };
            return match scholar.ingest_json_dispatch(&http_req) {
                Ok(rep) => ToolCallResponse::success(
                    request.id.clone(),
                    serde_json::to_value(rep).unwrap_or_default(),
                )
                .with_energy(0.0004),
                Err(msg) => ToolCallResponse::error(
                    request.id.clone(),
                    McpError {
                        code: McpError::INVALID_PARAMS,
                        message: msg,
                        data: None,
                    },
                ),
            };
        }
        self.handle_scholar_ingest_seam(request)
    }

    fn handle_world_inspect_binary_header(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(path) = request.arguments.get("path").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: path");
        };
        let world = request
            .arguments
            .get("world")
            .and_then(|v| v.as_str())
            .unwrap_or("main");
        if let Some(wrt) = self.query_executor.world_runtime() {
            return match crate::binary_media_cas::inspect_world_binary_header(&wrt, world, path) {
                Ok(val) => ToolCallResponse::success(request.id.clone(), val).with_energy(0.00012),
                Err(e) => ToolCallResponse::error(
                    request.id.clone(),
                    McpError {
                        code: McpError::INTERNAL_ERROR,
                        message: e.message,
                        data: None,
                    },
                ),
            };
        }
        self.query_sql(
            &request.id,
            format!(
                "SELECT * FROM sys_world_media_spans WHERE world = '{}' AND path = '{}'",
                world.replace('\'', "''"),
                path.replace('\'', "''")
            ),
        )
    }

    fn handle_world_list_binary_formats(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let catalog = crate::binary_media_cas::list_supported_binary_formats();
        ToolCallResponse::success(request.id.clone(), catalog).with_energy(0.00001)
    }

    fn handle_world_inspect_package_spans(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(path) = request.arguments.get("path").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: path");
        };
        let world = request
            .arguments
            .get("world")
            .and_then(|v| v.as_str())
            .unwrap_or("main");
        let max_spans = request
            .arguments
            .get("max_spans")
            .and_then(|v| v.as_u64())
            .unwrap_or(64)
            .clamp(1, 4096) as usize;
        if let Some(wrt) = self.query_executor.world_runtime() {
            return match crate::binary_media_cas::inspect_world_binary_header(&wrt, world, path) {
                Ok(mut val) => {
                    if let Some(obj) = val.as_object_mut()
                        && let Some(arr) = obj.get_mut("spans").and_then(|s| s.as_array_mut())
                        && arr.len() > max_spans
                    {
                        arr.truncate(max_spans);
                    }
                    ToolCallResponse::success(request.id.clone(), val).with_energy(0.00012)
                }
                Err(e) => ToolCallResponse::error(
                    request.id.clone(),
                    McpError {
                        code: McpError::INTERNAL_ERROR,
                        message: e.message,
                        data: None,
                    },
                ),
            };
        }
        self.query_sql(
            &request.id,
            format!(
                "SELECT * FROM sys_world_media_spans WHERE world = '{}' AND path = '{}' LIMIT {max_spans}",
                world.replace('\'', "''"),
                path.replace('\'', "''")
            ),
        )
    }

    fn handle_vector_extended_rabitq_search(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(table) = request.arguments.get("table").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: table");
        };
        let Some(query) = request.arguments.get("query").and_then(|v| v.as_array()) else {
            return Self::missing(&request.id, "missing required parameter: query");
        };
        let col = request
            .arguments
            .get("column")
            .and_then(|v| v.as_str())
            .unwrap_or("embedding");
        let bits = match request.arguments.get("bits").and_then(|v| v.as_u64()).unwrap_or(4) {
            1 => 1u8,
            2 | 3 => 2u8,
            4..=6 => 4u8,
            _ => 8u8,
        };
        let ensure_index = request
            .arguments
            .get("ensure_index")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let k = request
            .arguments
            .get("k")
            .and_then(|v| v.as_u64())
            .unwrap_or(10)
            .clamp(1, 1024);
        let safe_table = sanitize_identifier(table);
        let safe_col = sanitize_identifier(col);
        if ensure_index {
            let idx_name = format!("idx_{safe_table}_{safe_col}_exrq{bits}");
            let _ = self.query_executor.execute(&crate::query::QueryRequest {
                sql: format!(
                    "CREATE INDEX IF NOT EXISTS {idx_name} ON {safe_table} USING extended_rabitq ({safe_col}) WITH (bits = {bits})"
                ),
                ..Default::default()
            });
        }
        let literal = query
            .iter()
            .map(|v| {
                v.as_f64()
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| "0".into())
            })
            .collect::<Vec<_>>()
            .join(",");
        let where_sql = request
            .arguments
            .get("where_clause")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.contains(';'));
        let sql = if let Some(pred) = where_sql {
            format!(
                "SELECT * FROM {safe_table} WHERE {pred} ORDER BY {safe_col} <=> '[{literal}]' LIMIT {k}"
            )
        } else {
            format!("SELECT * FROM {safe_table} ORDER BY {safe_col} <=> '[{literal}]' LIMIT {k}")
        };
        let mut resp = self.query_sql(&request.id, sql);
        if let Some(serde_json::Value::Object(ref mut obj)) = resp.result {
            obj.insert("extended_rabitq_bits".into(), serde_json::json!(bits));
        }
        resp
    }

    fn handle_semantic_lotus_cascade(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(query) = request.arguments.get("query").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: query");
        };
        let tau_low = request
            .arguments
            .get("tau_low")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.18)
            .clamp(0.0, 0.99);
        let tau_high = request
            .arguments
            .get("tau_high")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.68)
            .clamp(tau_low + 0.01, 1.0);
        let top_k = request
            .arguments
            .get("top_k")
            .and_then(|v| v.as_u64())
            .unwrap_or(16)
            .clamp(1, 2048) as usize;
        if let Some(cands) = request.arguments.get("candidates").and_then(|v| v.as_array())
            && !cands.is_empty()
        {
            let mut pairs = Vec::with_capacity(cands.len());
            for (idx, item) in cands.iter().enumerate() {
                if let Some(obj) = item.as_object() {
                    let cid = obj
                        .get("id")
                        .and_then(|v| v.as_str())
                        .map(String::from)
                        .unwrap_or_else(|| idx.to_string());
                    let txt = obj
                        .get("text")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .to_string();
                    pairs.push((cid, txt));
                }
            }
            let receipt = joule_db_query::semantic_cascade::lotus_confidence_cascade(
                &pairs,
                query,
                tau_low,
                tau_high,
                top_k,
            );
            let joules = (receipt.estimated_joules_uj as f64) * 1e-6;
            return ToolCallResponse::success(
                request.id.clone(),
                serde_json::to_value(receipt).unwrap_or(serde_json::Value::Null),
            )
            .with_energy(joules);
        }
        let Some(table) = request.arguments.get("table").and_then(|v| v.as_str()) else {
            return Self::missing(
                &request.id,
                "provide either `table` or non-empty `candidates`",
            );
        };
        let col = request
            .arguments
            .get("column")
            .and_then(|v| v.as_str())
            .unwrap_or("body");
        let safe_table = sanitize_identifier(table);
        let safe_col = sanitize_identifier(col);
        let safe_q = query.replace('\'', "''");
        self.query_sql(
            &request.id,
            format!(
                "SELECT * FROM SEM_CASCADE('{safe_table}', '{safe_col}', '{safe_q}', {tau_low}, {tau_high}, {top_k})"
            ),
        )
    }

    fn handle_query_free_join_exec(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(spec) = request.arguments.get("spec").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: spec");
        };
        let atoms = match joule_db_query::free_join::parse_free_join_spec(spec) {
            Ok(a) => a,
            Err(msg) => {
                return ToolCallResponse::error(
                    request.id.clone(),
                    McpError {
                        code: McpError::INVALID_PARAMS,
                        message: msg,
                        data: None,
                    },
                );
            }
        };
        let max_rows = request
            .arguments
            .get("max_rows")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(1_000);
        let output_vars: Option<Vec<String>> = request
            .arguments
            .get("output_vars")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            });

        if let Some(rel_arr) = request.arguments.get("relations").and_then(|v| v.as_array())
            && !rel_arr.is_empty()
        {
            let mut fj_rels = Vec::with_capacity(rel_arr.len());
            for item in rel_arr {
                let Some(obj) = item.as_object() else {
                    continue;
                };
                let Some(name) = obj.get("name").and_then(|v| v.as_str()) else {
                    continue;
                };
                let rows_json = obj
                    .get("rows")
                    .and_then(|v| v.as_array())
                    .cloned()
                    .unwrap_or_default();
                let mut rows_i64 = Vec::with_capacity(rows_json.len());
                for rj in &rows_json {
                    if let Some(rarr) = rj.as_array() {
                        let tup: Vec<i64> = rarr.iter().filter_map(|x| x.as_i64()).collect();
                        if !tup.is_empty() {
                            rows_i64.push(tup);
                        }
                    }
                }
                let arity = obj
                    .get("arity")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .unwrap_or_else(|| rows_i64.first().map_or(2, Vec::len));
                fj_rels.push(joule_db_query::free_join::FreeJoinRelation::from_rows(
                    name, arity, &rows_i64,
                ));
            }
            return match joule_db_query::free_join::execute_free_join(
                &atoms,
                &fj_rels,
                output_vars.as_deref(),
                Some(max_rows),
            ) {
                Ok(receipt) => ToolCallResponse::success(
                    request.id.clone(),
                    serde_json::to_value(receipt).unwrap_or(serde_json::Value::Null),
                ),
                Err(msg) => ToolCallResponse::error(
                    request.id.clone(),
                    McpError {
                        code: McpError::INTERNAL_ERROR,
                        message: msg,
                        data: None,
                    },
                ),
            };
        }

        let safe_spec = spec.replace('\'', "''");
        self.query_sql(
            &request.id,
            format!("SELECT * FROM FREE_JOIN('{safe_spec}', {})", max_rows.max(1)),
        )
    }

    fn handle_semantic_palimpzest_plan(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let mut preds: Vec<joule_db_query::palimpzest::SemanticPredicateSpec> = request
            .arguments
            .get("predicates")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        if preds.is_empty()
            && let Some(q) = request.arguments.get("query").and_then(|v| v.as_str())
        {
            preds = joule_db_query::palimpzest::parse_semantic_predicates(q, 0.30);
        }
        if preds.is_empty() {
            return Self::missing(
                &request.id,
                "provide `query` or non-empty `predicates` array",
            );
        }

        let pairs: Vec<(String, String)> = if let Some(cands) =
            request.arguments.get("candidates").and_then(|v| v.as_array())
            && !cands.is_empty()
        {
            let mut v = Vec::with_capacity(cands.len());
            for (idx, item) in cands.iter().enumerate() {
                if let Some(obj) = item.as_object() {
                    let cid = obj
                        .get("id")
                        .and_then(|x| x.as_str())
                        .map(String::from)
                        .unwrap_or_else(|| idx.to_string());
                    let txt = obj
                        .get("text")
                        .and_then(|x| x.as_str())
                        .unwrap_or_default()
                        .to_string();
                    v.push((cid, txt));
                }
            }
            v
        } else if let Some(table) = request.arguments.get("table").and_then(|v| v.as_str()) {
            let safe_tbl = sanitize_identifier(table);
            let col = request
                .arguments
                .get("column")
                .and_then(|v| v.as_str())
                .unwrap_or("body");
            let sub = self.query_executor.execute(&crate::query::QueryRequest {
                sql: format!("SELECT * FROM {safe_tbl}"),
                ..Default::default()
            });
            let resp = match sub {
                Ok(r) => r,
                Err(e) => {
                    return ToolCallResponse::error(
                        request.id.clone(),
                        McpError {
                            code: McpError::INTERNAL_ERROR,
                            message: e.message,
                            data: None,
                        },
                    );
                }
            };
            let Some(t_idx) = resp
                .columns
                .iter()
                .position(|c| c.eq_ignore_ascii_case(col))
            else {
                return Self::missing(
                    &request.id,
                    &format!("column '{col}' not found in '{safe_tbl}'"),
                );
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
            return Self::missing(
                &request.id,
                "provide either `table` or non-empty `candidates`",
            );
        };

        let plan_req = joule_db_query::palimpzest::PalimpzestPlanRequest {
            predicates: preds,
            relational_selectivity: request
                .arguments
                .get("relational_selectivity")
                .and_then(|v| v.as_f64()),
            min_quality: request
                .arguments
                .get("min_quality")
                .and_then(|v| v.as_f64()),
            max_energy_uj: request
                .arguments
                .get("max_energy_uj")
                .and_then(|v| v.as_f64()),
            max_latency_ms: request
                .arguments
                .get("max_latency_ms")
                .and_then(|v| v.as_f64()),
            policy: request
                .arguments
                .get("policy")
                .and_then(|v| v.as_str())
                .map(String::from),
            top_k: request
                .arguments
                .get("top_k")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize),
        };

        match joule_db_query::palimpzest::plan_and_execute_palimpzest(&pairs, &plan_req) {
            Ok(receipt) => {
                let joules = receipt.selected_expected_energy_uj * 1e-6;
                ToolCallResponse::success(
                    request.id.clone(),
                    serde_json::to_value(receipt).unwrap_or(serde_json::Value::Null),
                )
                .with_energy(joules)
            }
            Err(msg) => ToolCallResponse::error(
                request.id.clone(),
                McpError {
                    code: McpError::INTERNAL_ERROR,
                    message: msg,
                    data: None,
                },
            ),
        }
    }

    fn handle_db_oltp_combiner_stats(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let stats = self.query_executor.oltp_combiner_stats().unwrap_or_default();
        ToolCallResponse::success(
            request.id.clone(),
            serde_json::json!({
                "ok": true,
                "combiner": stats,
            }),
        )
    }

    fn handle_vector_acorn_rabitq_upsert(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(index_name) = request.arguments.get("index").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `index`");
        };
        let Some(nodes_val) = request.arguments.get("nodes") else {
            return Self::missing(&request.id, "missing required array `nodes`");
        };
        let Ok(nodes) = serde_json::from_value::<
            Vec<joule_db_query::acorn_rabitq::AcornRabitqNode>,
        >(nodes_val.clone()) else {
            return Self::missing(&request.id, "invalid `nodes` array for ACORN-RaBitQ");
        };
        let Some(rt) = self.query_executor.sota_frontier_runtime() else {
            return Self::missing(&request.id, "SotaFrontierRuntime unavailable");
        };
        let inferred_dim = request
            .arguments
            .get("dim")
            .and_then(|v| v.as_u64())
            .map(|d| d as usize)
            .or_else(|| nodes.first().map(|n| n.vector.len()))
            .unwrap_or(16)
            .max(4);
        let ex_bits = request
            .arguments
            .get("ex_bits")
            .and_then(|v| v.as_u64())
            .map(|b| b as u8)
            .unwrap_or(2);
        let max_deg = request
            .arguments
            .get("max_degree")
            .and_then(|v| v.as_u64())
            .map(|d| d as usize)
            .unwrap_or(24);
        let exact_rerank = request
            .arguments
            .get("exact_rerank")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let mut wreg = rt.acorn_rabitq.write().unwrap_or_else(|p| p.into_inner());
        let total_nodes = if let Some(existing) = wreg.get_mut(index_name) {
            for n in nodes {
                existing.upsert(n);
            }
            existing.len()
        } else {
            let mut cfg = joule_db_query::acorn_rabitq::AcornRabitqConfig::new(inferred_dim);
            cfg.ex_bits = ex_bits;
            cfg.max_degree = max_deg;
            cfg.exact_rerank = exact_rerank;
            let built = joule_db_query::acorn_rabitq::AcornRabitqIndex::build_batch(cfg, nodes);
            let n_len = built.len();
            wreg.insert(index_name.to_string(), built);
            n_len
        };
        ToolCallResponse::success(
            request.id.clone(),
            serde_json::json!({
                "ok": true,
                "index": index_name,
                "total_nodes": total_nodes,
                "dim": inferred_dim,
                "ex_bits": ex_bits,
            }),
        )
    }

    fn handle_vector_acorn_rabitq_search(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(index_name) = request.arguments.get("index").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `index`");
        };
        let Some(q_arr) = request.arguments.get("query").and_then(|v| v.as_array()) else {
            return Self::missing(&request.id, "missing required float array `query`");
        };
        let q_vec: Vec<f32> = q_arr
            .iter()
            .filter_map(|x| x.as_f64().map(|f| f as f32))
            .collect();
        if q_vec.is_empty() {
            return Self::missing(&request.id, "`query` vector must not be empty");
        }
        let Some(rt) = self.query_executor.sota_frontier_runtime() else {
            return Self::missing(&request.id, "SotaFrontierRuntime unavailable");
        };
        let mut preds: Vec<joule_db_query::acorn_rabitq::AttributePredicate> = request
            .arguments
            .get("predicates")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        if let Some(fs) = request.arguments.get("filter").and_then(|v| v.as_str()) {
            preds.extend(joule_db_query::acorn_rabitq::AttributePredicate::parse_filter_spec(fs));
        }
        let top_k = request
            .arguments
            .get("top_k")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(10)
            .clamp(1, 1_000);
        let ef_search = request
            .arguments
            .get("ef_search")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or_else(|| top_k.saturating_mul(6).max(32));

        let rreg = rt.acorn_rabitq.read().unwrap_or_else(|p| p.into_inner());
        let Some(idx) = rreg.get(index_name) else {
            return Self::missing(
                &request.id,
                &format!("ACORN-RaBitQ index '{index_name}' not found"),
            );
        };
        let report = idx.search(&q_vec, &preds, top_k, ef_search);
        ToolCallResponse::success(
            request.id.clone(),
            serde_json::json!({
                "ok": true,
                "index": index_name,
                "report": report,
            }),
        )
    }

    fn handle_graph_ppr_incremental_init(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(session_name) = request.arguments.get("session").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `session`");
        };
        let Some(rt) = self.query_executor.sota_frontier_runtime() else {
            return Self::missing(&request.id, "SotaFrontierRuntime unavailable");
        };
        let nodes: Vec<u64> = request
            .arguments
            .get("nodes")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let raw_edges: Vec<[u64; 2]> = request
            .arguments
            .get("edges")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let edges: Vec<(u64, u64)> = raw_edges.into_iter().map(|[u, v]| (u, v)).collect();
        let mut seed_weights = std::collections::BTreeMap::new();
        if let Some(obj) = request
            .arguments
            .get("seed_weights")
            .and_then(|v| v.as_object())
        {
            for (k, val) in obj {
                if let (Ok(nid), Some(w)) = (k.parse::<u64>(), val.as_f64()) {
                    seed_weights.insert(nid, w);
                }
            }
        }
        let damping = request
            .arguments
            .get("damping")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.85);
        let epsilon = request
            .arguments
            .get("epsilon")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-7);
        let top_k = request
            .arguments
            .get("top_k")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(10)
            .clamp(1, 1_000);

        let sess = joule_db_query::acorn_rabitq::IncrementalPprSession::new(
            &nodes,
            &edges,
            &seed_weights,
            damping,
            epsilon,
        );
        let top = sess.top_k(top_k);
        let l1_err = sess.verify_l1_against_exact(80);
        let mut wreg = rt.incremental_ppr.write().unwrap_or_else(|p| p.into_inner());
        wreg.insert(session_name.to_string(), sess);
        ToolCallResponse::success(
            request.id.clone(),
            serde_json::json!({
                "ok": true,
                "session": session_name,
                "l1_error_vs_exact_power_iter": l1_err,
                "top_nodes": top,
            }),
        )
    }

    fn handle_graph_ppr_incremental_delta(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(session_name) = request.arguments.get("session").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `session`");
        };
        let Some(rt) = self.query_executor.sota_frontier_runtime() else {
            return Self::missing(&request.id, "SotaFrontierRuntime unavailable");
        };
        let added_raw: Vec<[u64; 2]> = request
            .arguments
            .get("added_edges")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let removed_raw: Vec<[u64; 2]> = request
            .arguments
            .get("removed_edges")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let added: Vec<(u64, u64)> = added_raw.into_iter().map(|[u, v]| (u, v)).collect();
        let removed: Vec<(u64, u64)> = removed_raw.into_iter().map(|[u, v]| (u, v)).collect();
        let top_k = request
            .arguments
            .get("top_k")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(10)
            .clamp(1, 1_000);

        let mut wreg = rt.incremental_ppr.write().unwrap_or_else(|p| p.into_inner());
        let Some(sess) = wreg.get_mut(session_name) else {
            return Self::missing(
                &request.id,
                &format!("Incremental PPR session '{session_name}' not found"),
            );
        };
        let receipt = sess.apply_edge_deltas(&added, &removed, top_k);
        let do_verify = request
            .arguments
            .get("verify_exact")
            .and_then(|v| v.as_bool())
            .unwrap_or(receipt.node_count <= 512);
        let l1_err = if do_verify {
            Some(sess.verify_l1_against_exact(80))
        } else {
            None
        };
        ToolCallResponse::success(
            request.id.clone(),
            serde_json::json!({
                "ok": true,
                "session": session_name,
                "l1_error_vs_exact_power_iter": l1_err,
                "receipt": receipt,
            }),
        )
    }

    fn handle_sql_reg_vm_eval(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(exprs) = request.arguments.get("expressions").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `expressions`");
        };
        let outputs = match joule_db_query::reg_expr_vm::RegExprAst::parse_named_outputs(exprs) {
            Ok(o) => o,
            Err(e) => return Self::missing(&request.id, &e),
        };
        let flts = match request
            .arguments
            .get("filters")
            .and_then(|v| v.as_str())
            .map(joule_db_query::reg_expr_vm::RegExprAst::parse_filter_specs)
            .transpose()
        {
            Ok(f) => f.unwrap_or_default(),
            Err(e) => return Self::missing(&request.id, &e),
        };
        let prog = match joule_db_query::reg_expr_vm::CompiledRegProgram::compile(&outputs, &flts) {
            Ok(p) => p,
            Err(e) => return Self::missing(&request.id, &e),
        };
        let mut cols_map: std::collections::BTreeMap<String, Vec<f64>> = request
            .arguments
            .get("columns")
            .and_then(|v| serde_json::from_value::<std::collections::BTreeMap<String, Vec<f64>>>(v.clone()).ok())
            .map(|m| m.into_iter().map(|(k, v)| (k.to_ascii_lowercase(), v)).collect())
            .unwrap_or_default();

        if cols_map.is_empty()
            && let Some(tbl) = request.arguments.get("table").and_then(|v| v.as_str())
        {
            let safe_tbl: String = tbl
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            let col_list = prog.column_names.join(", ");
            match self.query_executor.execute(&crate::query::QueryRequest {
                sql: format!("SELECT {col_list} FROM {safe_tbl}"),
                ..Default::default()
            }) {
                Ok(scan) => {
                    for (ci, cn) in prog.column_names.iter().enumerate() {
                        let mut vec_col = Vec::with_capacity(scan.rows.len());
                        for r in &scan.rows {
                            let v = r
                                .get(ci)
                                .and_then(|x| x.as_f64().or_else(|| x.as_i64().map(|k| k as f64)))
                                .unwrap_or(0.0);
                            vec_col.push(v);
                        }
                        cols_map.insert(cn.clone(), vec_col);
                    }
                }
                Err(e) => return Self::missing(&request.id, &e.message),
            }
        }
        match prog.eval_aggregate_sum(&cols_map) {
            Ok(summary) => ToolCallResponse::success(
                request.id.clone(),
                serde_json::json!({
                    "ok": true,
                    "summary": summary,
                }),
            )
            .with_energy(0.00012),
            Err(e) => Self::missing(&request.id, &e),
        }
    }

    fn handle_dbsp_join_delta_init(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(session_name) = request.arguments.get("session").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `session`");
        };
        let Some(rt) = self.query_executor.sota_frontier_runtime() else {
            return Self::missing(&request.id, "SotaFrontierRuntime unavailable");
        };
        let mop = request
            .arguments
            .get("measure_op")
            .and_then(|v| v.as_str())
            .map(joule_db_query::dbsp_join_ivm::DbspJoinMeasureOp::parse_str)
            .unwrap_or_default();
        let use_r = request
            .arguments
            .get("use_right_group_key")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let init_l: Vec<joule_db_query::dbsp_join_ivm::DbspZTuple> = request
            .arguments
            .get("initial_left")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let init_r: Vec<joule_db_query::dbsp_join_ivm::DbspZTuple> = request
            .arguments
            .get("initial_right")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let verify = request
            .arguments
            .get("verify_exact")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let mut sess = joule_db_query::dbsp_join_ivm::DbspJoinIvmSession::new(mop, use_r);
        let receipt = sess.apply_deltas(&init_l, &init_r, verify);
        let mut wreg = rt.dbsp_join_ivm.write().unwrap_or_else(|p| p.into_inner());
        wreg.insert(session_name.to_string(), sess);
        ToolCallResponse::success(
            request.id.clone(),
            serde_json::json!({
                "ok": true,
                "session": session_name,
                "receipt": receipt,
            }),
        )
        .with_energy(0.0001)
    }

    fn handle_dbsp_join_delta_apply(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(session_name) = request.arguments.get("session").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `session`");
        };
        let Some(rt) = self.query_executor.sota_frontier_runtime() else {
            return Self::missing(&request.id, "SotaFrontierRuntime unavailable");
        };
        let dl: Vec<joule_db_query::dbsp_join_ivm::DbspZTuple> = request
            .arguments
            .get("delta_left")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let dr: Vec<joule_db_query::dbsp_join_ivm::DbspZTuple> = request
            .arguments
            .get("delta_right")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let verify = request
            .arguments
            .get("verify_exact")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let mut wreg = rt.dbsp_join_ivm.write().unwrap_or_else(|p| p.into_inner());
        let Some(sess) = wreg.get_mut(session_name) else {
            return Self::missing(
                &request.id,
                &format!("DBSP join session '{session_name}' not found"),
            );
        };
        let receipt = sess.apply_deltas(&dl, &dr, verify);
        ToolCallResponse::success(
            request.id.clone(),
            serde_json::json!({
                "ok": true,
                "session": session_name,
                "receipt": receipt,
            }),
        )
        .with_energy(0.00009)
    }

    fn handle_semantic_abacus_calibrate(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(session_name) = request.arguments.get("session").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `session`");
        };
        let Some(rt) = self.query_executor.sota_frontier_runtime() else {
            return Self::missing(&request.id, "SotaFrontierRuntime unavailable");
        };
        let exp_c = request
            .arguments
            .get("exploration_c")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.8);
        let arms: Vec<joule_db_query::abacus_bandit::AbacusArmSpec> = request
            .arguments
            .get("arms")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let obs: Vec<joule_db_query::abacus_bandit::AbacusObservation> = request
            .arguments
            .get("observations")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let min_q = request
            .arguments
            .get("min_quality")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.85)
            .clamp(0.0, 1.0);
        let max_j = request.arguments.get("max_joules").and_then(|v| v.as_f64());
        let max_c = request.arguments.get("max_cost_usd").and_then(|v| v.as_f64());

        let mut wreg = rt.abacus_bandit.write().unwrap_or_else(|p| p.into_inner());
        let sess = wreg
            .entry(session_name.to_string())
            .or_insert_with(|| joule_db_query::abacus_bandit::AbacusBanditSession::new(exp_c));
        if let Some(c) = request.arguments.get("exploration_c").and_then(|v| v.as_f64()) {
            sess.exploration_c = c.clamp(0.05, 4.0);
        }
        if !arms.is_empty() {
            sess.upsert_arms(&arms);
        }
        let accepted = if !obs.is_empty() {
            sess.observe_batch(&obs)
        } else {
            0
        };
        let Some(rec) = sess.recommend(min_q, max_j, max_c) else {
            return Self::missing(
                &request.id,
                "Abacus bandit session has zero registered operator arms",
            );
        };
        ToolCallResponse::success(
            request.id.clone(),
            serde_json::json!({
                "ok": true,
                "session": session_name,
                "observations_accepted": accepted,
                "recommendation": rec,
            }),
        )
        .with_energy(0.00008)
    }

    fn handle_dbsp_join_sync_tables(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let get_str = |k: &str| -> Option<&str> { request.arguments.get(k).and_then(|v| v.as_str()) };
        let (
            Some(session_name),
            Some(l_tbl),
            Some(l_id),
            Some(l_jk),
            Some(l_gk),
            Some(l_mc),
            Some(r_tbl),
            Some(r_id),
            Some(r_jk),
            Some(r_gk),
            Some(r_mc),
        ) = (
            get_str("session"),
            get_str("left_table"),
            get_str("left_id_col"),
            get_str("left_join_col"),
            get_str("left_group_col"),
            get_str("left_measure_col"),
            get_str("right_table"),
            get_str("right_id_col"),
            get_str("right_join_col"),
            get_str("right_group_col"),
            get_str("right_measure_col"),
        )
        else {
            return Self::missing(
                &request.id,
                "missing required DBSP table sync fields (`session`, `left_*`, `right_*`)",
            );
        };
        let mop = get_str("measure_op")
            .map(joule_db_query::dbsp_join_ivm::DbspJoinMeasureOp::parse_str)
            .unwrap_or_default();
        let use_r = request
            .arguments
            .get("use_right_group_key")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let verify_opt = request.arguments.get("verify_exact").and_then(|v| v.as_bool());
        let sync_receipt = match self.query_executor.sync_dbsp_join_tables(
            session_name,
            (l_tbl, l_id, l_jk, l_gk, l_mc),
            (r_tbl, r_id, r_jk, r_gk, r_mc),
            mop,
            use_r,
            verify_opt,
            None,
        ) {
            Ok(r) => r,
            Err(e) => return Self::missing(&request.id, &e.message),
        };
        ToolCallResponse::success(
            request.id.clone(),
            serde_json::json!({
                "ok": true,
                "session": session_name,
                "sync_receipt": sync_receipt,
            }),
        )
        .with_energy(0.00009)
    }

    fn handle_index_range_filter_build(&self, request: &ToolCallRequest) -> ToolCallResponse {
        use joule_db_query::range_filter::SegmentedRangeFilterIndex;
        let Some(name) = request.arguments.get("name").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `name`");
        };
        let part_rows = request
            .arguments
            .get("partition_rows")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(0);
        let res_bits = request
            .arguments
            .get("resolution_bits")
            .and_then(|v| v.as_u64())
            .map(|n| n as u8)
            .unwrap_or(10);
        if let (Some(tbl), Some(col)) = (
            request.arguments.get("table").and_then(|v| v.as_str()),
            request.arguments.get("column").and_then(|v| v.as_str()),
        ) {
            return match self.query_executor.build_range_filter_from_table(
                name,
                tbl,
                col,
                if part_rows == 0 { 1_024 } else { part_rows },
                res_bits,
                None,
            ) {
                Ok(stats) => ToolCallResponse::success(
                    request.id.clone(),
                    serde_json::json!({
                        "ok": true,
                        "name": name,
                        "stats": stats,
                    }),
                )
                .with_energy(0.00008),
                Err(e) => Self::missing(&request.id, &e.message),
            };
        }
        let Some(rt) = self.query_executor.sota_frontier_runtime() else {
            return Self::missing(&request.id, "SotaFrontierRuntime unavailable");
        };
        let mut keys: Vec<i64> = request
            .arguments
            .get("keys")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        if let Some(sp) = request.arguments.get("spec").and_then(|v| v.as_str()) {
            keys.extend(SegmentedRangeFilterIndex::parse_key_spec(sp));
        }
        let idx = SegmentedRangeFilterIndex::build_partitioned(&keys, part_rows, res_bits);
        let stats = idx.stats();
        let mut wmap = rt.range_filters.write().unwrap_or_else(|p| p.into_inner());
        wmap.insert(name.to_string(), idx);
        ToolCallResponse::success(
            request.id.clone(),
            serde_json::json!({
                "ok": true,
                "name": name,
                "stats": stats,
            }),
        )
        .with_energy(0.00006)
    }

    fn handle_index_range_filter_probe(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(name) = request.arguments.get("name").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `name`");
        };
        let Some(lo) = request.arguments.get("lo").and_then(|v| v.as_i64()) else {
            return Self::missing(&request.id, "missing required integer `lo`");
        };
        let Some(hi) = request.arguments.get("hi").and_then(|v| v.as_i64()) else {
            return Self::missing(&request.id, "missing required integer `hi`");
        };
        let Some(rt) = self.query_executor.sota_frontier_runtime() else {
            return Self::missing(&request.id, "SotaFrontierRuntime unavailable");
        };
        let rmap = rt.range_filters.read().unwrap_or_else(|p| p.into_inner());
        let Some(idx) = rmap.get(name) else {
            return Self::missing(
                &request.id,
                &format!("SuccinctRangeFilter '{name}' not found"),
            );
        };
        let receipt = idx.probe_range(lo, hi);
        ToolCallResponse::success(
            request.id.clone(),
            serde_json::json!({
                "ok": true,
                "name": name,
                "receipt": receipt,
            }),
        )
        .with_energy(0.00003)
    }

    fn handle_dbsp_cdc_watcher_stats(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let watchers = self.query_executor.dbsp_cdc_watcher_stats();
        ToolCallResponse::success(
            request.id.clone(),
            serde_json::json!({
                "ok": true,
                "watched_table_count": watchers.len(),
                "watchers": watchers,
            }),
        )
        .with_energy(0.00002)
    }

    fn handle_index_fastlanes_encode(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(handle) = request.arguments.get("handle").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `handle`");
        };
        if let (Some(tbl), Some(col)) = (
            request.arguments.get("table").and_then(|v| v.as_str()),
            request.arguments.get("column").and_then(|v| v.as_str()),
        ) {
            return match self
                .query_executor
                .encode_fastlanes_from_table(handle, tbl, col, None)
            {
                Ok(receipt) => ToolCallResponse::success(
                    request.id.clone(),
                    serde_json::json!({
                        "ok": true,
                        "receipt": receipt,
                    }),
                )
                .with_energy(0.00005),
                Err(e) => Self::missing(&request.id, &e.message),
            };
        }
        let Some(rt) = self.query_executor.sota_frontier_runtime() else {
            return Self::missing(&request.id, "SotaFrontierRuntime unavailable");
        };
        let values: Vec<i64> = request
            .arguments
            .get("values")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let (fl_col, receipt) =
            joule_db_query::fastlanes_bitpack::FastLanesColumn::encode(handle, &values);
        let mut wmap = rt.fastlanes_cols.write().unwrap_or_else(|p| p.into_inner());
        wmap.insert(handle.to_string(), fl_col);
        ToolCallResponse::success(
            request.id.clone(),
            serde_json::json!({
                "ok": true,
                "receipt": receipt,
            }),
        )
        .with_energy(0.00004)
    }

    fn handle_index_fastlanes_scan(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(handle) = request.arguments.get("handle").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `handle`");
        };
        let Some(lo) = request.arguments.get("lo").and_then(|v| v.as_i64()) else {
            return Self::missing(&request.id, "missing required integer `lo`");
        };
        let Some(hi) = request.arguments.get("hi").and_then(|v| v.as_i64()) else {
            return Self::missing(&request.id, "missing required integer `hi`");
        };
        let Some(rt) = self.query_executor.sota_frontier_runtime() else {
            return Self::missing(&request.id, "SotaFrontierRuntime unavailable");
        };
        let rmap = rt.fastlanes_cols.read().unwrap_or_else(|p| p.into_inner());
        let Some(fl) = rmap.get(handle) else {
            return Self::missing(
                &request.id,
                &format!("FastLanesColumn '{handle}' not found"),
            );
        };
        let receipt = fl.scan_between(lo, hi);
        ToolCallResponse::success(
            request.id.clone(),
            serde_json::json!({
                "ok": true,
                "receipt": receipt,
            }),
        )
        .with_energy(0.00003)
    }

    fn handle_dbsp_multi_join_sync(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(session) = request.arguments.get("session").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `session`");
        };
        let specs: Vec<joule_db_query::dbsp_join_ivm::DbspMultiTableSpec> = request
            .arguments
            .get("specs")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        if specs.len() < 2 {
            return Self::missing(&request.id, "require `specs` array with 2..=6 relations");
        }
        let grp_idx = request
            .arguments
            .get("group_table_idx")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let mop = request
            .arguments
            .get("measure_op")
            .and_then(|v| v.as_str())
            .map(joule_db_query::dbsp_join_ivm::DbspJoinMeasureOp::parse_str)
            .unwrap_or_default();
        let verify_exact = request
            .arguments
            .get("verify_exact")
            .and_then(|v| v.as_bool());
        match self.query_executor.sync_dbsp_multi_join_tables(
            session,
            &specs,
            grp_idx,
            mop,
            verify_exact,
            None,
        ) {
            Ok(receipt) => ToolCallResponse::success(
                request.id.clone(),
                serde_json::json!({
                    "ok": true,
                    "session": session,
                    "receipt": receipt,
                }),
            )
            .with_energy(0.00006),
            Err(e) => Self::missing(&request.id, &e.message),
        }
    }

    fn handle_index_pgm_build(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(name) = request.arguments.get("name").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `name`");
        };
        let epsilon = request
            .arguments
            .get("epsilon")
            .and_then(|v| v.as_u64())
            .unwrap_or(64) as usize;
        let keys: Vec<i64> = request
            .arguments
            .get("keys")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let table = request.arguments.get("table").and_then(|v| v.as_str());
        let column = request.arguments.get("column").and_then(|v| v.as_str());
        if keys.is_empty() && (table.is_none() || column.is_none()) {
            return Self::missing(
                &request.id,
                "provide either `keys` array or (`table`, `column`)",
            );
        }
        match self
            .query_executor
            .build_pgm_index(name, epsilon, &keys, table, column, None)
        {
            Ok(stats) => ToolCallResponse::success(
                request.id.clone(),
                serde_json::json!({
                    "ok": true,
                    "name": name,
                    "stats": stats,
                }),
            )
            .with_energy(0.00005),
            Err(e) => Self::missing(&request.id, &e.message),
        }
    }

    fn handle_index_pgm_query(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(name) = request.arguments.get("name").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `name`");
        };
        let Some(lo) = request.arguments.get("lo").and_then(|v| v.as_i64()) else {
            return Self::missing(&request.id, "missing required integer `lo`");
        };
        let Some(hi) = request.arguments.get("hi").and_then(|v| v.as_i64()) else {
            return Self::missing(&request.id, "missing required integer `hi`");
        };
        match self.query_executor.query_pgm_index(name, lo, hi) {
            Ok(result) => ToolCallResponse::success(
                request.id.clone(),
                serde_json::json!({
                    "ok": true,
                    "name": name,
                    "result": result,
                }),
            )
            .with_energy(0.00002),
            Err(e) => Self::missing(&request.id, &e.message),
        }
    }

    fn handle_dbsp_multi_join_checkpoint(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(session) = request.arguments.get("session").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `session`");
        };
        let action = request
            .arguments
            .get("action")
            .and_then(|v| v.as_str())
            .unwrap_or("save")
            .trim()
            .to_ascii_lowercase();
        let path = request.arguments.get("path").and_then(|v| v.as_str());
        let res = match action.as_str() {
            "save" | "checkpoint" => self
                .query_executor
                .checkpoint_dbsp_multi_join(session, path),
            "restore" | "load" => self.query_executor.restore_dbsp_multi_join(session, path),
            other => Err(crate::query::QueryErrorResponse::execution_error(&format!(
                "invalid action '{other}': expected 'save' or 'restore'"
            ))),
        };
        match res {
            Ok(val) => ToolCallResponse::success(request.id.clone(), val).with_energy(0.00006),
            Err(e) => Self::missing(&request.id, &e.message),
        }
    }

    fn handle_world_inspect_gis_ml_vortex_spans(
        &self,
        request: &ToolCallRequest,
    ) -> ToolCallResponse {
        let world = request
            .arguments
            .get("world")
            .and_then(|v| v.as_str())
            .unwrap_or("main");
        let path = request.arguments.get("path").and_then(|v| v.as_str());
        let path_prefix = request
            .arguments
            .get("path_prefix")
            .and_then(|v| v.as_str());
        let max_spans = request
            .arguments
            .get("max_spans")
            .and_then(|v| v.as_u64())
            .unwrap_or(64)
            .clamp(1, 4096) as usize;
        if let Some(wrt) = self.query_executor.world_runtime() {
            return match crate::binary_media_cas::inspect_gis_ml_vortex_spans(
                &wrt,
                world,
                path,
                path_prefix,
                max_spans,
            ) {
                Ok(val) => ToolCallResponse::success(request.id.clone(), val).with_energy(0.00009),
                Err(e) => Self::missing(&request.id, &e.message),
            };
        }
        Self::missing(&request.id, "WorldRuntime unavailable")
    }

    fn handle_index_dynamic_pgm_mutate(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(name) = request.arguments.get("name").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `name`");
        };
        let op = request
            .arguments
            .get("op")
            .and_then(|v| v.as_str())
            .unwrap_or("upsert");
        let epsilon = request
            .arguments
            .get("epsilon")
            .and_then(|v| v.as_u64())
            .unwrap_or(64) as usize;
        let mut pairs: Vec<(i64, f64)> = Vec::new();
        if let Some(arr) = request.arguments.get("pairs").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(t) = item.as_array()
                    && t.len() >= 2
                    && let (Some(k), Some(v)) = (t[0].as_i64(), t[1].as_f64())
                {
                    pairs.push((k, v));
                }
            }
        }
        let keys: Vec<i64> = request
            .arguments
            .get("keys")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let table = request.arguments.get("table").and_then(|v| v.as_str());
        let key_col = request.arguments.get("key_column").and_then(|v| v.as_str());
        let val_col = request
            .arguments
            .get("value_column")
            .and_then(|v| v.as_str());
        let sess_id = request.arguments.get("session_id").and_then(|v| v.as_str());
        match self.query_executor.mutate_dynamic_pgm_index(
            name, op, epsilon, &pairs, &keys, table, key_col, val_col, sess_id,
        ) {
            Ok(val) => ToolCallResponse::success(request.id.clone(), val).with_energy(0.00004),
            Err(e) => Self::missing(&request.id, &e.message),
        }
    }

    fn handle_index_dynamic_pgm_query(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(name) = request.arguments.get("name").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `name`");
        };
        let Some(lo) = request.arguments.get("lo").and_then(|v| v.as_i64()) else {
            return Self::missing(&request.id, "missing required integer `lo`");
        };
        let Some(hi) = request.arguments.get("hi").and_then(|v| v.as_i64()) else {
            return Self::missing(&request.id, "missing required integer `hi`");
        };
        match self.query_executor.query_dynamic_pgm_index(name, lo, hi) {
            Ok(result) => ToolCallResponse::success(
                request.id.clone(),
                serde_json::json!({
                    "ok": true,
                    "name": name,
                    "result": result,
                }),
            )
            .with_energy(0.00002),
            Err(e) => Self::missing(&request.id, &e.message),
        }
    }

    fn handle_dbsp_multi_join_delta_checkpoint(
        &self,
        request: &ToolCallRequest,
    ) -> ToolCallResponse {
        let Some(session) = request.arguments.get("session").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `session`");
        };
        let action = request
            .arguments
            .get("action")
            .and_then(|v| v.as_str())
            .unwrap_or("append");
        let base_path = request.arguments.get("base_path").and_then(|v| v.as_str());
        let delta_path = request.arguments.get("delta_path").and_then(|v| v.as_str());
        let max_delta_frames = request
            .arguments
            .get("max_delta_frames")
            .and_then(|v| v.as_u64())
            .unwrap_or(16)
            .max(1) as usize;
        let force_compact = request
            .arguments
            .get("force_compact")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        match self.query_executor.delta_checkpoint_dbsp_multi_join(
            session,
            action,
            base_path,
            delta_path,
            max_delta_frames,
            force_compact,
        ) {
            Ok(val) => ToolCallResponse::success(request.id.clone(), val).with_energy(0.00003),
            Err(e) => Self::missing(&request.id, &e.message),
        }
    }

    fn handle_world_inspect_lakehouse_firmware_bim_spans(
        &self,
        request: &ToolCallRequest,
    ) -> ToolCallResponse {
        let world = request
            .arguments
            .get("world")
            .and_then(|v| v.as_str())
            .unwrap_or("main");
        let Some(path) = request.arguments.get("path").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `path`");
        };
        let max_spans = request
            .arguments
            .get("max_spans")
            .and_then(|v| v.as_u64())
            .unwrap_or(64)
            .clamp(1, 512) as usize;
        if let Some(wrt) = self.query_executor.world_runtime() {
            return match crate::binary_media_cas::inspect_lakehouse_firmware_bim_spans(
                &wrt, world, path, max_spans,
            ) {
                Ok(val) => ToolCallResponse::success(request.id.clone(), val).with_energy(0.00007),
                Err(e) => Self::missing(&request.id, &e.message),
            };
        }
        Self::missing(&request.id, "WorldRuntime unavailable")
    }

    fn handle_index_multidim_pgm_build(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(name) = request.arguments.get("name").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `name`");
        };
        let epsilon = request
            .arguments
            .get("epsilon")
            .and_then(|v| v.as_u64())
            .unwrap_or(64) as usize;
        let mut points: Vec<(i64, i64, i64, f64)> = Vec::new();
        if let Some(arr) = request.arguments.get("points").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(t) = item.as_array()
                    && t.len() >= 3
                    && let (Some(x), Some(y), Some(z)) =
                        (t[0].as_i64(), t[1].as_i64(), t[2].as_i64())
                {
                    let val = t
                        .get(3)
                        .and_then(|c| c.as_f64().or_else(|| c.as_i64().map(|i| i as f64)))
                        .unwrap_or(1.0);
                    points.push((x, y, z, val));
                }
            }
        }
        let table = request.arguments.get("table").and_then(|v| v.as_str());
        let x_col = request.arguments.get("x_column").and_then(|v| v.as_str());
        let y_col = request.arguments.get("y_column").and_then(|v| v.as_str());
        let z_col = request.arguments.get("z_column").and_then(|v| v.as_str());
        let val_col = request
            .arguments
            .get("value_column")
            .and_then(|v| v.as_str());
        let sess_id = request.arguments.get("session_id").and_then(|v| v.as_str());
        match self.query_executor.build_multidim_pgm_index(
            name, epsilon, &points, table, x_col, y_col, z_col, val_col, sess_id,
        ) {
            Ok(val) => ToolCallResponse::success(request.id.clone(), val).with_energy(0.00005),
            Err(e) => Self::missing(&request.id, &e.message),
        }
    }

    fn handle_index_multidim_pgm_query(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(name) = request.arguments.get("name").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `name`");
        };
        let get_i64 = |k: &str| -> Option<i64> { request.arguments.get(k).and_then(|v| v.as_i64()) };
        let (Some(x_lo), Some(x_hi), Some(y_lo), Some(y_hi), Some(z_lo), Some(z_hi)) = (
            get_i64("x_lo"),
            get_i64("x_hi"),
            get_i64("y_lo"),
            get_i64("y_hi"),
            get_i64("z_lo"),
            get_i64("z_hi"),
        ) else {
            return Self::missing(
                &request.id,
                "missing required integer bounds `x_lo`, `x_hi`, `y_lo`, `y_hi`, `z_lo`, `z_hi`",
            );
        };
        match self.query_executor.query_multidim_pgm_index(
            name,
            (x_lo, x_hi),
            (y_lo, y_hi),
            (z_lo, z_hi),
        ) {
            Ok(result) => ToolCallResponse::success(
                request.id.clone(),
                serde_json::json!({
                    "ok": true,
                    "name": name,
                    "result": result,
                }),
            )
            .with_energy(0.00002),
            Err(e) => Self::missing(&request.id, &e.message),
        }
    }

    fn handle_index_fastlanes_cascade_scan(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(handle) = request.arguments.get("handle").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `handle`");
        };
        let action = request
            .arguments
            .get("action")
            .and_then(|v| v.as_str())
            .unwrap_or("encode_and_scan");
        let values: Vec<i64> = request
            .arguments
            .get("values")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let table = request.arguments.get("table").and_then(|v| v.as_str());
        let column = request.arguments.get("column").and_then(|v| v.as_str());
        let lo = request
            .arguments
            .get("lo")
            .and_then(|v| v.as_i64())
            .unwrap_or(i64::MIN);
        let hi = request
            .arguments
            .get("hi")
            .and_then(|v| v.as_i64())
            .unwrap_or(i64::MAX);
        let sess_id = request.arguments.get("session_id").and_then(|v| v.as_str());
        match self.query_executor.scan_fastlanes_cascade(
            handle, action, &values, table, column, lo, hi, sess_id,
        ) {
            Ok(val) => ToolCallResponse::success(request.id.clone(), val).with_energy(0.00003),
            Err(e) => Self::missing(&request.id, &e.message),
        }
    }

    fn handle_world_inspect_protobuf_openvdb_ebpf_spans(
        &self,
        request: &ToolCallRequest,
    ) -> ToolCallResponse {
        let world = request
            .arguments
            .get("world")
            .and_then(|v| v.as_str())
            .unwrap_or("main");
        let Some(path) = request.arguments.get("path").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `path`");
        };
        let max_spans = request
            .arguments
            .get("max_spans")
            .and_then(|v| v.as_u64())
            .unwrap_or(64)
            .clamp(1, 512) as usize;
        if let Some(wrt) = self.query_executor.world_runtime() {
            return match crate::binary_media_cas::inspect_protobuf_openvdb_ebpf_spans(
                &wrt, world, path, max_spans,
            ) {
                Ok(val) => ToolCallResponse::success(request.id.clone(), val).with_energy(0.00007),
                Err(e) => Self::missing(&request.id, &e.message),
            };
        }
        Self::missing(&request.id, "WorldRuntime unavailable")
    }

    fn handle_index_flood_build(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(name) = request.arguments.get("name").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `name`");
        };
        let grid_bins_0 = request
            .arguments
            .get("grid_bins_0")
            .and_then(|v| v.as_u64())
            .unwrap_or(16) as usize;
        let grid_bins_1 = request
            .arguments
            .get("grid_bins_1")
            .and_then(|v| v.as_u64())
            .unwrap_or(16) as usize;
        let sort_axis = request
            .arguments
            .get("sort_axis")
            .and_then(|v| v.as_u64())
            .map(|v| (v % 3) as u8);
        let epsilon = request
            .arguments
            .get("epsilon")
            .and_then(|v| v.as_u64())
            .unwrap_or(32) as usize;
        let mut points: Vec<(i64, i64, i64, f64)> = Vec::new();
        if let Some(arr) = request.arguments.get("points").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(t) = item.as_array()
                    && t.len() >= 3
                    && let (Some(x), Some(y), Some(z)) =
                        (t[0].as_i64(), t[1].as_i64(), t[2].as_i64())
                {
                    let val = t
                        .get(3)
                        .and_then(|c| c.as_f64().or_else(|| c.as_i64().map(|i| i as f64)))
                        .unwrap_or(1.0);
                    points.push((x, y, z, val));
                }
            }
        }
        let table = request.arguments.get("table").and_then(|v| v.as_str());
        let x_col = request.arguments.get("x_column").and_then(|v| v.as_str());
        let y_col = request.arguments.get("y_column").and_then(|v| v.as_str());
        let z_col = request.arguments.get("z_column").and_then(|v| v.as_str());
        let val_col = request
            .arguments
            .get("value_column")
            .and_then(|v| v.as_str());
        let sess_id = request.arguments.get("session_id").and_then(|v| v.as_str());
        match self.query_executor.build_flood_index(
            name,
            grid_bins_0,
            grid_bins_1,
            sort_axis,
            epsilon,
            &points,
            table,
            x_col,
            y_col,
            z_col,
            val_col,
            sess_id,
        ) {
            Ok(val) => ToolCallResponse::success(request.id.clone(), val).with_energy(0.00005),
            Err(e) => Self::missing(&request.id, &e.message),
        }
    }

    fn handle_index_flood_query(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(name) = request.arguments.get("name").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `name`");
        };
        let get_i64 = |k: &str| -> Option<i64> { request.arguments.get(k).and_then(|v| v.as_i64()) };
        let (Some(x_lo), Some(x_hi), Some(y_lo), Some(y_hi), Some(z_lo), Some(z_hi)) = (
            get_i64("x_lo"),
            get_i64("x_hi"),
            get_i64("y_lo"),
            get_i64("y_hi"),
            get_i64("z_lo"),
            get_i64("z_hi"),
        ) else {
            return Self::missing(
                &request.id,
                "missing required integer bounds `x_lo`, `x_hi`, `y_lo`, `y_hi`, `z_lo`, `z_hi`",
            );
        };
        match self.query_executor.query_flood_index(
            name,
            (x_lo, x_hi),
            (y_lo, y_hi),
            (z_lo, z_hi),
        ) {
            Ok(result) => ToolCallResponse::success(
                request.id.clone(),
                serde_json::json!({
                    "ok": true,
                    "name": name,
                    "result": result,
                }),
            )
            .with_energy(0.00002),
            Err(e) => Self::missing(&request.id, &e.message),
        }
    }

    fn handle_index_jcol_v3_scan(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(handle) = request.arguments.get("handle").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `handle`");
        };
        let action = request
            .arguments
            .get("action")
            .and_then(|v| v.as_str())
            .unwrap_or("encode_and_scan");
        let values: Vec<i64> = request
            .arguments
            .get("values")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let table = request.arguments.get("table").and_then(|v| v.as_str());
        let column = request.arguments.get("column").and_then(|v| v.as_str());
        let seg_rows = request
            .arguments
            .get("seg_rows")
            .and_then(|v| v.as_u64())
            .unwrap_or(16_384) as usize;
        let lo = request
            .arguments
            .get("lo")
            .and_then(|v| v.as_i64())
            .unwrap_or(i64::MIN);
        let hi = request
            .arguments
            .get("hi")
            .and_then(|v| v.as_i64())
            .unwrap_or(i64::MAX);
        let sess_id = request.arguments.get("session_id").and_then(|v| v.as_str());
        match self.query_executor.scan_jcol_v3_cascade(
            handle, action, &values, table, column, seg_rows, lo, hi, sess_id,
        ) {
            Ok(val) => ToolCallResponse::success(request.id.clone(), val).with_energy(0.00003),
            Err(e) => Self::missing(&request.id, &e.message),
        }
    }

    fn handle_world_inspect_quantum_cad_proteomics_spans(
        &self,
        request: &ToolCallRequest,
    ) -> ToolCallResponse {
        let world = request
            .arguments
            .get("world")
            .and_then(|v| v.as_str())
            .unwrap_or("main");
        let Some(path) = request.arguments.get("path").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `path`");
        };
        let max_spans = request
            .arguments
            .get("max_spans")
            .and_then(|v| v.as_u64())
            .unwrap_or(64)
            .clamp(1, 512) as usize;
        if let Some(wrt) = self.query_executor.world_runtime() {
            return match crate::binary_media_cas::inspect_quantum_cad_proteomics_spans(
                &wrt, world, path, max_spans,
            ) {
                Ok(val) => ToolCallResponse::success(request.id.clone(), val).with_energy(0.00007),
                Err(e) => Self::missing(&request.id, &e.message),
            };
        }
        Self::missing(&request.id, "WorldRuntime unavailable")
    }

    fn handle_index_roaring_upsert(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(name) = request.arguments.get("name").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required string `name`");
        };
        let Some(rt) = self.query_executor.sota_frontier_runtime() else {
            return Self::missing(&request.id, "SotaFrontierRuntime unavailable");
        };
        let ids: Vec<u32> = request
            .arguments
            .get("ids")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let ranges: Vec<[u32; 2]> = request
            .arguments
            .get("ranges")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let replace = request
            .arguments
            .get("replace")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let mut wmap = rt.roaring_bitmaps.write().unwrap_or_else(|p| p.into_inner());
        if replace {
            wmap.remove(name);
        }
        let bm = wmap.entry(name.to_string()).or_default();
        bm.insert_slice(&ids);
        for [lo, hi] in ranges {
            bm.insert_range_inclusive(lo, hi);
        }
        if let Some(sp) = request.arguments.get("spec").and_then(|v| v.as_str()) {
            bm.insert_spec(sp);
        }
        bm.run_optimize();
        let stats = bm.stats();
        ToolCallResponse::success(
            request.id.clone(),
            serde_json::json!({
                "ok": true,
                "name": name,
                "stats": stats,
            }),
        )
        .with_energy(0.00007)
    }

    fn handle_index_roaring_intersect(&self, request: &ToolCallRequest) -> ToolCallResponse {
        use joule_db_query::roaring_hybrid::{RoaringBitmap32, RoaringSetOpReceipt};
        let bitmaps: Vec<String> = request
            .arguments
            .get("bitmaps")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        if bitmaps.is_empty() {
            return Self::missing(
                &request.id,
                "missing required non-empty string array `bitmaps`",
            );
        }
        let Some(rt) = self.query_executor.sota_frontier_runtime() else {
            return Self::missing(&request.id, "SotaFrontierRuntime unavailable");
        };
        let exclude: Vec<String> = request
            .arguments
            .get("exclude_bitmaps")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let op_mode = request
            .arguments
            .get("op")
            .and_then(|v| v.as_str())
            .unwrap_or("and")
            .trim()
            .to_ascii_lowercase();
        let sample_limit = request
            .arguments
            .get("sample_limit")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(32)
            .clamp(1, 4096);

        let rmap = rt.roaring_bitmaps.read().unwrap_or_else(|p| p.into_inner());
        let mut refs: Vec<&RoaringBitmap32> = Vec::with_capacity(bitmaps.len());
        for nm in &bitmaps {
            let Some(b) = rmap.get(nm) else {
                return Self::missing(
                    &request.id,
                    &format!("RoaringBitmap32 '{nm}' not found"),
                );
            };
            refs.push(b);
        }
        let jaccard_opt = if refs.len() == 2 && exclude.is_empty() {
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
        for ex in &exclude {
            if let Some(eb) = rmap.get(ex) {
                out_bm = out_bm.bitand_not(eb);
            }
        }
        out_bm.run_optimize();
        let stats = out_bm.stats();
        let sample_ids = out_bm.to_vec_limit(sample_limit);
        let receipt = RoaringSetOpReceipt {
            operation: op_mode,
            result_cardinality: stats.cardinality,
            pairwise_jaccard_01: jaccard_opt,
            stats,
            sample_ids,
        };
        ToolCallResponse::success(
            request.id.clone(),
            serde_json::json!({
                "ok": true,
                "receipt": receipt,
            }),
        )
        .with_energy(0.00006)
    }

    fn handle_world_stat_directory_tree(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let world = request
            .arguments
            .get("world")
            .and_then(|v| v.as_str())
            .unwrap_or("main");
        let prefix = request.arguments.get("prefix").and_then(|v| v.as_str());
        if let Some(wrt) = self.query_executor.world_runtime() {
            let summary = wrt.lore().stat_directory_tree(world, prefix);
            return ToolCallResponse::success(request.id.clone(), summary).with_energy(0.00008);
        }
        self.query_sql(
            &request.id,
            format!(
                "SELECT * FROM sys_world_dir_stats WHERE world = '{}'",
                world.replace('\'', "''")
            ),
        )
    }

    fn handle_graph_personalized_pagerank(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(table) = request.arguments.get("table").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: table");
        };
        let Some(seed) = request.arguments.get("seed").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: seed");
        };
        let alpha = request
            .arguments
            .get("alpha")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.85)
            .clamp(0.01, 0.99);
        let top_k = request
            .arguments
            .get("top_k")
            .and_then(|v| v.as_u64())
            .unwrap_or(16)
            .clamp(1, 1024);
        let safe_table = sanitize_identifier(table);
        let safe_seed = seed.replace('\'', "''");
        self.query_sql(
            &request.id,
            format!("SELECT * FROM GRAPH_PPR('{safe_table}', '{safe_seed}', {alpha}, {top_k})"),
        )
    }

    fn handle_vector_acorn_filtered_search(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(table) = request.arguments.get("table").and_then(|v| v.as_str()) else {
            return Self::missing(&request.id, "missing required parameter: table");
        };
        let Some(query) = request.arguments.get("query").and_then(|v| v.as_array()) else {
            return Self::missing(&request.id, "missing required parameter: query");
        };
        let col = request
            .arguments
            .get("column")
            .and_then(|v| v.as_str())
            .unwrap_or("embedding");
        let k = request
            .arguments
            .get("k")
            .and_then(|v| v.as_u64())
            .unwrap_or(10)
            .clamp(1, 1024);
        let safe_table = sanitize_identifier(table);
        let safe_col = sanitize_identifier(col);
        let literal = query
            .iter()
            .map(|v| {
                v.as_f64()
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| "0".into())
            })
            .collect::<Vec<_>>()
            .join(",");
        let where_sql = request
            .arguments
            .get("where_clause")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.contains(';'));
        let sql = if let Some(pred) = where_sql {
            format!(
                "SELECT * FROM {safe_table} WHERE {pred} ORDER BY {safe_col} <=> '[{literal}]' LIMIT {k}"
            )
        } else {
            format!("SELECT * FROM {safe_table} ORDER BY {safe_col} <=> '[{literal}]' LIMIT {k}")
        };
        self.query_sql(&request.id, sql)
    }

    fn handle_vector_search(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(index) = request
            .arguments
            .get("table")
            .and_then(|v| v.as_str())
            .or_else(|| request.arguments.get("index").and_then(|v| v.as_str()))
        else {
            return ToolCallResponse::error(
                request.id.clone(),
                McpError {
                    code: McpError::INVALID_PARAMS,
                    message: "missing required parameter: table".into(),
                    data: None,
                },
            );
        };
        let Some(query) = request.arguments.get("query").and_then(|v| v.as_array()) else {
            return ToolCallResponse::error(
                request.id.clone(),
                McpError {
                    code: McpError::INVALID_PARAMS,
                    message: "missing required parameter: query".into(),
                    data: None,
                },
            );
        };
        let k = request
            .arguments
            .get("k")
            .and_then(|v| v.as_u64())
            .unwrap_or(10);
        let index = sanitize_identifier(index);
        let literal = query
            .iter()
            .map(|v| {
                v.as_f64()
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| "0".into())
            })
            .collect::<Vec<_>>()
            .join(",");
        self.query_sql(
            &request.id,
            format!("VECTOR SEARCH {index} [{literal}] {k}"),
        )
    }

    fn handle_vector_upsert(&self, request: &ToolCallRequest) -> ToolCallResponse {
        let Some(index) = request.arguments.get("table").and_then(|v| v.as_str()) else {
            return ToolCallResponse::error(
                request.id.clone(),
                McpError {
                    code: McpError::INVALID_PARAMS,
                    message: "missing required parameter: table".into(),
                    data: None,
                },
            );
        };
        let Some(vectors) = request.arguments.get("vectors").and_then(|v| v.as_array()) else {
            return ToolCallResponse::error(
                request.id.clone(),
                McpError {
                    code: McpError::INVALID_PARAMS,
                    message: "missing required parameter: vectors".into(),
                    data: None,
                },
            );
        };
        let index = sanitize_identifier(index);
        let mut stored = 0u64;
        let mut last_energy = None;
        for (i, item) in vectors.iter().enumerate() {
            let id = item
                .get("id")
                .and_then(|v| v.as_str())
                .map(|s| sanitize_identifier(s))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("v{i}"));
            let values = item
                .get("values")
                .or_else(|| item.get("vector"))
                .and_then(|v| v.as_array());
            let Some(values) = values else {
                return ToolCallResponse::error(
                    request.id.clone(),
                    McpError {
                        code: McpError::INVALID_PARAMS,
                        message: format!("vector {i} is missing values"),
                        data: None,
                    },
                );
            };
            let literal = values
                .iter()
                .map(|v| {
                    v.as_f64()
                        .map(|n| n.to_string())
                        .unwrap_or_else(|| "0".into())
                })
                .collect::<Vec<_>>()
                .join(",");
            let resp = self.query_sql(
                &request.id,
                format!("VECTOR INSERT {index} {id} [{literal}]"),
            );
            if let Some(err) = resp.error {
                return ToolCallResponse::error(request.id.clone(), err);
            }
            last_energy = resp.energy_joules.or(last_energy);
            stored += 1;
        }
        let mut response =
            ToolCallResponse::success(request.id.clone(), serde_json::json!({ "stored": stored }));
        if let Some(joules) = last_energy {
            response = response.with_energy(joules);
        }
        response
    }
}

fn sql_literal(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Null => "NULL".into(),
        serde_json::Value::Bool(b) => {
            if *b {
                "TRUE".into()
            } else {
                "FALSE".into()
            }
        }
        serde_json::Value::Number(n) => n.to_string(),
        serde_json::Value::String(s) => format!("'{}'", s.replace('\'', "''")),
        other => format!("'{}'", other.to_string().replace('\'', "''")),
    }
}

fn sanitize_metric(name: &str) -> String {
    name.chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(*c, '_' | '.' | '-'))
        .collect()
}

fn query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    query.split('&').find_map(|pair| {
        let (k, v) = pair.split_once('=')?;
        if k == key { Some(v) } else { None }
    })
}

#[async_trait::async_trait]
impl McpToolHandler for DatabaseToolHandler {
    async fn handle(&self, request: ToolCallRequest) -> ToolCallResponse {
        self.call_tool(request)
    }

    fn tools(&self) -> Vec<ToolDefinition> {
        db_tool_definitions()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Mock query executor for testing the MCP bridge.
    struct MockQueryExecutor;

    impl QueryExecutor for MockQueryExecutor {
        fn execute(
            &self,
            request: &QueryRequest,
        ) -> Result<QueryResponse, crate::query::QueryErrorResponse> {
            // Return a simple response for any query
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

    fn make_handler() -> DatabaseToolHandler {
        DatabaseToolHandler::new(Arc::new(MockQueryExecutor))
    }

    #[test]
    fn tool_definitions_have_db_namespace() {
        let handler = make_handler();
        let tools = handler.tools();

        assert_eq!(tools.len(), 6);

        for tool in &tools {
            assert!(
                tool.name.starts_with("db."),
                "tool {} should have db.* namespace",
                tool.name
            );
            assert_eq!(tool.layer, Layer::Database);
        }
    }

    #[test]
    fn tool_names_match_expected() {
        let handler = make_handler();
        let tools = handler.tools();
        let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();

        assert!(names.contains(&"db.query"));
        assert!(names.contains(&"db.get"));
        assert!(names.contains(&"db.put"));
        assert!(names.contains(&"db.delete"));
        assert!(names.contains(&"db.semantic_search"));
        assert!(names.contains(&"db.energy"));
    }

    #[test]
    fn branch_tenant_memory_workflow_queue_edge_status_call_real_types() {
        let handler = make_handler();
        let mut args = std::collections::HashMap::new();
        args.insert("name".into(), serde_json::json!("dev"));
        let created = handler.call_tool(ToolCallRequest {
            id: "1".into(),
            tool: "db.branch_create".into(),
            arguments: args,
        });
        assert!(created.error.is_none(), "{:?}", created.error);
        assert_eq!(
            created
                .result
                .as_ref()
                .and_then(|v| v.get("name"))
                .and_then(|v| v.as_str()),
            Some("dev")
        );

        let listed = handler.call_tool(ToolCallRequest {
            id: "2".into(),
            tool: "db.branch_list".into(),
            arguments: std::collections::HashMap::new(),
        });
        assert!(listed.error.is_none(), "{:?}", listed.error);
        let names = listed.result.unwrap();
        assert!(
            names
                .as_array()
                .unwrap()
                .iter()
                .any(|b| b.get("name").and_then(|n| n.as_str()) == Some("dev"))
        );

        let mut targs = std::collections::HashMap::new();
        targs.insert("name".into(), serde_json::json!("acme"));
        let tenant = handler.call_tool(ToolCallRequest {
            id: "3".into(),
            tool: "db.tenant_create".into(),
            arguments: targs,
        });
        assert!(tenant.error.is_none(), "{:?}", tenant.error);

        let mut margs = std::collections::HashMap::new();
        margs.insert("content".into(), serde_json::json!("remember the fallback"));
        let stored = handler.call_tool(ToolCallRequest {
            id: "4".into(),
            tool: "db.memory_store".into(),
            arguments: margs,
        });
        assert!(stored.error.is_none(), "{:?}", stored.error);

        let mut rargs = std::collections::HashMap::new();
        rargs.insert("query".into(), serde_json::json!("fallback"));
        let recalled = handler.call_tool(ToolCallRequest {
            id: "5".into(),
            tool: "db.memory_recall".into(),
            arguments: rargs,
        });
        assert!(recalled.error.is_none(), "{:?}", recalled.error);

        let mut wargs = std::collections::HashMap::new();
        wargs.insert("name".into(), serde_json::json!("ping"));
        wargs.insert(
            "steps".into(),
            serde_json::json!([{
                "label": "one",
                "operation": { "sql": "SELECT 1" },
                "depends_on": [],
                "timeout_ms": null,
                "retry": null
            }]),
        );
        wargs.insert("energy_budget_uj".into(), serde_json::json!(1));
        let wf = handler.call_tool(ToolCallRequest {
            id: "6".into(),
            tool: "db.workflow_create".into(),
            arguments: wargs,
        });
        assert!(wf.error.is_none(), "{:?}", wf.error);
        let wf_id = wf
            .result
            .as_ref()
            .unwrap()
            .get("id")
            .unwrap()
            .as_str()
            .unwrap()
            .to_string();
        let mut run_args = std::collections::HashMap::new();
        run_args.insert("workflow_id".into(), serde_json::json!(wf_id));
        let ran = handler.call_tool(ToolCallRequest {
            id: "7".into(),
            tool: "db.workflow_run".into(),
            arguments: run_args,
        });
        assert!(ran.error.is_none(), "{:?}", ran.error);

        let mut qargs = std::collections::HashMap::new();
        qargs.insert("topic".into(), serde_json::json!("jobs"));
        qargs.insert("payload".into(), serde_json::json!("hello"));
        let queued = handler.call_tool(ToolCallRequest {
            id: "8".into(),
            tool: "db.queue_publish".into(),
            arguments: qargs,
        });
        assert!(queued.error.is_none(), "{:?}", queued.error);
        assert_eq!(
            queued
                .result
                .as_ref()
                .unwrap()
                .get("topic")
                .and_then(|v| v.as_str()),
            Some("jobs")
        );

        let pops = handler.call_tool(ToolCallRequest {
            id: "9".into(),
            tool: "db.edge_pop_list".into(),
            arguments: std::collections::HashMap::new(),
        });
        assert!(pops.error.is_none(), "{:?}", pops.error);
        assert!(pops.result.unwrap().is_array());

        let status = handler.call_tool(ToolCallRequest {
            id: "10".into(),
            tool: "db.status".into(),
            arguments: std::collections::HashMap::new(),
        });
        assert!(status.error.is_none(), "{:?}", status.error);
        assert!(status.result.unwrap().get("state").is_some());

        let mut bargs = std::collections::HashMap::new();
        bargs.insert("budget_uj".into(), serde_json::json!(999));
        let budget = handler.call_tool(ToolCallRequest {
            id: "11".into(),
            tool: "db.energy_budget".into(),
            arguments: bargs,
        });
        assert!(budget.error.is_none(), "{:?}", budget.error);
        let body = budget.result.unwrap();
        assert_eq!(body.get("enforced").and_then(|v| v.as_bool()), Some(false));
        assert_eq!(body.get("budget_uj").and_then(|v| v.as_u64()), Some(999));
        assert!(body.get("joules").and_then(|v| v.as_f64()).unwrap() >= 0.0);
    }

    #[test]
    fn namespace_extraction() {
        let handler = make_handler();
        for tool in handler.tools() {
            assert_eq!(tool.namespace(), "db");
        }
    }

    #[test]
    fn energy_estimates_present() {
        let handler = make_handler();
        for tool in handler.tools() {
            assert!(
                tool.energy_estimate_joules.is_some(),
                "tool {} should have energy estimate",
                tool.name
            );
        }
    }

    #[tokio::test]
    async fn handle_query_success() {
        let handler = make_handler();
        let request = ToolCallRequest {
            id: "q-1".into(),
            tool: "db.query".into(),
            arguments: HashMap::from([("sql".into(), serde_json::json!("SELECT * FROM users"))]),
        };

        let response = handler.handle(request).await;
        assert!(response.is_ok());
        assert_eq!(response.id, "q-1");
        assert!(response.energy_joules.is_some());

        let result = response.result.unwrap();
        assert!(result["columns"].is_array());
        assert!(result["rows"].is_array());
    }

    #[tokio::test]
    async fn handle_query_missing_sql() {
        let handler = make_handler();
        let request = ToolCallRequest {
            id: "q-2".into(),
            tool: "db.query".into(),
            arguments: HashMap::new(),
        };

        let response = handler.handle(request).await;
        assert!(!response.is_ok());
        assert_eq!(response.error.unwrap().code, McpError::INVALID_PARAMS);
    }

    #[tokio::test]
    async fn handle_get() {
        let handler = make_handler();
        let request = ToolCallRequest {
            id: "g-1".into(),
            tool: "db.get".into(),
            arguments: HashMap::from([("key".into(), serde_json::json!("test_key"))]),
        };

        let response = handler.handle(request).await;
        assert!(response.is_ok());
    }

    #[tokio::test]
    async fn handle_put() {
        let handler = make_handler();
        let request = ToolCallRequest {
            id: "p-1".into(),
            tool: "db.put".into(),
            arguments: HashMap::from([
                ("key".into(), serde_json::json!("test_key")),
                ("value".into(), serde_json::json!("test_value")),
            ]),
        };

        let response = handler.handle(request).await;
        assert!(response.is_ok());
    }

    #[tokio::test]
    async fn handle_delete() {
        let handler = make_handler();
        let request = ToolCallRequest {
            id: "d-1".into(),
            tool: "db.delete".into(),
            arguments: HashMap::from([("key".into(), serde_json::json!("test_key"))]),
        };

        let response = handler.handle(request).await;
        assert!(response.is_ok());
    }

    #[tokio::test]
    async fn handle_semantic_search() {
        let handler = make_handler();
        let request = ToolCallRequest {
            id: "s-1".into(),
            tool: "db.semantic_search".into(),
            arguments: HashMap::from([("query".into(), serde_json::json!("find similar items"))]),
        };

        let response = handler.handle(request).await;
        assert!(response.is_ok());
    }

    #[tokio::test]
    async fn handle_energy() {
        let handler = make_handler();
        let request = ToolCallRequest {
            id: "e-1".into(),
            tool: "db.energy".into(),
            arguments: HashMap::new(),
        };

        let response = handler.handle(request).await;
        assert!(response.is_ok());
    }

    #[tokio::test]
    async fn handle_unknown_tool() {
        let handler = make_handler();
        let request = ToolCallRequest {
            id: "u-1".into(),
            tool: "db.nonexistent".into(),
            arguments: HashMap::new(),
        };

        let response = handler.handle(request).await;
        assert!(!response.is_ok());
        assert_eq!(response.error.unwrap().code, McpError::TOOL_NOT_FOUND);
    }

    #[test]
    fn sanitize_identifier_strips_bad_chars() {
        assert_eq!(sanitize_identifier("my_table"), "my_table");
        assert_eq!(sanitize_identifier("my;table"), "mytable");
        assert_eq!(sanitize_identifier("DROP TABLE--"), "DROPTABLE");
    }
}
