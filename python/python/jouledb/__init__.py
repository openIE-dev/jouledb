"""JouleDB Python SDK.

    import jouledb
    db = jouledb.connect("http://localhost:8080")
    r = db.query("SELECT region, SUM(v) FROM t GROUP BY region")
    r.arrow      # pyarrow.Table
    r.to_pandas()
    r.to_polars()  # zero-copy from Arrow
    r.receipt    # {'energy_joules': ..., 'device_target': 'cpu', ...}

Energy is a receipt, never a refusal: every query runs and reports what
it cost.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pyarrow as pa

from ._native import __version__ as _native_version
from ._native import decode as _decode

__all__ = ["connect", "Connection", "Result", "JouleDBError", "__version__"]
__version__ = "0.44.0"


class JouleDBError(RuntimeError):
    """Server-side or transport error."""


def _column(values: List[Any]) -> pa.Array:
    try:
        return pa.array(values)
    except (pa.ArrowInvalid, pa.ArrowTypeError):
        # mixed ints and floats -> float64; anything else -> string
        try:
            return pa.array(values, type=pa.float64())
        except (pa.ArrowInvalid, pa.ArrowTypeError):
            return pa.array([None if v is None else str(v) for v in values], type=pa.string())


@dataclass
class Result:
    """One query result: an Arrow table plus the energy receipt."""

    arrow: pa.Table
    receipt: Dict[str, Any] = field(default_factory=dict)
    affected_rows: Optional[int] = None

    def to_pandas(self):
        return self.arrow.to_pandas()

    def to_polars(self):
        import polars as pl

        return pl.from_arrow(self.arrow)

    def to_pylist(self) -> List[Dict[str, Any]]:
        return self.arrow.to_pylist()

    @property
    def num_rows(self) -> int:
        return self.arrow.num_rows

    def __len__(self) -> int:
        return self.arrow.num_rows


class Connection:
    """HTTP connection to a JouleDB server (`POST /api/v1/query`)."""

    def __init__(self, url: str = "http://localhost:8080", token: Optional[str] = None, timeout: float = 60.0):
        self.url = url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def query(self, sql: str) -> Result:
        body = json.dumps({"sql": sql}).encode()
        req = urllib.request.Request(self.url + "/api/v1/query", data=body, method="POST")
        req.add_header("content-type", "application/json")
        if self.token:
            req.add_header("authorization", f"Bearer {self.token}")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                msg = json.loads(raw).get("error") or raw.decode(errors="replace")
            except ValueError:
                msg = raw.decode(errors="replace")
            raise JouleDBError(f"HTTP {e.code}: {msg}") from None
        except urllib.error.URLError as e:
            raise JouleDBError(f"cannot reach {self.url}: {e.reason}") from None
        try:
            cols, data, receipt, affected = _decode(raw)
        except RuntimeError as e:
            raise JouleDBError(str(e)) from None
        table = pa.table({c: _column(v) for c, v in zip(cols, data)}) if cols else pa.table({})
        return Result(arrow=table, receipt=receipt, affected_rows=affected)

    execute = query

    def _json_request(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        body = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(self.url + path, data=body, method=method)
        if body is not None:
            req.add_header("content-type", "application/json")
        if self.token:
            req.add_header("authorization", f"Bearer {self.token}")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                msg = json.loads(raw).get("error") or raw.decode(errors="replace")
            except ValueError:
                msg = raw.decode(errors="replace")
            raise JouleDBError(f"HTTP {e.code}: {msg}") from None
        except urllib.error.URLError as e:
            raise JouleDBError(f"cannot reach {self.url}: {e.reason}") from None

    def synapse_status(self) -> Dict[str, Any]:
        """Inspect JouleSynapse living tensors, GPU kernel, Titans, Engram, and loaded vocabs."""
        return self._json_request("GET", "/api/v1/synapse/status")

    def ward_ledger(self) -> Dict[str, Any]:
        """Inspect the 6-rail nanojoule JouleWard fabric energy ledger and live hardware telemetry."""
        return self._json_request("GET", "/api/v1/ward/ledger")

    def ward_mint_token(
        self,
        root_token_id: str,
        subject: str,
        caveats: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Mint an HMAC-SHA256 ThermoCap capability macaroon."""
        return self._json_request(
            "POST",
            "/api/v1/ward/tokens/mint",
            {
                "root_token_id": root_token_id,
                "subject": subject,
                "caveats": caveats or [],
            },
        )

    def ward_exec(self, exec_request: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a confined command under JouleWard with Merkle memoization & fabric routing."""
        return self._json_request("POST", "/api/v1/ward/exec", exec_request)

    def embed(self, input_text: Any, model: str = "jouledb-cascade-v1") -> Dict[str, Any]:
        """Generate living embeddings via OpenAI-compatible POST /v1/embeddings."""
        return self._json_request("POST", "/v1/embeddings", {"model": model, "input": input_text})

    def chat(self, prompt: str, model: str = "jouledb-cascade-v1") -> Dict[str, Any]:
        """Run 4-tier thermodynamic chat completion via POST /v1/chat/completions."""
        return self._json_request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": prompt}]},
        )

    def messages(self, prompt: str, model: str = "jouledb-cascade-v1", max_tokens: int = 256) -> Dict[str, Any]:
        """Run Anthropic-compatible POST /v1/messages with inline 45 nJ JoulePulse guardrails."""
        return self._json_request(
            "POST",
            "/v1/messages",
            {
                "model": model,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            },
        )

    def flow_execute(self, flow_spec: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a crash-idempotent durable JouleFlow DAG via POST /api/v1/flow/execute."""
        return self._json_request("POST", "/api/v1/flow/execute", flow_spec)

    def decoder_generate(
        self,
        model_id: str,
        prompt: str,
        max_new_tokens: int = 24,
        temperature: float = 0.0,
        speculative_draft_k: int = 0,
    ) -> Dict[str, Any]:
        """Run autoregressive causal token generation over sub-1-bit LittleBit-2 bitplanes."""
        return self._json_request(
            "POST",
            "/api/v1/synapse/decoder/generate",
            {
                "model_id": model_id,
                "prompt": prompt,
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "speculative_draft_k": speculative_draft_k,
            },
        )

    def chat_structured(
        self,
        prompt: str,
        json_schema: Dict[str, Any],
        model: str = "jouledb-cascade-v1",
    ) -> Dict[str, Any]:
        """Run schema-constrained JSON chat completion via response_format."""
        return self._json_request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_schema", "json_schema": json_schema},
            },
        )

    def chat_tools(
        self,
        prompt: str,
        tools: List[Dict[str, Any]],
        model: str = "jouledb-cascade-v1",
    ) -> Dict[str, Any]:
        """Run tool-constrained chat completion returning schema-validated tool_calls."""
        return self._json_request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "tools": tools,
            },
        )

    def chat_stream(self, prompt: str, model: str = "jouledb-cascade-v1") -> List[Dict[str, Any]]:
        """Stream SSE chat.completion.chunk events with per-token x_jouledb_token_nj."""
        body = json.dumps(
            {
                "model": model,
                "stream": True,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode()
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=body, method="POST")
        req.add_header("content-type", "application/json")
        if self.token:
            req.add_header("authorization", f"Bearer {self.token}")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            raw_text = resp.read().decode("utf-8", errors="replace")
        events: List[Dict[str, Any]] = []
        for line in raw_text.splitlines():
            if line.startswith("data: "):
                data_str = line[6:].strip()
                if data_str and data_str != "[DONE]":
                    events.append(json.loads(data_str))
        return events

    def mcp_register_server(
        self,
        server_id: str,
        endpoint_url: str,
        discover_live: bool = True,
    ) -> Dict[str, Any]:
        """Register an external Streamable-HTTP MCP server on JouleDB's native MCP Host."""
        return self._json_request(
            "POST",
            "/api/v1/mcp/host/servers",
            {
                "server_id": server_id,
                "endpoint_url": endpoint_url,
                "discover_live": discover_live,
            },
        )

    def mcp_list_tools(self) -> Dict[str, Any]:
        """List all native and remote MCP tools registered on JouleDB's MCP Host."""
        return self._json_request("GET", "/api/v1/mcp/host/tools")

    def mcp_call_tool(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Invoke a native or remote MCP tool under JoulePulse + JouleWard."""
        return self._json_request(
            "POST",
            "/api/v1/mcp/host/call",
            {"tool_name": tool_name, "arguments": arguments or {}},
        )

    def agent_run(
        self,
        goal: str,
        max_turns: int = 2,
        commit_to_titans: bool = True,
    ) -> Dict[str, Any]:
        """Execute a server-side autonomous multi-turn SQL/MCP/Titans agent loop."""
        return self._json_request(
            "POST",
            "/api/v1/agent/run",
            {
                "goal": goal,
                "max_turns": max_turns,
                "commit_to_titans": commit_to_titans,
            },
        )

    def vision_encode(
        self,
        image_base64: str,
        model_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Encode an image (base64 PPM/BMP/image bytes) via sub-1-bit SigLIP/ViT bitplanes."""
        return self._json_request(
            "POST",
            "/api/v1/synapse/vision/encode",
            {"model_id": model_id, "image_base64": image_base64},
        )

    def audio_transcribe(
        self,
        audio_base64: str,
        model: str = "whisper-1",
        prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Transcribe base64 WAV audio via OpenAI-compatible POST /v1/audio/transcriptions."""
        return self._json_request(
            "POST",
            "/v1/audio/transcriptions",
            {"model": model, "audio_base64": audio_base64, "prompt": prompt},
        )

    def vision_zero_shot(
        self,
        model_id: str,
        image_base64: str,
        candidate_labels: List[str],
    ) -> Dict[str, Any]:
        """Score zero-shot SigLIP/CLIP vision-text candidate labels over sub-1-bit bitplanes."""
        return self._json_request(
            "POST",
            "/api/v1/synapse/vision/zero_shot",
            {
                "model_id": model_id,
                "image_base64": image_base64,
                "candidate_labels": candidate_labels,
            },
        )

    def decoder_generate_batch(
        self,
        model_id: str,
        prompts: List[str],
        max_new_tokens: int = 24,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        """Coalesce multiple prompts into Continuous In-Flight Multi-Request Batched Generation."""
        return self._json_request(
            "POST",
            "/api/v1/synapse/decoder/generate_batch",
            {
                "model_id": model_id,
                "prompts": prompts,
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
            },
        )

    def hf_export(
        self,
        model_id: str,
        output_dir: str,
        base_model_repo: Optional[str] = None,
        hf_repo_id: Optional[str] = None,
        license: Optional[str] = None,
        license_notice: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Export a loaded model as a CRC32-verified .jsyn Hugging Face Hub bundle directory."""
        return self._json_request(
            "POST",
            "/api/v1/synapse/hf/export",
            {
                "model_id": model_id,
                "output_dir": output_dir,
                "base_model_repo": base_model_repo,
                "hf_repo_id": hf_repo_id,
                "license": license,
                "license_notice": license_notice,
            },
        )

    def hf_pull(
        self,
        model_id: str,
        repo_id: Optional[str] = None,
        local_dir: Optional[str] = None,
        filename: Optional[str] = None,
        revision: str = "main",
        target_rank: int = 16,
        distill_svf: bool = True,
    ) -> Dict[str, Any]:
        """Pull a pre-factorized .jsyn, .safetensors (including MLX 1-bit & sharded), or .gguf checkpoint."""
        return self._json_request(
            "POST",
            "/api/v1/synapse/hf/pull",
            {
                "model_id": model_id,
                "repo_id": repo_id,
                "local_dir": local_dir,
                "filename": filename,
                "revision": revision,
                "target_rank": target_rank,
                "distill_svf": distill_svf,
            },
        )

    def hf_catalog(self) -> Dict[str, Any]:
        """List JouleDB's curated <30 GB permissive open-weight frontier model catalog."""
        return self._json_request("GET", "/api/v1/synapse/hf/catalog")

    def ingest_gguf(
        self,
        model_id: str,
        file_path: str,
        target_rank: int = 16,
        distill_svf: bool = True,
    ) -> Dict[str, Any]:
        """Compile a local .gguf checkpoint directly into sub-1-bit LittleBit-2 living bitplanes."""
        return self._json_request(
            "POST",
            "/api/v1/synapse/ingest/gguf",
            {
                "model_id": model_id,
                "file_path": file_path,
                "target_rank": target_rank,
                "distill_svf": distill_svf,
            },
        )

    def evict_model(self, model_id: str) -> Dict[str, Any]:
        """Evict a loaded JouleSynapse living-weights model from RAM and GPU bitplane cache."""
        return self._json_request(
            "POST",
            "/api/v1/synapse/models/evict",
            {"model_id": model_id},
        )

    def kube_apply(
        self,
        manifest: str,
        default_namespace: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Apply single or multi-document (---) Kubernetes YAML/JSON manifests into JouleKube."""
        return self._json_request(
            "POST",
            "/api/v1/kube/apply",
            {"manifest": manifest, "default_namespace": default_namespace},
        )

    def kube_status(self) -> Dict[str, Any]:
        """Inspect JouleKube cluster status, resource counts, standby watts, and ThermoCap bindings."""
        return self._json_request("GET", "/api/v1/kube/status")

    def kube_route_inference(
        self,
        namespace: str,
        pool_name: str,
        prompt: str,
        max_new_tokens: int = 32,
        speculative_draft_k: int = 0,
    ) -> Dict[str, Any]:
        """Route a prompt through a Gateway API Inference Extension InferencePool in JouleKube."""
        return self._json_request(
            "POST",
            f"/api/v1/kube/inference-pools/{namespace}/{pool_name}/route",
            {
                "prompt": prompt,
                "max_new_tokens": max_new_tokens,
                "speculative_draft_k": speculative_draft_k,
            },
        )

    def kube_invoke_agent(
        self,
        namespace: str,
        agent_name: str,
        goal: str,
        max_turns: int = 3,
    ) -> Dict[str, Any]:
        """Invoke a declarative kagent.dev/v1alpha1 Agent under its SandboxClaim ThermoCap macaroon."""
        return self._json_request(
            "POST",
            f"/api/v1/kube/agents/{namespace}/{agent_name}/invoke",
            {"goal": goal, "max_turns": max_turns},
        )

    def unsilo(
        self,
        fragments: Optional[List[Dict[str, Any]]] = None,
        intent: str = "BalancedOverview",
    ) -> Dict[str, Any]:
        """Dissolve multi-silo JSON/CSV/XML/Prose/Triples into the 10,240-bit Amorphic Continuum."""
        return self._json_request(
            "POST",
            "/api/v1/amorphic/unsilo",
            {"fragments": fragments or [], "intent": intent},
        )

    def morph_rules(
        self,
        fragments: List[Dict[str, Any]],
        morph_dsl: str,
        custom_lens_dsl: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute programmable MorphRule DSL + Custom Semantic Lens compilation."""
        return self._json_request(
            "POST",
            "/api/v1/amorphic/morph_rules",
            {
                "fragments": fragments,
                "morph_dsl": morph_dsl,
                "custom_lens_dsl": custom_lens_dsl,
            },
        )

    def bridge_matrix(self) -> Dict[str, Any]:
        """Inspect the 10-DB + 7-AI Universal Ecosystem Compatibility Bridge matrix."""
        return self._json_request("GET", "/api/v1/bridge/matrix")

    def trust_audit(self) -> Dict[str, Any]:
        """Execute continuous SOC2, HIPAA, GDPR Art.17, SEC 17a-4(f), IEC 62443 & FedRAMP/MLS trust checks."""
        return self._json_request("POST", "/api/v1/trust/compliance_audit", {})

    def sbom(self) -> Dict[str, Any]:
        """Fetch CycloneDX v1.6 SBOM + .jsyn AI-BOM."""
        return self._json_request("GET", "/api/v1/trust/sbom")

    def migrate_run(
        self,
        source_format: str,
        payload: str,
        collection_or_table: str = "migrated_records",
        cdc_events: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Run zero-downtime migration with multiset BLAKE3 reconciliation & ML-DSA-65 cutover certificate."""
        return self._json_request(
            "POST",
            "/api/v1/migrate/run",
            {
                "source_format": source_format,
                "collection_or_table": collection_or_table,
                "payload": payload,
                "cdc_events": cdc_events or [],
            },
        )

    def migrate_certify(self) -> Dict[str, Any]:
        """Certify zero-downtime migration across PostgreSQL, MongoDB, Elasticsearch & CSV."""
        return self._json_request("POST", "/api/v1/migrate/certify", {})

    def v1_abi_pitr(self) -> Dict[str, Any]:
        """Certify wire/storage ABI stability, CRC-32 bit-rot protection & microsecond PITR."""
        return self._json_request("POST", "/api/v1/certify/v1_abi_pitr", {})

    def sql2023_powerhouse(self) -> Dict[str, Any]:
        """Run SQL:2023 Window Frames, 3D OLAP CUBE, Recursive BOM CTE & Runtime AQE certification."""
        return self._json_request("POST", "/api/v1/bench/sql2023_powerhouse", {})

    def geo_raft_jepsen(self) -> Dict[str, Any]:
        """Run 5-node 3-region Geo-Raft linearizability, follower reads & Jepsen nemesis certification."""
        return self._json_request("POST", "/api/v1/certify/geo_raft_jepsen", {})

    def v1_powerhouse_suite(self) -> Dict[str, Any]:
        """Execute the 36-Pillar Global Database Powerhouse smoke suite."""
        return self._json_request("POST", "/api/v1/bench/v1_powerhouse", {})

    # ── v0.18.0: JouleRoute, Harness Super-Adapters, Kinetic Ontology, EARS & SQL LSP ──

    def router_register_provider(
        self,
        provider_id: str,
        vendor: str,
        model_name: str,
        tier: str,
        api_key: Optional[str] = None,
        base_url: str = "https://api.openai.com/v1",
        rpm_limit: int = 60,
        cost_micro_usd_per_1k_tokens: int = 0,
        estimated_uj_per_token: int = 50,
        live_http_dispatch: bool = False,
    ) -> Dict[str, Any]:
        """Register an encrypted provider in the JouleRoute 4-tier quota waterfall."""
        return self._json_request(
            "POST",
            "/api/v1/router/providers/register",
            {
                "provider_id": provider_id,
                "vendor": vendor,
                "model_name": model_name,
                "base_url": base_url,
                "tier": tier,
                "api_key": api_key,
                "live_http_dispatch": live_http_dispatch,
                "rpm_limit": rpm_limit,
                "cost_micro_usd_per_1k_tokens": cost_micro_usd_per_1k_tokens,
                "estimated_uj_per_token": estimated_uj_per_token,
            },
        )

    def router_complete(
        self,
        messages: List[Dict[str, str]],
        model: str = "jouledb-cascade-v1",
        apply_rtk_compression: bool = True,
        max_cost_micro_usd: Optional[int] = None,
        max_energy_uj: Optional[int] = None,
        bypass_lang_cache: bool = False,
    ) -> Dict[str, Any]:
        """Dispatch chat completion through Tier 0 LangCache + RTK + 4-Tier Waterfall + ThermoCap."""
        return self._json_request(
            "POST",
            "/v1/router/chat/completions",
            {
                "model": model,
                "messages": messages,
                "apply_rtk_compression": apply_rtk_compression,
                "max_cost_micro_usd": max_cost_micro_usd,
                "max_energy_uj": max_energy_uj,
                "bypass_lang_cache": bypass_lang_cache,
            },
        )

    def rtk_compress(self, text: str) -> Dict[str, Any]:
        """Run deterministic RTK context token compression on noisy agent/CLI logs."""
        return self._json_request("POST", "/api/v1/router/rtk/compress", {"text": text})

    def register_super_adapter(
        self,
        adapter_id: str,
        harness_name: str,
        rows: int,
        cols: int,
        rank: int = 32,
        lora_alpha: float = 64.0,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Register a specialist Rank-r Harness LoRA adapter (e.g. pi, opencode, hermes, kiro)."""
        return self._json_request(
            "POST",
            "/api/v1/synapse/super-adapters/register",
            {
                "adapter_id": adapter_id,
                "harness_name": harness_name,
                "rows": rows,
                "cols": cols,
                "rank": rank,
                "lora_alpha": lora_alpha,
                "seed": seed,
            },
        )

    def compose_super_adapter(
        self,
        super_adapter_id: str,
        adapter_ids: List[str],
        mode: str = "rank_concat",
        weights: Optional[List[float]] = None,
        cosine_threshold: float = 0.12,
        fuse_into_littlebit_tensor: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compose specialist harness adapters via orthogonal rank concatenation (harness-hub parity)."""
        return self._json_request(
            "POST",
            "/api/v1/synapse/super-adapters/compose",
            {
                "super_adapter_id": super_adapter_id,
                "adapter_ids": adapter_ids,
                "mode": mode,
                "weights": weights,
                "cosine_threshold": cosine_threshold,
                "fuse_into_littlebit_tensor": fuse_into_littlebit_tensor,
            },
        )

    def ontology_register_object(self, obj: Dict[str, Any]) -> Dict[str, Any]:
        """Register a governed OntologyObject mapped to a JouleDB backing SQL table."""
        return self._json_request("POST", "/api/v1/ontology/objects", obj)

    def ontology_register_action(self, action: Dict[str, Any]) -> Dict[str, Any]:
        """Register a governed KineticAction with EARS preconditions & optional FinancialLedger hook."""
        return self._json_request("POST", "/api/v1/ontology/actions", action)

    def ontology_execute_action(
        self,
        action_id: str,
        actor_id: str,
        actor_roles: List[str],
        arguments: Dict[str, Any],
        dry_run_on_branch: bool = False,
    ) -> Dict[str, Any]:
        """Execute a KineticAction (optionally simulated inside an isolated 0.55ms CoW branch)."""
        return self._json_request(
            "POST",
            f"/api/v1/ontology/actions/{action_id}/execute",
            {
                "actor_id": actor_id,
                "actor_roles": actor_roles,
                "arguments": arguments,
                "dry_run_on_branch": dry_run_on_branch,
            },
        )

    def ontology_domain_power(self, domain: str) -> Dict[str, Any]:
        """Fetch a dynamically scoped Kiro Power MCP toolset + steering bundle for a domain."""
        return self._json_request("GET", f"/api/v1/ontology/powers/{domain}")

    def sql_diagnostics(self, sql: str) -> Dict[str, Any]:
        """Run pre-execution OpenCode/LSP SQL syntax, catalog, blast-radius, and ontology diagnostics."""
        return self._json_request("POST", "/api/v1/diagnostics/sql", {"sql": sql})

    def rerank(
        self,
        query: str,
        documents: List[Any],
        model: str = "jouledb-rerank-v1",
        top_n: Optional[int] = None,
        return_documents: bool = True,
    ) -> Dict[str, Any]:
        """Rank candidate documents via Voyage AI / Cohere v2 compatible POST /v1/rerank."""
        return self._json_request(
            "POST",
            "/v1/rerank",
            {
                "model": model,
                "query": query,
                "documents": documents,
                "top_n": top_n,
                "return_documents": return_documents,
            },
        )

    def fork_world(
        self,
        name: str,
        parent: str = "main",
        oci_image: Optional[str] = None,
        energy_budget_uj: Optional[int] = None,
        guardrails_strict: bool = False,
    ) -> Dict[str, Any]:
        """Fork an atomic WorldCommit workspace unifying VFS + OCI + SQL + FinancialLedger + OpLog."""
        return self._json_request(
            "POST",
            "/api/v1/worlds/fork",
            {
                "name": name,
                "parent": parent,
                "oci_image": oci_image,
                "energy_budget_uj": energy_budget_uj,
                "guardrails_strict": guardrails_strict,
            },
        )

    def write_world_file(
        self,
        world: str,
        path: str,
        content: str,
        actor: str = "agent",
        prompt_intent: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Write a capability-checked, secret-scrubbed virtual file into a WorldCommit workspace."""
        return self._json_request(
            "POST",
            f"/api/v1/worlds/{world}/vfs",
            {"path": path, "content": content, "actor": actor, "prompt_intent": prompt_intent},
        )

    def diff_world(self, world: str) -> Dict[str, Any]:
        """Compute a unified multi-sorted 3-way diff across VFS, SQL tables, Ledger, and KineticOutbox."""
        return self._json_request("GET", f"/api/v1/worlds/{world}/diff")

    def merge_world(
        self,
        world: str,
        target: Optional[str] = None,
        allow_conflicts: bool = False,
        delete_after: bool = False,
    ) -> Dict[str, Any]:
        """Execute a 4-sort algebraic MERGE WORLD (VFS + cell-granular SQL + commutative Ledger + Outbox)."""
        return self._json_request(
            "POST",
            f"/api/v1/worlds/{world}/merge",
            {"target": target, "allow_conflicts": allow_conflicts, "delete_after": delete_after},
        )

    def undo_world(self, world: str = "main", actor: str = "human") -> Dict[str, Any]:
        """Non-destructively revert the most recent VFS edit or staged outbox action on a world."""
        return self._json_request("POST", f"/api/v1/worlds/{world}/undo", {"actor": actor})

    def stage_world_outbox(
        self,
        world: str,
        idempotency_key: str,
        target_uri: str,
        payload: Any,
        kind: str = "webhook",
    ) -> Dict[str, Any]:
        """Stage a transactional external side effect that only releases when MERGE WORLD commits."""
        return self._json_request(
            "POST",
            f"/api/v1/worlds/{world}/outbox",
            {
                "idempotency_key": idempotency_key,
                "kind": kind,
                "target_uri": target_uri,
                "payload": payload,
            },
        )

    def start_world_nfs(self, port: int = 0) -> Dict[str, Any]:
        """Start the zero-daemon loopback RFC 1813 NFSv3 + MOUNTv3 server for WorldCommit workspaces."""
        return self._json_request("POST", "/api/v1/worlds/nfs/start", {"port": port})

    def exec_world(
        self,
        world: str,
        program: str,
        args: Optional[List[str]] = None,
        cwd: str = "/",
        timeout_ms: int = 15000,
    ) -> Dict[str, Any]:
        """Execute a POSIX binary or WASI module over a WorldCommit CoW VFS overlay with zero ambient authority."""
        return self._json_request(
            "POST",
            f"/api/v1/worlds/{world}/exec",
            {
                "program": program,
                "args": args or [],
                "cwd": cwd,
                "timeout_ms": timeout_ms,
            },
        )

    def snapshot_world(
        self,
        world: str,
        wasm_path: str,
        tag: Optional[str] = None,
        args: Optional[List[str]] = None,
        timeout_ms: int = 15000,
    ) -> Dict[str, Any]:
        """Capture a content-addressed BLAKE3 Wasm linear-memory + globals + WorldCommit snapshot."""
        return self._json_request(
            "POST",
            f"/api/v1/worlds/{world}/snapshots",
            {
                "wasm_path": wasm_path,
                "tag": tag,
                "args": args or [],
                "timeout_ms": timeout_ms,
            },
        )

    def resume_world_snapshot(
        self,
        world: str,
        snapshot_id: str,
        entrypoint: Optional[str] = None,
        args: Optional[List[str]] = None,
        timeout_ms: int = 15000,
    ) -> Dict[str, Any]:
        """Resume a content-addressed Wasm agent snapshot inside its original or forked WorldCommit branch."""
        return self._json_request(
            "POST",
            f"/api/v1/worlds/{world}/snapshots/{snapshot_id}/resume",
            {
                "entrypoint": entrypoint,
                "args": args or [],
                "timeout_ms": timeout_ms,
            },
        )

    def diff_world_snapshots(self, snapshot_a: str, snapshot_b: str) -> Dict[str, Any]:
        """Compute O(changed_4k_chunks) structural diff across two content-addressed Wasm snapshots."""
        import urllib.parse

        qs = urllib.parse.urlencode({"a": snapshot_a, "b": snapshot_b})
        return self._json_request("GET", f"/api/v1/worlds/snapshots/diff?{qs}")

    def verify_world_snapshot(
        self,
        snapshot_id: str,
        replay: bool = False,
        entrypoint: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Cryptographically verify BLAKE3 chunk integrity and optional deterministic replay equivalence."""
        return self._json_request(
            "POST",
            f"/api/v1/worlds/snapshots/{snapshot_id}/verify",
            {"replay": replay, "entrypoint": entrypoint},
        )

    def fanout_world_snapshot(
        self,
        snapshot_id: str,
        count: int = 4,
        branch_args: Optional[List[List[str]]] = None,
        base_world: Optional[str] = None,
        branch_prefix: Optional[str] = None,
        entrypoint: Optional[str] = None,
        merge_into: Optional[str] = None,
        cleanup_branches: bool = True,
        timeout_ms: int = 15000,
    ) -> Dict[str, Any]:
        """Speculatively fan out a Wasm snapshot across K isolated CoW child worlds in parallel and optionally merge winners."""
        return self._json_request(
            "POST",
            f"/api/v1/worlds/snapshots/{snapshot_id}/fanout",
            {
                "count": count,
                "branch_args": branch_args,
                "base_world": base_world,
                "branch_prefix": branch_prefix,
                "entrypoint": entrypoint,
                "merge_into": merge_into,
                "cleanup_branches": cleanup_branches,
                "timeout_ms": timeout_ms,
            },
        )

    def prune_world_snapshots(
        self,
        world: Optional[str] = None,
        keep_latest: int = 8,
    ) -> Dict[str, Any]:
        """Reclaim older content-addressed Wasm snapshot pages while retaining keep_latest newest snapshots."""
        return self._json_request(
            "POST",
            "/api/v1/worlds/snapshots/prune",
            {"world": world, "keep_latest": keep_latest},
        )

    def tournament_world_snapshot(
        self,
        snapshot_id: str,
        score_sql: str,
        direction: str = "MAXIMIZE",
        max_energy_uj: Optional[int] = None,
        count: int = 4,
        branch_args: Optional[List[List[str]]] = None,
        base_world: Optional[str] = None,
        branch_prefix: Optional[str] = None,
        entrypoint: Optional[str] = None,
        merge_into: Optional[str] = None,
        cleanup_branches: bool = True,
        keep_winner: bool = False,
        timeout_ms: int = 15000,
    ) -> Dict[str, Any]:
        """Run a K-branch CoW Wasm snapshot counterfactual tournament, score via SQL, compute Pareto frontier, and optionally merge winner."""
        return self._json_request(
            "POST",
            f"/api/v1/worlds/snapshots/{snapshot_id}/tournament",
            {
                "score_sql": score_sql,
                "direction": direction,
                "max_energy_uj": max_energy_uj,
                "count": count,
                "branch_args": branch_args,
                "base_world": base_world,
                "branch_prefix": branch_prefix,
                "entrypoint": entrypoint,
                "merge_into": merge_into,
                "cleanup_branches": cleanup_branches,
                "keep_winner": keep_winner,
                "timeout_ms": timeout_ms,
            },
        )

    def list_world_tournaments(self) -> Dict[str, Any]:
        """List immutable BLAKE3-attested counterfactual WorldCommit snapshot tournament receipts."""
        return self._json_request("GET", "/api/v1/worlds/tournaments")

    def ingest_scholar_seam(
        self,
        seam: str,
        payload: Optional[Any] = None,
        raw_text: Optional[str] = None,
        media_id: Optional[str] = None,
        base_uri: Optional[str] = None,
        channel_owner: Optional[str] = None,
        media_duration_ms: Optional[int] = None,
        claims: Optional[List[Dict[str, Any]]] = None,
        world: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Ingest Scholar /api/ask JSON, OpenIE Research TV JSON, Podcasting 2.0 RSS XML, WebVTT cues, Bilibili subtitle JSON, or multi-modal claims into the DeformableAttractorStore."""
        return self._json_request(
            "POST",
            "/api/v1/scholar/ingest",
            {
                "seam": seam,
                "world": world,
                "payload": payload,
                "raw_text": raw_text,
                "media_id": media_id,
                "base_uri": base_uri,
                "channel_owner": channel_owner,
                "media_duration_ms": media_duration_ms,
                "claims": claims or [],
            },
        )

    def ingest_scholar_tv_seam(
        self,
        payload: Any,
        world: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Ingest OpenIE Research TV (WAI-1) accessible film cuts (WCAG 2.2 AA, EU AI Act Art. 50, Audio Description, Braille HTML) into the durable DeformableAttractorStore."""
        return self._json_request(
            "POST",
            "/api/v1/scholar/ingest",
            {
                "seam": "openie_tv",
                "world": world,
                "payload": payload,
            },
        )

    def checkpoint_scholar(self) -> Dict[str, Any]:
        """Atomically persist all DeformableAttractorStore states, 10,240-bit VSA holograms, and Merkle leaves into a BLAKE3-verified JMS1 NVMe snapshot."""
        return self._json_request("POST", "/api/v1/scholar/checkpoint", {})

    def scholar_status(self) -> Dict[str, Any]:
        """Inspect durable JMS1 snapshot status, mitotic sub-basin division counts, WCAG/EU AI Act Art. 50 counts, and 5th-sort morphic_state_root_hex."""
        return self._json_request("GET", "/api/v1/scholar/status")

    def distinguish_scholar(
        self,
        query_text: str = "",
        limit: int = 8,
        modality_filter: Optional[str] = None,
        time_window_ms: Optional[List[int]] = None,
        spectral_probe: Optional[List[float]] = None,
        visual_probe: Optional[List[float]] = None,
        sensor_probe: Optional[List[float]] = None,
        spatial_probe: Optional[List[float]] = None,
        max_basins_to_probe: Optional[int] = None,
        calibrate_iters: int = 1,
    ) -> Dict[str, Any]:
        """Execute a metered 4-axis Morphic Distinction query, surfacing ContradictionDipoles (non-arbiter) and emitting a PricePerDistinctionReceipt."""
        return self._json_request(
            "POST",
            "/api/v1/scholar/distinguish",
            {
                "query_text": query_text,
                "limit": limit,
                "modality_filter": modality_filter,
                "time_window_ms": time_window_ms,
                "spectral_probe": spectral_probe or [],
                "visual_probe": visual_probe or [],
                "sensor_probe": sensor_probe or [],
                "spatial_probe": spatial_probe,
                "max_basins_to_probe": max_basins_to_probe,
                "calibrate_iters": calibrate_iters,
            },
        )

    def list_distinction_receipts(self) -> Dict[str, Any]:
        """List immutable BLAKE3 Merkle-chained PricePerDistinctionReceipts and RFC 9052 COSE_Sign1 envelopes."""
        return self._json_request("GET", "/api/v1/scholar/receipts")

    def verify_distinction_receipt(
        self,
        cose_sign1_hex: str,
        verifying_key_hex: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Verify an RFC 9052 COSE_Sign1 (Ed25519, scholar-jouledb-ppd/1) PricePerDistinctionReceipt envelope."""
        return self._json_request(
            "POST",
            "/api/v1/scholar/verify",
            {
                "cose_sign1_hex": cose_sign1_hex,
                "verifying_key_hex": verifying_key_hex,
            },
        )

    def scholar_conformance(self) -> Dict[str, Any]:
        """Fetch and self-verify the canonical cross-repo scholar-jouledb-ppd/1 golden conformance vector."""
        return self._json_request("GET", "/api/v1/scholar/conformance")

    def list_morphic_basins(self) -> Dict[str, Any]:
        """Inspect plastic DeformableAttractorStore basins, well depths, and non-arbiter frustration indices."""
        return self._json_request("GET", "/api/v1/scholar/basins")

    def distinguish_morphic_claims(
        self,
        query: str = "",
        top_k: int = 8,
        claims: Optional[List[Dict[str, Any]]] = None,
        media_url: Optional[str] = None,
        time_window_ms: Optional[List[int]] = None,
        frequency_band_hz: Optional[List[int]] = None,
        saliency_hint: Optional[float] = None,
        spatial: Optional[Dict[str, Any]] = None,
        stance_polarity: Optional[str] = None,
        speaker: Optional[str] = None,
        bilibili_seam: Optional[Dict[str, Any]] = None,
        podcast_seam: Optional[Dict[str, Any]] = None,
        retract_claim_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Ingest/query 5-axis MorphicClaimStore claims (Semantic + Time + Frequency + Spatial + Stance) with non-arbiter contradiction surfacing and MorphicFootprint."""
        return self._json_request(
            "POST",
            "/api/v1/morphic/distinguish",
            {
                "query": query,
                "top_k": top_k,
                "claims": claims or [],
                "media_url": media_url,
                "time_window_ms": time_window_ms,
                "frequency_band_hz": frequency_band_hz,
                "saliency_hint": saliency_hint,
                "spatial": spatial,
                "stance_polarity": stance_polarity,
                "speaker": speaker,
                "bilibili_seam": bilibili_seam,
                "podcast_seam": podcast_seam,
                "retract_claim_ids": retract_claim_ids or [],
            },
        )

    def verify_ppd_receipt(
        self,
        cose_sign1_hex: str,
        verifying_key_hex: str,
    ) -> Dict[str, Any]:
        """Verify a scholar-jouledb-ppd/1 COSE_Sign1 hex envelope against an Ed25519 verifying_key_hex via POST /api/v1/ledger/ppd/verify."""
        return self._json_request(
            "POST",
            "/api/v1/ledger/ppd/verify",
            {
                "cose_sign1_hex": cose_sign1_hex,
                "verifying_key_hex": verifying_key_hex,
            },
        )

    def world_put_chunked_blob(
        self,
        world: str,
        path: str,
        content_base64: Optional[str] = None,
        content_utf8: Optional[str] = None,
        logical_size: Optional[int] = None,
        sparse_extents_base64: Optional[List[Any]] = None,
        strategy: str = "fastcdc",
        actor: str = "python-sdk",
        unmergeable: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Ingest a FastCDC / Fixed-chunk binary or zero-Hole sparse blob into WorldCommit CAS."""
        return self._json_request(
            "POST",
            f"/api/v1/worlds/{world}/blobs",
            {
                "path": path,
                "content_base64": content_base64,
                "content_utf8": content_utf8,
                "logical_size": logical_size,
                "sparse_extents_base64": sparse_extents_base64 or [],
                "strategy": strategy,
                "actor": actor,
                "unmergeable": unmergeable,
            },
        )

    def world_read_range(
        self,
        world: str,
        path: str,
        offset: int = 0,
        length: int = 4096,
    ) -> Dict[str, Any]:
        """Execute an O(log N) sparse byte-range read without materializing untouched chunks or zero Holes."""
        import urllib.parse

        qs = urllib.parse.urlencode({"path": path, "offset": offset, "len": length})
        return self._json_request("GET", f"/api/v1/worlds/{world}/blobs/range?{qs}")

    def world_lock_asset(
        self,
        world: str,
        path: str,
        actor: str = "python-sdk",
        ttl_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Acquire a causal SuccessorLock (LEP 2026-06-19 ChainLatest check) on an unmergeable binary asset."""
        return self._json_request(
            "POST",
            f"/api/v1/worlds/{world}/locks",
            {"path": path, "actor": actor, "ttl_ms": ttl_ms},
        )

    def world_obliterate(
        self,
        world: str,
        selector: str,
        dry_run: bool = False,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Execute crash-safe two-phase GDPR / secret fragment OBLITERATE."""
        return self._json_request(
            "POST",
            f"/api/v1/worlds/{world}/obliterate",
            {"selector": selector, "dry_run": dry_run, "force": force},
        )

    def world_partition_fork(
        self,
        src_partition: str,
        dst_partition: str,
        authorized_partitions: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Execute an O(1) snapshot-isolated Copy-on-Read 16-byte Partition fork (solving Lore §26.1)."""
        return self._json_request(
            "POST",
            "/api/v1/worlds/partitions/fork",
            {
                "src_partition": src_partition,
                "dst_partition": dst_partition,
                "authorized_partitions": authorized_partitions or [],
            },
        )

    def world_ingest_lore_seam(
        self,
        world: str,
        packet: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Ingest an EpicGames/lore-shaped revision/fragment/scope/view seam packet into WorldCommit."""
        return self._json_request("POST", f"/api/v1/worlds/{world}/lore/ingest", packet)

    def world_index_media(
        self,
        world: str = "main",
        path_prefix: str = "/",
        audio_window_ms: int = 1000,
        max_spans_per_file: int = 256,
        ingest_morphic: bool = True,
        channel_owner: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Zero-tag index binary WAV/PCM, PPM/BMP/PNG, GLB/OBJ 3D meshes, and .safetensors in WorldCommit CAS."""
        return self._json_request(
            "POST",
            f"/api/v1/worlds/{world}/media/index",
            {
                "path_prefix": path_prefix,
                "audio_window_ms": audio_window_ms,
                "max_spans_per_file": max_spans_per_file,
                "ingest_morphic": ingest_morphic,
                "channel_owner": channel_owner,
            },
        )

    def world_list_media_spans(self, world: str = "main") -> Dict[str, Any]:
        """List indexed sub-chunk binary media, 3D/CAD mesh, GGUF/safetensors, MP4, PDF, and SQLite byte spans."""
        return self._json_request("GET", f"/api/v1/worlds/{world}/media/spans")

    def world_inspect_binary_header(self, path: str, world: str = "main") -> Dict[str, Any]:
        """Zero-ETL sparse magic/header/span inspector for any binary file in a WorldCommit branch."""
        from urllib.parse import quote
        return self._json_request("GET", f"/api/v1/worlds/{quote(world, safe='')}/media/inspect?path={quote(path, safe='')}")

    def world_stat_directory_tree(self, world: str = "main", prefix: str = "/") -> Dict[str, Any]:
        """O(log N + K) lexicographic FlatDirIndex prefix subtree summary."""
        from urllib.parse import quote
        return self._json_request("GET", f"/api/v1/worlds/{quote(world, safe='')}/fs/stat-tree?prefix={quote(prefix, safe='')}")

    def graph_personalized_pagerank(
        self,
        edge_table: str,
        seed_entity: str,
        alpha: float = 0.85,
        top_k: int = 16,
    ) -> "QueryResult":
        """Execute NeurIPS/ICML HippoRAG Personalized PageRank via SQL GRAPH_PPR(...)."""
        safe_tbl = edge_table.replace("'", "''")
        safe_seed = seed_entity.replace("'", "''")
        return self.execute(f"SELECT * FROM GRAPH_PPR('{safe_tbl}', '{safe_seed}', {float(alpha)}, {int(top_k)})")

    def world_list_binary_formats(self) -> Dict[str, Any]:
        """List all 35 zero-tag binary software formats natively indexed by BinaryMediaCAS."""
        return self._json_request("GET", "/api/v1/worlds/formats")

    def semantic_lotus_cascade(
        self,
        query: str,
        table: Optional[str] = None,
        column: str = "body",
        candidates: Optional[List[Dict[str, str]]] = None,
        tau_low: float = 0.18,
        tau_high: float = 0.68,
        top_k: int = 16,
    ) -> Dict[str, Any]:
        """Execute VLDB 2025 LOTUS calibrated two-threshold (tau_low, tau_high) semantic confidence cascade."""
        return self._json_request(
            "POST",
            "/api/v1/semantic/cascade",
            {
                "table": table,
                "column": column,
                "candidates": candidates or [],
                "query": query,
                "tau_low": float(tau_low),
                "tau_high": float(tau_high),
                "top_k": int(top_k),
            },
        )

    def free_join(
        self,
        spec: str,
        relations: Optional[List[Dict[str, Any]]] = None,
        output_vars: Optional[List[str]] = None,
        max_rows: int = 1000,
    ) -> Dict[str, Any]:
        """Execute SIGMOD 2023 Free Join with COLT Column-Oriented Lazy Tries."""
        return self._json_request(
            "POST",
            "/api/v1/query/free_join",
            {
                "spec": spec,
                "relations": relations or [],
                "output_vars": output_vars,
                "max_rows": int(max_rows),
            },
        )

    def semantic_palimpzest_plan(
        self,
        query: Optional[str] = None,
        predicates: Optional[List[Dict[str, Any]]] = None,
        table: Optional[str] = None,
        column: str = "body",
        candidates: Optional[List[Dict[str, str]]] = None,
        min_quality: float = 0.90,
        max_energy_uj: Optional[float] = None,
        max_latency_ms: Optional[float] = None,
        policy: str = "balanced_pareto",
        top_k: int = 25,
    ) -> Dict[str, Any]:
        """Execute CIDR 2025 Palimpzest 3D Pareto semantic query planner & executor."""
        return self._json_request(
            "POST",
            "/api/v1/semantic/plan",
            {
                "table": table,
                "column": column,
                "candidates": candidates or [],
                "query": query,
                "predicates": predicates or [],
                "min_quality": float(min_quality),
                "max_energy_uj": max_energy_uj,
                "max_latency_ms": max_latency_ms,
                "policy": policy,
                "top_k": int(top_k),
            },
        )

    def oltp_combiner_stats(self) -> Dict[str, Any]:
        """Snapshot Hendler et al. (SPAA 2010) Flat-Combining OLTP commit-wave telemetry."""
        return self._json_request("GET", "/api/v1/oltp/combiner-stats")

    def acorn_rabitq_upsert(
        self,
        index: str,
        nodes: List[Dict[str, Any]],
        dim: Optional[int] = None,
        ex_bits: int = 2,
        max_degree: int = 16,
        exact_rerank: bool = True,
    ) -> Dict[str, Any]:
        """Upsert attributed vectors into a fused ACORN-gamma + Extended RaBitQ (1/2/4/8-bit) index."""
        return self._json_request(
            "POST",
            "/api/v1/vector/acorn-rabitq/upsert",
            {
                "index": index,
                "dim": dim,
                "ex_bits": int(ex_bits),
                "max_degree": int(max_degree),
                "exact_rerank": bool(exact_rerank),
                "nodes": nodes,
            },
        )

    def acorn_rabitq_search(
        self,
        index: str,
        query: List[float],
        filter_spec: Optional[str] = None,
        predicates: Optional[List[Dict[str, Any]]] = None,
        top_k: int = 10,
        ef_search: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Search a fused ACORN-gamma + Extended RaBitQ index with zero vector decodes on filtered-out nodes."""
        return self._json_request(
            "POST",
            "/api/v1/vector/acorn-rabitq/search",
            {
                "index": index,
                "query": [float(x) for x in query],
                "filter": filter_spec,
                "predicates": predicates or [],
                "top_k": int(top_k),
                "ef_search": ef_search,
            },
        )

    def ppr_incremental_init(
        self,
        session: str,
        nodes: List[int],
        edges: List[List[int]],
        seed_weights: Dict[str, float],
        damping: float = 0.85,
        epsilon: float = 1e-7,
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """Initialize a stateful Forward-Push Incremental Personalized PageRank session."""
        return self._json_request(
            "POST",
            "/api/v1/graphrag/ppr-incremental/init",
            {
                "session": session,
                "nodes": [int(n) for n in nodes],
                "edges": [[int(u), int(v)] for u, v in edges],
                "seed_weights": {str(k): float(v) for k, v in seed_weights.items()},
                "damping": float(damping),
                "epsilon": float(epsilon),
                "top_k": int(top_k),
            },
        )

    def ppr_incremental_delta(
        self,
        session: str,
        added_edges: Optional[List[List[int]]] = None,
        removed_edges: Optional[List[List[int]]] = None,
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """Apply dynamic edge additions/deletions to an IncrementalPprSession via signed Forward-Push."""
        return self._json_request(
            "POST",
            "/api/v1/graphrag/ppr-incremental/delta",
            {
                "session": session,
                "added_edges": [[int(u), int(v)] for u, v in (added_edges or [])],
                "removed_edges": [[int(u), int(v)] for u, v in (removed_edges or [])],
                "top_k": int(top_k),
            },
        )

    def reg_vm_eval(
        self,
        expressions: str,
        filters: Optional[str] = None,
        columns: Optional[Dict[str, List[float]]] = None,
        table: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compile & evaluate arithmetic projections in 512-lane L1 SSA Register VM with CSE & peephole fusion."""
        return self._json_request(
            "POST",
            "/api/v1/sql/reg-vm/eval",
            {
                "expressions": expressions,
                "filters": filters,
                "columns": {k: [float(x) for x in v] for k, v in (columns or {}).items()},
                "table": table,
            },
        )

    def dbsp_join_delta_init(
        self,
        session: str,
        initial_left: Optional[List[Dict[str, Any]]] = None,
        initial_right: Optional[List[Dict[str, Any]]] = None,
        measure_op: str = "product",
        use_right_group_key: bool = True,
        verify_exact: bool = True,
    ) -> Dict[str, Any]:
        """Initialize a stateful Bilinear DBSP Z-set incremental join-aggregate IVM session."""
        return self._json_request(
            "POST",
            "/api/v1/dbsp/join-delta/init",
            {
                "session": session,
                "measure_op": measure_op,
                "use_right_group_key": bool(use_right_group_key),
                "initial_left": initial_left or [],
                "initial_right": initial_right or [],
                "verify_exact": bool(verify_exact),
            },
        )

    def dbsp_join_delta_apply(
        self,
        session: str,
        delta_left: Optional[List[Dict[str, Any]]] = None,
        delta_right: Optional[List[Dict[str, Any]]] = None,
        verify_exact: bool = True,
    ) -> Dict[str, Any]:
        """Apply signed Z-set tuple deltas via exact bilinear DBSP join identity."""
        return self._json_request(
            "POST",
            "/api/v1/dbsp/join-delta/apply",
            {
                "session": session,
                "delta_left": delta_left or [],
                "delta_right": delta_right or [],
                "verify_exact": bool(verify_exact),
            },
        )

    def abacus_calibrate(
        self,
        session: str,
        arms: Optional[List[Dict[str, Any]]] = None,
        observations: Optional[List[Dict[str, Any]]] = None,
        min_quality: float = 0.85,
        max_joules: Optional[float] = None,
        max_cost_usd: Optional[float] = None,
        exploration_c: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Calibrate & query the Abacus UCB1-Tuned online multi-armed bandit semantic operator router."""
        return self._json_request(
            "POST",
            "/api/v1/semantic/abacus/calibrate",
            {
                "session": session,
                "exploration_c": exploration_c,
                "arms": arms or [],
                "observations": observations or [],
                "min_quality": float(min_quality),
                "max_joules": max_joules,
                "max_cost_usd": max_cost_usd,
            },
        )

    # ── v0.38.0: Auto-Synced DBSP Join IVM & Roaring 3-Container Hybrid Bitmaps ──

    def dbsp_join_sync_tables(
        self,
        session: str,
        left_table: str,
        left_id_col: str,
        left_join_col: str,
        left_group_col: str,
        left_measure_col: str,
        right_table: str,
        right_id_col: str,
        right_join_col: str,
        right_group_col: str,
        right_measure_col: str,
        measure_op: str = "product",
        use_right_group_key: bool = True,
        verify_exact: bool = True,
    ) -> Dict[str, Any]:
        """Auto-diff two live SQL tables across INSERT/UPDATE/DELETE and maintain exact bilinear DBSP Z-set join IVM."""
        return self._json_request(
            "POST",
            "/api/v1/dbsp/join-delta/sync-tables",
            {
                "session": session,
                "left_table": left_table,
                "left_id_col": left_id_col,
                "left_join_col": left_join_col,
                "left_group_col": left_group_col,
                "left_measure_col": left_measure_col,
                "right_table": right_table,
                "right_id_col": right_id_col,
                "right_join_col": right_join_col,
                "right_group_col": right_group_col,
                "right_measure_col": right_measure_col,
                "measure_op": measure_op,
                "use_right_group_key": bool(use_right_group_key),
                "verify_exact": bool(verify_exact),
            },
        )

    def roaring_upsert(
        self,
        name: str,
        ids: Optional[List[int]] = None,
        ranges: Optional[List[List[int]]] = None,
        spec: Optional[str] = None,
        replace: bool = False,
    ) -> Dict[str, Any]:
        """Upsert a 3-container RoaringBitmap32 (Array / Bitmap / Runs RLE) and run-optimize."""
        return self._json_request(
            "POST",
            "/api/v1/index/roaring/upsert",
            {
                "name": name,
                "ids": [int(x) for x in (ids or [])],
                "ranges": [[int(lo), int(hi)] for lo, hi in (ranges or [])],
                "spec": spec,
                "replace": bool(replace),
            },
        )

    def roaring_intersect(
        self,
        bitmaps: List[str],
        exclude_bitmaps: Optional[List[str]] = None,
        op: str = "and",
        sample_limit: int = 32,
    ) -> Dict[str, Any]:
        """Execute SIMD/branchless AND / OR / AND-NOT across named RoaringBitmap32 containers."""
        return self._json_request(
            "POST",
            "/api/v1/index/roaring/intersect",
            {
                "bitmaps": bitmaps,
                "exclude_bitmaps": exclude_bitmaps or [],
                "op": op,
                "sample_limit": int(sample_limit),
            },
        )

    # ── v0.39.0: Zero-Scan CDC Watcher Stats, Succinct Range Filters & 59-Format CAS Domains ──

    def dbsp_cdc_watcher_stats(self) -> Dict[str, Any]:
        """Inspect zero-scan O(|Delta|) DBSP_JOIN_SYNC base-table CDC watcher watermarks and drained counts."""
        return self._json_request("GET", "/api/v1/dbsp/cdc-watchers/stats")

    def range_filter_build(
        self,
        name: str,
        keys: Optional[List[int]] = None,
        spec: Optional[str] = None,
        table: Optional[str] = None,
        column: Optional[str] = None,
        partition_rows: int = 0,
        resolution_bits: int = 10,
    ) -> Dict[str, Any]:
        """Build a SIGMOD 2024 Grafite/SuRF-class Elias-Fano SuccinctRangeFilter (0 false negatives)."""
        return self._json_request(
            "POST",
            "/api/v1/index/range-filter/build",
            {
                "name": name,
                "keys": [int(x) for x in (keys or [])],
                "spec": spec,
                "table": table,
                "column": column,
                "partition_rows": int(partition_rows),
                "resolution_bits": int(resolution_bits),
            },
        )

    def range_filter_probe(self, name: str, lo: int, hi: int) -> Dict[str, Any]:
        """Probe a named SuccinctRangeFilter over [lo, hi] with 0 false negatives and partition pruning telemetry."""
        return self._json_request(
            "POST",
            "/api/v1/index/range-filter/probe",
            {"name": name, "lo": int(lo), "hi": int(hi)},
        )

    def binary_cas_domain_summary(self) -> Dict[str, Any]:
        """Return the 75-format zero-tag Binary CAS catalog grouped by software domain."""
        return self._json_request("GET", "/api/v1/world/binary-cas/domain-summary")

    # ── v0.40.0: FastLanes-1024 Transposed Bitpacking & Multi-Way Zero-Scan CDC DBSP Join IVM ──

    def fastlanes_encode(
        self,
        handle: str,
        values: Optional[List[int]] = None,
        spec: Optional[str] = None,
        table: Optional[str] = None,
        column: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Encode an i64 column or slice into SIGMOD 2023 FastLanes-1024 16-lane transposed bit-planes."""
        return self._json_request(
            "POST",
            "/api/v1/index/fastlanes/encode",
            {
                "handle": handle,
                "values": [int(x) for x in (values or [])],
                "spec": spec,
                "table": table,
                "column": column,
            },
        )

    def fastlanes_scan(self, handle: str, lo: int, hi: int) -> Dict[str, Any]:
        """Execute a fused WHERE val BETWEEN lo AND hi + exact i128 SUM scan over a FastLanes-1024 column."""
        return self._json_request(
            "POST",
            "/api/v1/index/fastlanes/scan",
            {"handle": handle, "lo": int(lo), "hi": int(hi)},
        )

    def dbsp_multi_join_sync(
        self,
        session: str,
        specs: List[Dict[str, Any]],
        group_table_idx: int = 0,
        measure_op: str = "product",
        verify_exact: bool = True,
    ) -> Dict[str, Any]:
        """Synchronize a multi-way (2..=6 tables) telescoping zero-scan CDC DBSP Z-Set join + GROUP BY IVM session."""
        return self._json_request(
            "POST",
            "/api/v1/dbsp/multi-join/sync",
            {
                "session": session,
                "specs": specs,
                "group_table_idx": int(group_table_idx),
                "measure_op": measure_op,
                "verify_exact": bool(verify_exact),
            },
        )

    # ── v0.41.0: VLDB 2020 PGM-Index Learned Range Index & Durable JMJD\x01 Multi-Way DBSP Checkpoint ──

    def pgm_build(
        self,
        name: str,
        epsilon: int = 64,
        keys: Optional[List[int]] = None,
        table: Optional[str] = None,
        column: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build a VLDB 2020 Optimal Piecewise Geometric Model Learned Index (PGM-Index) via O(N) shrinking-cone PLA."""
        return self._json_request(
            "POST",
            "/api/v1/index/pgm/build",
            {
                "name": name,
                "epsilon": int(epsilon),
                "keys": [int(x) for x in (keys or [])],
                "table": table,
                "column": column,
            },
        )

    def pgm_query(self, name: str, lo: int, hi: int) -> Dict[str, Any]:
        """Query a registered PGM-Index for exact [lo, hi] COUNT + i128 SUM with 0 false positives/negatives."""
        return self._json_request(
            "POST",
            "/api/v1/index/pgm/query",
            {"name": name, "lo": int(lo), "hi": int(hi)},
        )

    def dbsp_multi_join_checkpoint(
        self,
        session: str,
        path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Atomically persist a multi-way DBSP Z-Set IVM session to a JMJD\\x01 + SHA-256 + CRC-32 NVMe snapshot."""
        return self._json_request(
            "POST",
            "/api/v1/dbsp/multi-join/checkpoint",
            {"session": session, "path": path},
        )

    def dbsp_multi_join_restore(
        self,
        session: str,
        path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Cold-restore a multi-way DBSP Z-Set IVM session from a JMJD\\x01 snapshot (0 SQL rows scanned)."""
        return self._json_request(
            "POST",
            "/api/v1/dbsp/multi-join/restore",
            {"session": session, "path": path},
        )

    # ── v0.42.0: VLDB 2020 §4 DynamicPGM-Index & Append-Only JMDL\x01 DBSP Delta-Log Checkpoint ──

    def dynamic_pgm_mutate(
        self,
        name: str,
        op: str = "upsert",
        epsilon: int = 64,
        pairs: Optional[List[List[float]]] = None,
        keys: Optional[List[int]] = None,
        table: Optional[str] = None,
        key_column: Optional[str] = None,
        value_column: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Seed, stream-upsert, delete keys from, or compact a VLDB 2020 §4 DynamicPGM-Index."""
        return self._json_request(
            "POST",
            "/api/v1/index/dynamic-pgm/mutate",
            {
                "name": name,
                "op": op,
                "epsilon": int(epsilon),
                "pairs": [[int(k), float(v)] for (k, v) in (pairs or [])],
                "keys": [int(k) for k in (keys or [])],
                "table": table,
                "key_column": key_column,
                "value_column": value_column,
            },
        )

    def dynamic_pgm_query(self, name: str, lo: int, hi: int) -> Dict[str, Any]:
        """Execute an exact [lo, hi] range COUNT + SUM query on a mutable VLDB 2020 §4 DynamicPGM-Index."""
        return self._json_request(
            "POST",
            "/api/v1/index/dynamic-pgm/query",
            {"name": name, "lo": int(lo), "hi": int(hi)},
        )

    def dbsp_multi_join_delta_checkpoint(
        self,
        session: str,
        action: str = "append",
        base_path: Optional[str] = None,
        delta_path: Optional[str] = None,
        max_delta_frames: int = 16,
        force_compact: bool = False,
    ) -> Dict[str, Any]:
        """Append a sub-millisecond JMDL\\x01 Z-set delta-log checkpoint frame, cold-replay, or inspect status."""
        return self._json_request(
            "POST",
            "/api/v1/dbsp/multi-join/delta-checkpoint",
            {
                "session": session,
                "action": action,
                "base_path": base_path,
                "delta_path": delta_path,
                "max_delta_frames": int(max_delta_frames),
                "force_compact": bool(force_compact),
            },
        )

    # ── v0.43.0: PVLDB 2020 §5 MultiDimPGM Spatial Index, JFL3\x01 Cascaded FastLanes-1024, & 91-Format CAS ──

    def multidim_pgm_build(
        self,
        name: str,
        epsilon: int = 64,
        points: Optional[List[List[float]]] = None,
        table: Optional[str] = None,
        x_column: Optional[str] = None,
        y_column: Optional[str] = None,
        z_column: Optional[str] = None,
        value_column: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build a PVLDB 2020 §5 MultiDimPGM 3D Z-order + BIGMIN learned spatial index."""
        pts = [
            [int(p[0]), int(p[1]), int(p[2]), float(p[3]) if len(p) > 3 else 1.0]
            for p in (points or [])
        ]
        return self._json_request(
            "POST",
            "/api/v1/index/multidim-pgm/build",
            {
                "name": name,
                "epsilon": int(epsilon),
                "points": pts,
                "table": table,
                "x_column": x_column,
                "y_column": y_column,
                "z_column": z_column,
                "value_column": value_column,
            },
        )

    def multidim_pgm_query(
        self,
        name: str,
        x_lo: int,
        x_hi: int,
        y_lo: int,
        y_hi: int,
        z_lo: int,
        z_hi: int,
    ) -> Dict[str, Any]:
        """Execute an exact 3D orthogonal box COUNT + SUM query on a MultiDimPGM-Index."""
        return self._json_request(
            "POST",
            "/api/v1/index/multidim-pgm/query",
            {
                "name": name,
                "x_lo": int(x_lo),
                "x_hi": int(x_hi),
                "y_lo": int(y_lo),
                "y_hi": int(y_hi),
                "z_lo": int(z_lo),
                "z_hi": int(z_hi),
            },
        )

    def fastlanes_cascade_scan(
        self,
        handle: str,
        action: str = "encode_and_scan",
        values: Optional[List[int]] = None,
        table: Optional[str] = None,
        column: Optional[str] = None,
        lo: int = 0,
        hi: int = 0,
    ) -> Dict[str, Any]:
        """Encode into or range-scan a SIGMOD 2023 × BtrBlocks Cascaded FastLanes-1024 (JFL3\\x01) column."""
        return self._json_request(
            "POST",
            "/api/v1/index/fastlanes-cascade/scan",
            {
                "handle": handle,
                "action": action,
                "values": [int(v) for v in (values or [])],
                "table": table,
                "column": column,
                "lo": int(lo),
                "hi": int(hi),
            },
        )

    def inspect_protobuf_openvdb_ebpf_spans(
        self,
        path: str,
        world: str = "main",
        max_spans: int = 64,
    ) -> Dict[str, Any]:
        """Inspect zero-ETL binary headers and HTTP 206 byte spans across the 100-format Binary CAS."""
        return self._json_request(
            "POST",
            "/api/v1/worlds/media/inspect-protobuf-openvdb-ebpf",
            {"world": world, "path": path, "max_spans": int(max_spans)},
        )

    # ── v0.44.0: SIGMOD 2020 FloodIndex, Out-of-Core .jcol v3 (JFL3\\x01), & 100-Format Binary CAS ──

    def flood_build(
        self,
        name: str,
        grid_bins_0: int = 16,
        grid_bins_1: int = 16,
        sort_axis: Optional[int] = None,
        epsilon: int = 32,
        points: Optional[List[List[float]]] = None,
        table: Optional[str] = None,
        x_column: Optional[str] = None,
        y_column: Optional[str] = None,
        z_column: Optional[str] = None,
        value_column: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build a SIGMOD 2020 Flood multi-dimensional learned grid + PLA spatial index."""
        pts = [
            [int(p[0]), int(p[1]), int(p[2]), float(p[3]) if len(p) > 3 else 1.0]
            for p in (points or [])
        ]
        return self._json_request(
            "POST",
            "/api/v1/index/flood/build",
            {
                "name": name,
                "grid_bins_0": int(grid_bins_0),
                "grid_bins_1": int(grid_bins_1),
                "sort_axis": sort_axis,
                "epsilon": int(epsilon),
                "points": pts,
                "table": table,
                "x_column": x_column,
                "y_column": y_column,
                "z_column": z_column,
                "value_column": value_column,
                "session_id": session_id,
            },
        )

    def flood_query(
        self,
        name: str,
        x_lo: int,
        x_hi: int,
        y_lo: int,
        y_hi: int,
        z_lo: int,
        z_hi: int,
    ) -> Dict[str, Any]:
        """Execute an exact 3D orthogonal box COUNT + SUM query on a FloodIndex."""
        return self._json_request(
            "POST",
            "/api/v1/index/flood/query",
            {
                "name": name,
                "x_lo": int(x_lo),
                "x_hi": int(x_hi),
                "y_lo": int(y_lo),
                "y_hi": int(y_hi),
                "z_lo": int(z_lo),
                "z_hi": int(z_hi),
            },
        )

    def jcol_v3_scan(
        self,
        handle: str,
        action: str = "encode_and_scan",
        values: Optional[List[int]] = None,
        table: Optional[str] = None,
        column: Optional[str] = None,
        seg_rows: int = 16384,
        lo: int = 0,
        hi: int = 0,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Encode into or out-of-core range-scan a .jcol v3 (JCL3\\x01 + JFL3\\x01) cascade column."""
        return self._json_request(
            "POST",
            "/api/v1/index/jcol-v3/scan",
            {
                "handle": handle,
                "action": action,
                "values": [int(v) for v in (values or [])],
                "table": table,
                "column": column,
                "seg_rows": int(seg_rows),
                "lo": int(lo),
                "hi": int(hi),
                "session_id": session_id,
            },
        )

    def inspect_quantum_cad_proteomics_spans(
        self,
        path: str,
        world: str = "main",
        max_spans: int = 64,
    ) -> Dict[str, Any]:
        """Inspect zero-ETL binary headers and HTTP 206 spans across the 100-format Binary CAS."""
        return self._json_request(
            "POST",
            "/api/v1/worlds/media/inspect-quantum-cad-proteomics",
            {"world": world, "path": path, "max_spans": int(max_spans)},
        )

    def close(self) -> None:  # stateless HTTP; kept for DB-API-style use
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def connect(url: str = "http://localhost:8080", token: Optional[str] = None, timeout: float = 60.0) -> Connection:
    return Connection(url, token=token, timeout=timeout)
