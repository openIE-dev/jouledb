"""Integration tests: need a running server at $JOULEDB_URL (default :8080)."""
import os
import uuid

import pyarrow as pa
import pytest

import jouledb

URL = os.environ.get("JOULEDB_URL", "http://localhost:8080")


@pytest.fixture()
def db():
    return jouledb.connect(URL)


@pytest.fixture()
def table(db):
    name = "py_" + uuid.uuid4().hex[:8]
    db.query(f"CREATE TABLE {name} (id INT, name TEXT, v FLOAT, ok BOOLEAN)")
    r = db.query(f"INSERT INTO {name} VALUES (1, 'a', 1.5, true), (2, NULL, 2.5, false), (3, 'c', NULL, true)")
    assert r.affected_rows in (3, None)
    yield name
    db.query(f"DROP TABLE {name}")


def test_arrow_types(db, table):
    r = db.query(f"SELECT id, name, v FROM {table} ORDER BY id")
    t = r.arrow
    assert isinstance(t, pa.Table)
    assert t.column_names == ["id", "name", "v"]
    assert t.schema.field("id").type == pa.int64()
    assert t.schema.field("v").type == pa.float64()
    assert t.column("name").to_pylist() == ["a", None, "c"]
    assert t.column("v").null_count == 1


def test_receipt(db, table):
    r = db.query(f"SELECT SUM(v) FROM {table}")
    assert r.arrow.column(0).to_pylist() == [4.0]
    assert isinstance(r.receipt, dict)
    assert "energy_joules" in r.receipt and r.receipt["energy_joules"] >= 0
    assert r.receipt.get("device_target")


def test_pandas_polars(db, table):
    r = db.query(f"SELECT id, v FROM {table} ORDER BY id")
    df = r.to_pandas()
    assert list(df["id"]) == [1, 2, 3]
    pl_df = r.to_polars()
    assert pl_df.shape == (3, 2)
    assert pl_df["id"].to_list() == [1, 2, 3]


def test_error(db):
    with pytest.raises(jouledb.JouleDBError):
        db.query("SELECT * FROM no_such_table_xyz")


def test_empty_result(db, table):
    r = db.query(f"SELECT id FROM {table} WHERE id > 100")
    assert r.num_rows == 0


def test_synapse_ward_embed_chat_and_messages_sdk(db):
    status = db.synapse_status()
    assert status.get("status") == "ok"

    emb = db.embed("thermodynamic database energy")
    assert emb.get("object") == "list"
    assert len(emb["data"][0]["embedding"]) >= 8
    assert emb["x_jouledb_energy"]["aggregate_rails"]["wall_duration_ns"] > 0

    chat = db.chat("Hello JouleSynapse")
    assert chat.get("object") == "chat.completion"
    assert len(chat["choices"][0]["message"]["content"]) > 0

    msg = db.messages("Verify 45 nJ JoulePulse guardrail")
    assert msg.get("type") == "message"

    minted = db.ward_mint_token(
        "py-sdk-tok-1",
        "pytest-agent",
        [{"kind": "max_total_nanojoules", "value": 50_000_000}],
    )
    assert minted.get("ok") is True

    ledger = db.ward_ledger()
    assert ledger.get("ok") is True
    assert ledger["ledger"]["total_events"] >= 2

    chunks = db.chat_stream("Stream metered SSE chunks")
    assert len(chunks) >= 2
    assert any("x_jouledb_token_nj" in c for c in chunks)

    schema = {
        "name": "plan",
        "schema": {
            "type": "object",
            "properties": {
                "tier": {"type": "string", "enum": ["mcu", "uma", "cloud"]},
                "budget_mj": {"type": "integer"},
            },
            "required": ["tier", "budget_mj"],
        },
    }
    structured = db.chat_structured("Run on uma with 320 mJ", schema)
    import json as _json

    parsed = _json.loads(structured["choices"][0]["message"]["content"])
    assert parsed["tier"] == "uma"
    assert parsed["budget_mj"] == 320

    tools = [
        {
            "type": "function",
            "function": {
                "name": "query_ledger",
                "description": "Query energy ledger by tier",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tier": {"type": "string", "enum": ["mcu", "uma", "cloud"]},
                        "limit": {"type": "integer"},
                    },
                    "required": ["tier", "limit"],
                },
            },
        }
    ]
    tool_resp = db.chat_tools("Query energy ledger on uma with limit 5", tools)
    tcall = tool_resp["choices"][0]["message"]["tool_calls"][0]
    assert tcall["function"]["name"] == "query_ledger"
    targs = _json.loads(tcall["function"]["arguments"])
    assert targs["tier"] == "uma"
    assert targs["limit"] == 5

    mcp_catalog = db.mcp_list_tools()
    assert mcp_catalog["ok"] is True
    assert mcp_catalog["total_tools"] >= 4

    tbl = "agent_" + uuid.uuid4().hex[:6]
    db.query(f"CREATE TABLE {tbl} (node TEXT, mw FLOAT)")
    db.query(f"INSERT INTO {tbl} VALUES ('m5-uma', 24500.0)")
    ag = db.agent_run(f"SELECT node, mw FROM {tbl}; summarize", max_turns=2)
    assert ag["ok"] is True
    assert ag["turns_executed"] == 2
    assert ag["steps"][0]["selected_tool"] == "jouledb.sql_query"
    assert ag["steps"][0]["output"]["row_count"] == 1
    db.query(f"DROP TABLE {tbl}")

    import base64
    import struct

    ppm_b64 = base64.b64encode(b"P6\n4 4\n255\n" + bytes([200, 30, 30] * 16)).decode()
    vis = db.vision_encode(ppm_b64)
    assert len(vis["embedding"]) >= 16

    pcm = b"".join(struct.pack("<h", 4000 if (i % 32) < 16 else -4000) for i in range(1600))
    wav_hdr = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(pcm),
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        16000,
        32000,
        2,
        16,
        b"data",
        len(pcm),
    )
    tr = db.audio_transcribe(base64.b64encode(wav_hdr + pcm).decode())
    assert tr["mel_bins"] == 80
    assert len(tr["text"]) > 0


def test_joulekube_reconcile_and_status(db):
    yaml_manifest = """
apiVersion: extensions.agents.x-k8s.io/v1beta1
kind: SandboxWarmPool
metadata:
  name: py-sdk-pool
  namespace: ai-agents
spec:
  replicas: 4
---
apiVersion: extensions.agents.x-k8s.io/v1beta1
kind: SandboxClaim
metadata:
  name: py-sdk-claim
  namespace: ai-agents
  annotations:
    jouledb.io/energy-budget-nj: "250mJ"
spec:
  warmPoolRef:
    name: py-sdk-pool
"""
    applied = db.kube_apply(yaml_manifest)
    assert applied["ok"] is True
    assert applied["applied_count"] == 2
    st = db.kube_status()
    assert st["ok"] is True
    assert st["etcd_disintermediated"] is True
    assert st["minted_sandbox_thermocaps"] >= 1



def test_verify_ppd_receipt_and_distinguish_morphic_claims_transport():
    import json as _json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if self.path == "/api/v1/scholar/conformance":
                self.wfile.write(
                    _json.dumps(
                        {
                            "ok": True,
                            "self_verified": True,
                            "ppd_receipt_tag": "scholar-jouledb-ppd/1",
                            "cose_byte_len": 579,
                        }
                    ).encode("utf-8")
                )
            elif self.path == "/api/v1/scholar/status":
                self.wfile.write(
                    _json.dumps(
                        {
                            "ok": True,
                            "durable": True,
                            "status": {
                                "total_states": 25000,
                                "mitotic_splits_total": 256,
                                "accessible_tv_states": 4,
                                "morphic_state_root_hex": "ab" * 32,
                            },
                        }
                    ).encode("utf-8")
                )
            elif self.path == "/api/v1/worlds/formats":
                self.wfile.write(
                    _json.dumps({"ok": True, "format_count": 100, "formats": [{"format": "parquet"}]}).encode("utf-8")
                )
            elif self.path == "/api/v1/dbsp/cdc-watchers/stats":
                self.wfile.write(
                    _json.dumps({"ok": True, "watched_table_count": 2, "watchers": [{"table": "orders", "epoch": 1}]}).encode("utf-8")
                )
            elif self.path == "/api/v1/world/binary-cas/domain-summary":
                self.wfile.write(
                    _json.dumps({"ok": True, "format_count": 100, "domain_count": 30}).encode("utf-8")
                )
            elif self.path == "/api/v1/oltp/combiner-stats":
                self.wfile.write(
                    _json.dumps(
                        {
                            "ok": True,
                            "combiner": {"waves_executed": 12, "txns_coalesced_followers": 64},
                        }
                    ).encode("utf-8")
                )

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = _json.loads(self.rfile.read(length).decode("utf-8"))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if self.path == "/api/v1/ledger/ppd/verify":
                self.wfile.write(
                    _json.dumps(
                        {
                            "ok": True,
                            "verified": True,
                            "jc_receipt": "scholar-jouledb-ppd/1",
                            "kid": "ed25519:test",
                            "verifying_key_hex": body["verifying_key_hex"],
                            "provenance_label": "Signed Provenance · Self-Checked",
                            "non_arbiter": True,
                            "unmetered": False,
                            "measured_j": None,
                            "reported_j": 0.00028,
                            "est_j": 7.2e-10,
                        }
                    ).encode("utf-8")
                )
            elif self.path == "/api/v1/scholar/ingest":
                self.wfile.write(
                    _json.dumps(
                        {
                            "ok": True,
                            "world": body.get("world") or "main",
                            "report": {"seam": body["seam"], "ingested_new": 2},
                        }
                    ).encode("utf-8")
                )
            elif self.path == "/api/v1/scholar/checkpoint":
                self.wfile.write(
                    _json.dumps(
                        {
                            "ok": True,
                            "durable": True,
                            "bytes_written": 16400,
                        }
                    ).encode("utf-8")
                )
            elif self.path == "/api/v1/scholar/verify":
                self.wfile.write(
                    _json.dumps(
                        {
                            "ok": True,
                            "valid": True,
                            "ppd_receipt_tag": "scholar-jouledb-ppd/1",
                            "provenance_posture": "Signed Provenance · Self-Checked",
                            "non_arbiter": True,
                        }
                    ).encode("utf-8")
                )
            elif self.path == "/api/v1/morphic/distinguish":
                self.wfile.write(
                    _json.dumps(
                        {
                            "ok": True,
                            "query_text": body["query"],
                            "basin_id": "attractor:CompetitiveComparison#0:blake3:9a4f2c81e7b03d16",
                            "states_distinguished": 2,
                            "contradictions_surfaced": [],
                            "retracted_count": 0,
                            "non_arbiter": True,
                            "footprint": {
                                "hologram_bytes": 1280,
                                "codebook_bytes": 128,
                                "materialized_leaf_bytes": 512,
                            },
                        }
                    ).encode("utf-8")
                )
            elif self.path == "/api/v1/worlds/w1/blobs":
                self.wfile.write(
                    _json.dumps(
                        {
                            "ok": True,
                            "receipt": {
                                "world": "w1",
                                "path": body["path"],
                                "strategy": "fastcdc_64k",
                                "hole_spans": 1,
                            },
                        }
                    ).encode("utf-8")
                )
            elif self.path == "/api/v1/worlds/w1/locks":
                self.wfile.write(
                    _json.dumps(
                        {
                            "ok": True,
                            "lock": {
                                "lock_id": "slock-000001",
                                "scope_name": "default",
                                "path": body["path"],
                                "unmergeable": True,
                            },
                        }
                    ).encode("utf-8")
                )
            elif self.path == "/api/v1/worlds/partitions/fork":
                self.wfile.write(
                    _json.dumps(
                        {
                            "ok": True,
                            "partition_transfer": {
                                "mode": "copy_on_read_snapshot_fork",
                                "payload_bytes_copied": 0,
                            },
                        }
                    ).encode("utf-8")
                )
            elif self.path == "/api/v1/worlds/w1/media/index":
                self.wfile.write(
                    _json.dumps(
                        {
                            "ok": True,
                            "media_index": {
                                "world": "w1",
                                "spans_extracted": 4,
                                "morphic_states_ingested": 4,
                            },
                        }
                    ).encode("utf-8")
                )
            elif self.path == "/api/v1/worlds/formats":
                self.wfile.write(_json.dumps({"ok": True, "format_count": 100}).encode("utf-8"))
            elif self.path == "/api/v1/index/multidim-pgm/build":
                self.wfile.write(_json.dumps({"ok": True, "name": body["name"], "mpg1_wire_bytes": 512, "stats": {"total_rows": 64, "leaf_segments": 3}}).encode("utf-8"))
            elif self.path == "/api/v1/index/multidim-pgm/query":
                self.wfile.write(_json.dumps({"ok": True, "name": body["name"], "result": {"matched_rows": 16, "sum_values": 320.0, "octant_bigmin_jumps": 4}}).encode("utf-8"))
            elif self.path == "/api/v1/index/fastlanes-cascade/scan":
                self.wfile.write(_json.dumps({"ok": True, "handle": body["handle"], "scan_receipt": {"matched_rows": 32, "compression_ratio": 14.2}}).encode("utf-8"))
            elif self.path == "/api/v1/worlds/media/inspect-protobuf-openvdb-ebpf":
                self.wfile.write(_json.dumps({"ok": True, "format": "blender_bphys_openvdb", "supported_format_catalog_count": 100}).encode("utf-8"))
            elif self.path == "/api/v1/index/flood/build":
                self.wfile.write(_json.dumps({"ok": True, "name": body["name"], "jfld_wire_bytes": 640, "stats": {"total_rows": 64, "nonempty_cells": 8, "sort_axis": 2}}).encode("utf-8"))
            elif self.path == "/api/v1/index/flood/query":
                self.wfile.write(_json.dumps({"ok": True, "name": body["name"], "result": {"matched_rows": 16, "sum_values": 320.0, "cells_visited": 4, "cells_skipped": 4}}).encode("utf-8"))
            elif self.path == "/api/v1/index/jcol-v3/scan":
                self.wfile.write(_json.dumps({"ok": True, "handle": body["handle"], "scan_receipt": {"matched_rows": 32, "segments_full_covered_o1": 1, "pread_bytes": 128}}).encode("utf-8"))
            elif self.path == "/api/v1/worlds/media/inspect-quantum-cad-proteomics":
                self.wfile.write(_json.dumps({"ok": True, "detected_format": "openqasm_qpy_quantum", "supported_format_catalog_count": 100, "span_count": 2}).encode("utf-8"))
            elif self.path == "/api/v1/index/dynamic-pgm/mutate":
                self.wfile.write(_json.dumps({"ok": True, "name": body["name"], "op": body.get("op", "upsert"), "stats": {"live_rows": 128, "occupied_levels": 2}}).encode("utf-8"))
            elif self.path == "/api/v1/index/dynamic-pgm/query":
                self.wfile.write(_json.dumps({"ok": True, "name": body["name"], "result": {"matched_rows": 48, "sum_values": 960.0}}).encode("utf-8"))
            elif self.path == "/api/v1/dbsp/multi-join/delta-checkpoint":
                self.wfile.write(_json.dumps({"ok": True, "action": body.get("action", "append"), "session": body["session"], "receipt": {"magic": "JMDL\\x01", "rows_scanned_from_sql": 0, "write_amplification_reduction_x": 85.0}}).encode("utf-8"))
            elif self.path == "/api/v1/index/fastlanes/encode":
                self.wfile.write(_json.dumps({"ok": True, "handle": body["handle"], "receipt": {"block_count": 2, "compression_ratio_vs_i64": 6.4}}).encode("utf-8"))
            elif self.path == "/api/v1/index/fastlanes/scan":
                self.wfile.write(_json.dumps({"ok": True, "handle": body["handle"], "receipt": {"match_count": 128, "blocks_skipped_o1": 1}}).encode("utf-8"))
            elif self.path == "/api/v1/dbsp/multi-join/sync":
                self.wfile.write(_json.dumps({"ok": True, "session": body["session"], "receipt": {"sync_mode": "cdc_zero_scan", "max_abs_error_vs_full_join": 0.0}}).encode("utf-8"))
            elif self.path == "/api/v1/index/pgm/build":
                self.wfile.write(_json.dumps({"ok": True, "name": body["name"], "stats": {"leaf_segments": 4, "model_bytes": 128}}).encode("utf-8"))
            elif self.path == "/api/v1/index/pgm/query":
                self.wfile.write(_json.dumps({"ok": True, "name": body["name"], "result": {"count": 64, "exact_sum": 12800}}).encode("utf-8"))
            elif self.path == "/api/v1/dbsp/multi-join/checkpoint":
                self.wfile.write(_json.dumps({"ok": True, "action": "save", "session": body["session"], "receipt": {"magic": "JMJD\\x01", "rows_scanned_from_sql": 0}}).encode("utf-8"))
            elif self.path == "/api/v1/dbsp/multi-join/restore":
                self.wfile.write(_json.dumps({"ok": True, "action": "restore", "session": body["session"], "receipt": {"magic": "JMJD\\x01", "rows_scanned_from_sql": 0}}).encode("utf-8"))
            elif self.path == "/api/v1/index/range-filter/build":
                self.wfile.write(_json.dumps({"ok": True, "name": body["name"], "stats": {"bits_per_key": 12.4, "partition_count": 8}}).encode("utf-8"))
            elif self.path == "/api/v1/index/range-filter/probe":
                self.wfile.write(_json.dumps({"ok": True, "name": body["name"], "receipt": {"may_contain": True, "pruned_partitions": 7}}).encode("utf-8"))
            elif self.path == "/api/v1/sql/reg-vm/eval":
                self.wfile.write(_json.dumps({"ok": True, "summary": {"cse_hits": 1, "peephole_fusions": 2, "sums": [110.0]}}).encode("utf-8"))
            elif self.path == "/api/v1/dbsp/join-delta/init":
                self.wfile.write(_json.dumps({"ok": True, "session": body["session"], "receipt": {"max_abs_error_vs_full_join": 0.0}}).encode("utf-8"))
            elif self.path == "/api/v1/dbsp/join-delta/apply":
                self.wfile.write(_json.dumps({"ok": True, "session": body["session"], "receipt": {"work_saved_ratio_est": 24.5, "max_abs_error_vs_full_join": 0.0}}).encode("utf-8"))
            elif self.path == "/api/v1/dbsp/join-delta/sync-tables":
                self.wfile.write(_json.dumps({"ok": True, "session": body["session"], "sync_receipt": {"left_updated": 2, "delta_receipt": {"max_abs_error_vs_full_join": 0.0}}}).encode("utf-8"))
            elif self.path == "/api/v1/index/roaring/upsert":
                self.wfile.write(_json.dumps({"ok": True, "name": body["name"], "stats": {"cardinality": 1024, "run_containers": 1}}).encode("utf-8"))
            elif self.path == "/api/v1/index/roaring/intersect":
                self.wfile.write(_json.dumps({"ok": True, "receipt": {"result_cardinality": 512, "pairwise_jaccard_01": 0.5}}).encode("utf-8"))
            elif self.path == "/api/v1/semantic/abacus/calibrate":
                self.wfile.write(_json.dumps({"ok": True, "session": body["session"], "recommendation": {"selected_arm_id": "rabitq_int8", "energy_savings_vs_max_arm_ratio": 36.2}}).encode("utf-8"))
            elif self.path == "/api/v1/vector/acorn-rabitq/upsert":
                self.wfile.write(_json.dumps({"ok": True, "index": body["index"], "total_nodes": len(body["nodes"])}).encode("utf-8"))
            elif self.path == "/api/v1/vector/acorn-rabitq/search":
                self.wfile.write(_json.dumps({"ok": True, "index": body["index"], "report": {"filtered_nodes_skipped_zero_dist": 42, "hits": [{"id": 7}]}}).encode("utf-8"))
            elif self.path == "/api/v1/graphrag/ppr-incremental/init":
                self.wfile.write(_json.dumps({"ok": True, "session": body["session"], "l1_error_vs_exact_power_iter": 1.2e-8}).encode("utf-8"))
            elif self.path == "/api/v1/graphrag/ppr-incremental/delta":
                self.wfile.write(_json.dumps({"ok": True, "session": body["session"], "receipt": {"work_saved_ratio": 18.4, "l1_error_vs_exact_power_iter": 2.4e-8}}).encode("utf-8"))
            elif self.path == "/api/v1/semantic/cascade":
                self.wfile.write(
                    _json.dumps(
                        {
                            "ok": True,
                            "receipt": {
                                "total_candidates": 4,
                                "oracle_calls_saved_pct": 75.0,
                                "hits": [{"row_id": "doc-1", "tier": "tier0_proxy_accept"}],
                            },
                        }
                    ).encode("utf-8")
                )
            elif self.path == "/api/v1/query/free_join":
                self.wfile.write(
                    _json.dumps(
                        {
                            "ok": True,
                            "receipt": {"total_bag_multiplicity": 4, "is_cyclic": True, "rows": [[1, 2, 3, 4]]},
                        }
                    ).encode("utf-8")
                )
            elif self.path == "/api/v1/semantic/plan":
                self.wfile.write(
                    _json.dumps(
                        {
                            "ok": True,
                            "receipt": {"pareto_frontier_size": 4, "energy_savings_vs_naive_pct": 88.5},
                        }
                    ).encode("utf-8")
                )
            elif self.path == "/api/v1/oltp/combiner-stats":
                self.wfile.write(
                    _json.dumps(
                        {
                            "ok": True,
                            "combiner": {"waves_executed": 12, "txns_coalesced_followers": 64},
                        }
                    ).encode("utf-8")
                )

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    try:
        assert jouledb.__version__ == "0.44.0"
        conn = jouledb.connect(f"http://127.0.0.1:{srv.server_port}")
        v = conn.verify_ppd_receipt("d284", "aa" * 32)
        assert v["verified"] is True
        assert v["provenance_label"] == "Signed Provenance · Self-Checked"
        assert v["non_arbiter"] is True

        sv = conn.verify_distinction_receipt("d28443a10127")
        assert sv["valid"] is True
        assert sv["non_arbiter"] is True

        sc = conn.scholar_conformance()
        assert sc["self_verified"] is True
        assert sc["cose_byte_len"] == 579

        tv = conn.ingest_scholar_tv_seam({"film_id": "tv-01", "cut": "90s"}, world="w1")
        assert tv["world"] == "w1"
        assert tv["report"]["seam"] == "openie_tv"

        ck = conn.checkpoint_scholar()
        assert ck["durable"] is True

        st = conn.scholar_status()
        assert st["status"]["mitotic_splits_total"] == 256

        m = conn.distinguish_morphic_claims("flux pinning", top_k=4)
        assert m["non_arbiter"] is True
        assert m["footprint"]["hologram_bytes"] == 1280

        blob = conn.world_put_chunked_blob("w1", "/assets/hero.uasset", content_utf8="UE5", logical_size=1048576)
        assert blob["receipt"]["strategy"] == "fastcdc_64k"
        lk = conn.world_lock_asset("w1", "/assets/hero.uasset")
        assert lk["lock"]["unmergeable"] is True
        pf = conn.world_partition_fork("tenant_a", "tenant_b")
        assert pf["partition_transfer"]["payload_bytes_copied"] == 0
        mi = conn.world_index_media("w1", path_prefix="/assets")
        assert mi["media_index"]["spans_extracted"] == 4
        fmts = conn.world_list_binary_formats()
        assert fmts["format_count"] == 100
        cas = conn.semantic_lotus_cascade("flux pinning", candidates=[{"id": "doc-1", "text": "flux pinning"}])
        assert cas["receipt"]["oracle_calls_saved_pct"] == 75.0
        fj = conn.free_join("edges(x,y); edges(y,z); edges(z,w); edges(w,x)", relations=[{"name": "edges", "rows": [[1, 2], [2, 3], [3, 4], [4, 1]]}])
        assert fj["receipt"]["total_bag_multiplicity"] == 4
        pz = conn.semantic_palimpzest_plan(query="telemetry && fault", candidates=[{"id": "1", "text": "telemetry fault"}])
        assert pz["receipt"]["pareto_frontier_size"] == 4
        cs = conn.oltp_combiner_stats()
        assert cs["combiner"]["txns_coalesced_followers"] == 64
        aru = conn.acorn_rabitq_upsert("idx1", [{"id": 7, "vector": [1.0, 0.0, 0.0, 0.0], "attrs": {"tenant": "a"}}])
        assert aru["total_nodes"] == 1
        ars = conn.acorn_rabitq_search("idx1", [1.0, 0.0, 0.0, 0.0], filter_spec="tenant=a")
        assert ars["report"]["filtered_nodes_skipped_zero_dist"] == 42
        pi = conn.ppr_incremental_init("s1", [1, 2, 3], [[1, 2], [2, 3]], {"1": 1.0})
        assert pi["l1_error_vs_exact_power_iter"] < 1e-6
        pd = conn.ppr_incremental_delta("s1", added_edges=[[3, 1]])
        assert pd["receipt"]["work_saved_ratio"] > 10.0
        rvm = conn.reg_vm_eval("disc=price*(1-discount); chg=price*(1-discount)*(1+tax)", columns={"price": [100.0], "discount": [0.1], "tax": [0.2]})
        assert rvm["summary"]["cse_hits"] >= 1
        dji = conn.dbsp_join_delta_init("j1", initial_left=[{"join_key": 1, "group_key": 10, "val": 5.0, "weight": 1}], initial_right=[{"join_key": 1, "group_key": 10, "val": 2.0, "weight": 1}])
        assert dji["receipt"]["max_abs_error_vs_full_join"] == 0.0
        dja = conn.dbsp_join_delta_apply("j1", delta_left=[{"join_key": 1, "group_key": 10, "val": 3.0, "weight": 1}])
        assert dja["receipt"]["work_saved_ratio_est"] > 10.0
        abc = conn.abacus_calibrate("ab1", arms=[{"arm_id": "rabitq_int8", "prior_quality": 0.92, "prior_joules": 0.002, "prior_cost_usd": 1e-6}])
        assert abc["recommendation"]["selected_arm_id"] == "rabitq_int8"
        djs = conn.dbsp_join_sync_tables("js1", "orders", "id", "cust_id", "region", "amount", "customers", "id", "id", "region", "tier")
        assert djs["sync_receipt"]["delta_receipt"]["max_abs_error_vs_full_join"] == 0.0
        rup = conn.roaring_upsert("bm_a", ranges=[[1, 1024]])
        assert rup["stats"]["run_containers"] == 1
        rin = conn.roaring_intersect(["bm_a", "bm_b"])
        assert rin["receipt"]["result_cardinality"] == 512
        cdc_st = conn.dbsp_cdc_watcher_stats()
        assert cdc_st["watched_table_count"] == 2
        rfb = conn.range_filter_build("rf_ts", spec="100..500:5", partition_rows=64)
        assert rfb["stats"]["partition_count"] == 8
        rfp = conn.range_filter_probe("rf_ts", 120, 130)
        assert rfp["receipt"]["pruned_partitions"] == 7
        dom = conn.binary_cas_domain_summary()
        assert dom["format_count"] == 100
        fle = conn.fastlanes_encode("fl_qty", spec="1..2048:1")
        assert fle["receipt"]["compression_ratio_vs_i64"] > 4.0
        fls = conn.fastlanes_scan("fl_qty", 100, 227)
        assert fls["receipt"]["match_count"] == 128
        dms = conn.dbsp_multi_join_sync("mjs1", specs=[{"table": "customers", "id_col": "id", "in_join_col": "id", "out_join_col": "id", "group_col": "region", "measure_col": "tier"}, {"table": "orders", "id_col": "id", "in_join_col": "cust_id", "out_join_col": "id", "group_col": "region", "measure_col": "amount"}])
        assert dms["receipt"]["max_abs_error_vs_full_join"] == 0.0
        pgb = conn.pgm_build("pgm_ts", epsilon=16, keys=[10, 20, 30, 40])
        assert pgb["stats"]["leaf_segments"] == 4
        pgq = conn.pgm_query("pgm_ts", 15, 35)
        assert pgq["result"]["count"] == 64
        dck = conn.dbsp_multi_join_checkpoint("mjs1")
        assert dck["receipt"]["rows_scanned_from_sql"] == 0
        drs = conn.dbsp_multi_join_restore("mjs1")
        assert drs["receipt"]["rows_scanned_from_sql"] == 0
        dpm = conn.dynamic_pgm_mutate("dpgm_ts", op="upsert", pairs=[[10, 5.0], [20, 15.0]])
        assert dpm["stats"]["live_rows"] == 128
        dpq = conn.dynamic_pgm_query("dpgm_ts", 10, 25)
        assert dpq["result"]["matched_rows"] == 48
        ddck = conn.dbsp_multi_join_delta_checkpoint("mjs1", action="append")
        assert ddck["receipt"]["rows_scanned_from_sql"] == 0
        mpb = conn.multidim_pgm_build("mpgm_py", epsilon=32, points=[[1, 2, 3, 10.0], [4, 5, 6, 20.0]])
        assert mpb["stats"]["leaf_segments"] == 3
        mpq = conn.multidim_pgm_query("mpgm_py", 0, 10, 0, 10, 0, 10)
        assert mpq["result"]["matched_rows"] == 16
        jfl = conn.fastlanes_cascade_scan("jfl_py", action="encode_and_scan", values=[7, 7, 7, 8], lo=7, hi=7)
        assert jfl["scan_receipt"]["matched_rows"] == 32
        vdb = conn.inspect_protobuf_openvdb_ebpf_spans("/sim/smoke.vdb", world="w1")
        assert vdb["supported_format_catalog_count"] == 100
        flb = conn.flood_build("flood_py", grid_bins_0=8, grid_bins_1=8, epsilon=32, points=[[1, 2, 3, 10.0], [4, 5, 6, 20.0]])
        assert flb["stats"]["nonempty_cells"] == 8
        flq = conn.flood_query("flood_py", 0, 10, 0, 10, 0, 10)
        assert flq["result"]["matched_rows"] == 16
        j3 = conn.jcol_v3_scan("j3_py", action="encode_and_scan", values=[7, 7, 7, 8], lo=7, hi=7)
        assert j3["scan_receipt"]["matched_rows"] == 32
        qpy = conn.inspect_quantum_cad_proteomics_spans("/quantum/bell.qpy", world="w1")
        assert qpy["supported_format_catalog_count"] == 100
    finally:
        srv.shutdown()
        srv.server_close()
