#!/usr/bin/env python3
"""Bare-Metal Linux RAPL (`reported_j`) Benchmark for JouleDB v0.25.0 SOTA Triad:
  1. `O(changed_4k_chunks)` `WORLD DIFF SNAPSHOT` + Cryptographic `BLAKE3` `WORLD VERIFY SNAPSHOT`
     + Dual-Branch Ephemeral `REPLAY` Determinism Attestation vs Zero-Ambient POSIX `/bin/sh`
  2. Direct `.jcol` SQL `VIEW` Pushdown (`TPC-H Q15` Double-Reference `revenue0` `VIEW` Join + `MAX` Subquery)
  3. L3-Resident `PackedU32Unique1` (`8 B/slot` Flat Linear-Probing) Sparse `u32` Join & `JFL2 + ALP + FSST` `.jcol` Scan
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.parse
from pathlib import Path

import psycopg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import Window, make_meter  # noqa: E402


def percentile(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return round(s[f], 4)
    return round(s[f] + (s[c] - s[f]) * (k - f), 4)


def wait_tcp(host: str, port: int, timeout_s: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.05)
    return False


def keepalive_json(
    conn: http.client.HTTPConnection,
    method: str,
    path: str,
    payload: dict | None = None,
    raw_bytes: bytes | None = None,
):
    hdrs = {"Connection": "keep-alive"}
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    elif raw_bytes is not None:
        body = raw_bytes
        hdrs["Content-Type"] = "application/octet-stream"
    else:
        body = b""
    hdrs["Content-Length"] = str(len(body))
    conn.request(method, path, body=body, headers=hdrs)
    resp = conn.getresponse()
    raw = resp.read()
    if resp.status >= 400:
        raise RuntimeError(f"HTTP {resp.status} on {path}: {raw.decode('utf-8', errors='replace')}")
    return resp.status, (json.loads(raw.decode("utf-8")) if raw else {})


def dir_bytes_and_jfl2(path: str) -> tuple[int, int]:
    total = 0
    jfl2_cnt = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            if os.path.isfile(fp):
                total += os.path.getsize(fp)
                if fn.endswith(".jcol"):
                    with open(fp, "rb") as fh:
                        if b"JFL2" in fh.read():
                            jfl2_cnt += 1
    return total, jfl2_cnt


def leb_u32(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            b |= 0x80
        out.append(b)
        if not val:
            return bytes(out)


def leb_i32(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        done = (val == 0 and (b & 0x40) == 0) or (val == -1 and (b & 0x40) != 0)
        out.append(b if done else (b | 0x80))
        if done:
            return bytes(out)


def wasm_sec(sec_id: int, payload: bytes) -> bytes:
    return bytes([sec_id]) + leb_u32(len(payload)) + payload


def wasm_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return leb_u32(len(b)) + b


def build_two_stage_diff_verify_wasm() -> bytes:
    """2-page (128 KiB = 32 x 4 KiB chunks) Wasm module:
      - Fresh (`jdb_is_resumed() == 0`): writes `777` at `mem[8192]` (chunk 2), sets `global[0] = 42`,
        and calls `jdb_snapshot_yield("cp1", 77)`.
      - Resumed (`jdb_is_resumed() == 1`): updates `mem[8192] = 999` (modifies chunk 2), writes `123456`
        at `mem[40960]` (adds chunk 10), sets `global[0] = 108`, runs `jdb_sql_query`, and returns `1184`.
    """
    sql = b"SELECT amount FROM bench_orders WHERE id = 1"
    tag = b"cp1"
    wasm = bytearray(b"\x00asm\x01\x00\x00\x00")

    t = bytearray(
        [
            3,
            0x60, 0, 1, 0x7F,
            0x60, 3, 0x7F, 0x7F, 0x7F, 1, 0x7F,
            0x60, 5, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 1, 0x7F,
        ]
    )
    wasm += wasm_sec(1, bytes(t))

    imp = (
        bytearray([4])
        + wasm_str("jouledb_env") + wasm_str("jdb_is_resumed") + bytes([0x00, 0x00])
        + wasm_str("jouledb_env") + wasm_str("jdb_resume_code") + bytes([0x00, 0x00])
        + wasm_str("jouledb_env") + wasm_str("jdb_snapshot_yield") + bytes([0x00, 0x01])
        + wasm_str("jouledb_env") + wasm_str("jdb_sql_query") + bytes([0x00, 0x02])
    )
    wasm += wasm_sec(2, bytes(imp))
    wasm += wasm_sec(3, bytes([1, 0]))  # func 4 -> type 0
    wasm += wasm_sec(5, bytes([1, 0x00, 2]))  # 2 pages = 128 KiB
    wasm += wasm_sec(6, bytes([1, 0x7F, 0x01, 0x41]) + leb_i32(10) + bytes([0x0B]))
    exp = bytearray([2]) + wasm_str("memory") + bytes([0x02, 0]) + wasm_str("main") + bytes([0x00, 4])
    wasm += wasm_sec(7, bytes(exp))

    sql_off = 256
    tag_off = sql_off + len(sql)
    blob = sql + tag

    code = bytearray()
    code += bytes([0x10, 0x00, 0x45, 0x04, 0x7F])  # if (jdb_is_resumed() == 0)
    # THEN: mem[8192] = 777; global[0] = 42; jdb_snapshot_yield(tag_off, len(tag), 77)
    code += bytes([0x41]) + leb_i32(8192) + bytes([0x41]) + leb_i32(777) + bytes([0x36, 0x02, 0x00])
    code += bytes([0x41]) + leb_i32(42) + bytes([0x24, 0x00])
    for v in (tag_off, len(tag), 77):
        code += bytes([0x41]) + leb_i32(v)
    code += bytes([0x10, 0x02])

    # ELSE: mem[8192] = 999; mem[40960] = 123456; global[0] = 108; jdb_sql_query; return 999+108+77 = 1184
    code += bytes([0x05])
    code += bytes([0x41]) + leb_i32(8192) + bytes([0x41]) + leb_i32(999) + bytes([0x36, 0x02, 0x00])
    code += bytes([0x41]) + leb_i32(40960) + bytes([0x41]) + leb_i32(123456) + bytes([0x36, 0x02, 0x00])
    code += bytes([0x41]) + leb_i32(108) + bytes([0x24, 0x00])
    for v in (sql_off, len(sql), 2048, 512, 2000):
        code += bytes([0x41]) + leb_i32(v)
    code += bytes([0x10, 0x03, 0x1A])
    code += bytes([0x41]) + leb_i32(8192) + bytes([0x28, 0x02, 0x00])
    code += bytes([0x23, 0x00, 0x6A, 0x10, 0x01, 0x6A])
    code += bytes([0x0B, 0x0B])

    body = bytes([0]) + bytes(code)
    wasm += wasm_sec(10, bytes([1]) + leb_u32(len(body)) + body)
    data = bytes([1, 0x00, 0x41]) + leb_i32(sql_off) + bytes([0x0B]) + leb_u32(len(blob)) + blob
    wasm += wasm_sec(11, data)
    return bytes(wasm)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jouledb-bin", default="target/release/jouledb")
    ap.add_argument("--out", default="bench/results/v025_sota_triad_bench.json")
    ap.add_argument("--diff-iters", type=int, default=200)
    ap.add_argument("--replay-iters", type=int, default=100)
    ap.add_argument("--posix-iters", type=int, default=50)
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--query-runs", type=int, default=30)
    args = ap.parse_args()

    meter = make_meter()
    meter.start()

    work_dir = tempfile.mkdtemp(prefix="jdb-v025-triad-")
    db_dir = os.path.join(work_dir, "db")
    os.makedirs(db_dir, exist_ok=True)
    http_port = 28670
    pg_port = http_port + 2

    env = os.environ.copy()
    env["JOULEDB_COL_SPILL_ROWS"] = "131072"
    env["JOULEDB_SYNC_COMMIT"] = "on"
    env["JOULEDB_AUTH_ENABLED"] = "false"
    env["JOULEDB_DISABLE_RATE_LIMIT"] = "1"

    proc = subprocess.Popen(
        [args.jouledb_bin, "-p", str(http_port), "-d", db_dir, "--no-jwp"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        if not wait_tcp("127.0.0.1", http_port) or not wait_tcp("127.0.0.1", pg_port):
            raise RuntimeError("jouledb server failed to listen")

        conn = http.client.HTTPConnection("127.0.0.1", http_port, timeout=60.0)

        # ------------------------------------------------------------------
        # 1. `WORLD DIFF SNAPSHOT` & `WORLD VERIFY SNAPSHOT [REPLAY]` vs POSIX `/bin/sh`
        # ------------------------------------------------------------------
        for idx in range(200):
            keepalive_json(
                conn,
                "POST",
                "/api/v1/query",
                {"sql": f"WORLD WRITE FILE '/repo/f_{idx:03d}.txt' CONTENT 'module_line_{idx}' ON main"},
            )
        keepalive_json(
            conn,
            "POST",
            "/api/v1/query",
            {"sql": "CREATE TABLE bench_orders (id INT PRIMARY KEY, amount INT)"},
        )
        keepalive_json(
            conn,
            "POST",
            "/api/v1/query",
            {"sql": "INSERT INTO bench_orders VALUES (1, 500), (2, 1500)"},
        )
        keepalive_json(conn, "POST", "/api/v1/query", {"sql": "FORK WORLD 'w_wasi' FROM 'main'"})
        keepalive_json(conn, "POST", "/api/v1/query", {"sql": "FORK WORLD 'w_posix' FROM 'main'"})

        for wname in ("w_wasi", "w_posix"):
            keepalive_json(
                conn,
                "POST",
                f"/api/v1/worlds/{wname}/capabilities",
                {
                    "allowed_vfs_prefixes": ["/work", "/mod", "/repo"],
                    "allowed_sql_tables": ["bench_orders"],
                    "allowed_egress_hosts": [],
                    "sealed_secret_handles": ["bench_token"],
                    "max_energy_uj": 50000,
                },
            )

        wasm_bytes = build_two_stage_diff_verify_wasm()
        keepalive_json(conn, "PUT", "/dav/worlds/w_wasi/mod/agent_v025.wasm", raw_bytes=wasm_bytes)

        _, s1 = keepalive_json(
            conn,
            "POST",
            "/api/v1/worlds/w_wasi/snapshots",
            {"wasm_path": "/mod/agent_v025.wasm", "tag": "cp1"},
        )
        snap_a = s1["snapshot_id"]
        assert snap_a and snap_a.startswith("snap-")

        _, s2 = keepalive_json(
            conn,
            "POST",
            f"/api/v1/worlds/w_wasi/snapshots/{snap_a}/resume",
            {"tag": "cp2"},
        )
        snap_b = s2["receipt"]["snapshot_id"]
        assert snap_b and snap_b.startswith("snap-") and snap_b != snap_a

        qs_diff = urllib.parse.urlencode({"a": snap_a, "b": snap_b})
        _, warm_diff = keepalive_json(conn, "GET", f"/api/v1/worlds/snapshots/diff?{qs_diff}")
        diff_obj = warm_diff["diff"]
        assert diff_obj["added_chunks"] == [10] and 2 in diff_obj["modified_chunks"], diff_obj

        diff_lats: list[float] = []
        with Window(meter) as w_diff:
            for _ in range(args.diff_iters):
                t0 = time.perf_counter()
                _, d_res = keepalive_json(conn, "GET", f"/api/v1/worlds/snapshots/diff?{qs_diff}")
                diff_lats.append((time.perf_counter() - t0) * 1000.0)
                assert d_res["ok"] is True

        verify_hash_lats: list[float] = []
        with Window(meter) as w_ver_hash:
            for _ in range(args.diff_iters):
                t0 = time.perf_counter()
                _, v_res = keepalive_json(
                    conn,
                    "POST",
                    f"/api/v1/worlds/snapshots/{snap_a}/verify",
                    {"replay": False},
                )
                verify_hash_lats.append((time.perf_counter() - t0) * 1000.0)
                assert v_res["verification"]["blake3_valid"] is True

        verify_replay_lats: list[float] = []
        attestation_hex = ""
        with Window(meter) as w_ver_replay:
            for _ in range(args.replay_iters):
                t0 = time.perf_counter()
                _, vr_res = keepalive_json(
                    conn,
                    "POST",
                    f"/api/v1/worlds/snapshots/{snap_a}/verify",
                    {"replay": True},
                )
                verify_replay_lats.append((time.perf_counter() - t0) * 1000.0)
                ver = vr_res["verification"]
                assert ver["blake3_valid"] is True and ver["replay_deterministic"] is True
                assert ver["replay_exit_code"] == 1184
                attestation_hex = ver["replay_attestation_blake3"]

        posix_lats: list[float] = []
        with Window(meter) as w_posix:
            for _ in range(args.posix_iters):
                t0 = time.perf_counter()
                _, p_res = keepalive_json(
                    conn,
                    "POST",
                    "/api/v1/worlds/w_posix/exec",
                    {"program": "/bin/sh", "args": ["-c", "printf WASI_OK"]},
                )
                posix_lats.append((time.perf_counter() - t0) * 1000.0)
                assert p_res["receipt"]["exit_code"] == 0

        # ------------------------------------------------------------------
        # 2. `.jcol` SQL `VIEW` Pushdown (`Q15` Double-Reference) & `PackedU32Unique1` Sparse `u32` Join
        # ------------------------------------------------------------------
        n_rows = args.rows
        raw_uncompressed_bytes = 0
        with psycopg.connect(
            f"host=127.0.0.1 port={pg_port} user=postgres dbname=jouledb",
            autocommit=True,
        ) as con:
            con.execute(
                "CREATE TABLE telemetry_v025 ("
                "ts BIGINT, sensor_id BIGINT, order_key BIGINT, "
                "voltage DOUBLE PRECISION, discount DOUBLE PRECISION, endpoint TEXT)"
            )
            con.execute("CREATE TABLE suppliers_dim (s_id BIGINT, s_region TEXT)")
            con.execute("CREATE TABLE orders_dim (order_key BIGINT, cust_tier BIGINT)")

            with con.cursor().copy("COPY suppliers_dim (s_id, s_region) FROM STDIN") as cp_s:
                for sid in range(1000):
                    cp_s.write_row((sid, f"REG_{sid % 5}"))

            # Sparse u32 keys spanning `7..50,000,007` (`span = 50M >> 12 * 50K = 600K`) -> triggers `PackedU32Unique1`!
            with con.cursor().copy("COPY orders_dim (order_key, cust_tier) FROM STDIN") as cp_o:
                for k in range(50_000):
                    cp_o.write_row((k * 1000 + 7, k % 5))

            with Window(meter) as w_ingest:
                with con.cursor().copy(
                    "COPY telemetry_v025 (ts, sensor_id, order_key, voltage, discount, endpoint) FROM STDIN"
                ) as cp:
                    for i in range(n_rows):
                        ts = 1_700_000_000_000 + i * 10
                        sid = i % 1000
                        okey = (i % 50_000) * 1000 + 7
                        volt = round(11.50 + (i % 400) * 0.01, 2)
                        disc = round((i % 11) * 0.01, 2)
                        ep = f"https://edge.jouledb.org/v025/worlds/prod/sensors/node_{i % 50000:05d}/stream.jcol"
                        raw_uncompressed_bytes += 8 + 8 + 8 + 8 + 8 + len(ep)
                        cp.write_row((ts, sid, okey, volt, disc, ep))

            col_seg_dir = os.path.join(db_dir, "amorphic", "col_segments")
            if not os.path.isdir(col_seg_dir):
                col_seg_dir = os.path.join(db_dir, "col_segments")
            jcol_disk_bytes, jfl2_segs = dir_bytes_and_jfl2(col_seg_dir)
            assert jcol_disk_bytes > 0 and jfl2_segs > 0

            con.execute(
                "CREATE VIEW revenue0 (supplier_no, total_revenue) AS "
                "SELECT sensor_id, SUM(voltage * (1.0 - discount)) "
                "FROM telemetry_v025 "
                "WHERE ts >= 1700002500000 AND ts < 1700007500000 "
                "GROUP BY sensor_id"
            )

            q15_sql = (
                "SELECT s_id, s_region, total_revenue "
                "FROM suppliers_dim JOIN revenue0 ON s_id = supplier_no "
                "WHERE total_revenue = (SELECT MAX(total_revenue) FROM revenue0) "
                "ORDER BY s_id"
            )
            warm_q15 = con.execute(q15_sql).fetchall()
            assert len(warm_q15) >= 1

            q15_lats: list[float] = []
            with Window(meter) as w_q15:
                for _ in range(args.query_runs):
                    t0 = time.perf_counter()
                    rows_q15 = con.execute(q15_sql).fetchall()
                    q15_lats.append((time.perf_counter() - t0) * 1000.0)
                    assert len(rows_q15) >= 1

            packed_sql = (
                "SELECT o.cust_tier, COUNT(*), SUM(t.voltage * (1.0 - t.discount)) "
                "FROM telemetry_v025 t "
                "JOIN orders_dim o ON t.order_key = o.order_key "
                "WHERE o.cust_tier IN (1, 3) "
                "GROUP BY o.cust_tier ORDER BY o.cust_tier"
            )
            warm_pk = con.execute(packed_sql).fetchall()
            assert len(warm_pk) == 2 and sum(int(r[1]) for r in warm_pk) == (n_rows * 2) // 5

            packed_lats: list[float] = []
            with Window(meter) as w_packed:
                for _ in range(args.query_runs):
                    t0 = time.perf_counter()
                    rows_pk = con.execute(packed_sql).fetchall()
                    packed_lats.append((time.perf_counter() - t0) * 1000.0)
                    assert len(rows_pk) == 2

        diff_p50 = percentile(diff_lats, 50)
        ver_h_p50 = percentile(verify_hash_lats, 50)
        ver_r_p50 = percentile(verify_replay_lats, 50)
        posix_p50 = percentile(posix_lats, 50)
        q15_p50 = percentile(q15_lats, 50)
        pk_p50 = percentile(packed_lats, 50)

        diff_mj = round((w_diff.j * 1000.0) / args.diff_iters, 4) if w_diff.j is not None else None
        ver_h_mj = round((w_ver_hash.j * 1000.0) / args.diff_iters, 4) if w_ver_hash.j is not None else None
        ver_r_mj = round((w_ver_replay.j * 1000.0) / args.replay_iters, 4) if w_ver_replay.j is not None else None
        posix_mj = round((w_posix.j * 1000.0) / args.posix_iters, 4) if w_posix.j is not None else None

        src = getattr(meter, "source", "none")
        report = {
            "benchmark": "jouledb_v025_sota_triad",
            "version": "0.25.0",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "platform": {
                "system": platform.system(),
                "machine": platform.machine(),
                "cpu_count": os.cpu_count(),
                "energy_source": src,
                "energy_evidence": (
                    "reported_j" if src != "none" and not src.startswith("none") else "unmetered"
                ),
            },
            "wasm_snapshot_diff_and_replay_attestation": {
                "snapshot_a": snap_a,
                "snapshot_b": snap_b,
                "linear_memory_bytes": 131072,
                "added_4k_chunks": diff_obj["added_chunks"],
                "modified_4k_chunks": diff_obj["modified_chunks"],
                "changed_bytes": diff_obj["changed_bytes"],
                "globals_changed_count": len(diff_obj["globals_changed"]),
                "replay_attestation_blake3": attestation_hex,
                "snapshot_diff_o_changed_chunks": {
                    "runs": args.diff_iters,
                    "p50_ms": diff_p50,
                    "p95_ms": percentile(diff_lats, 95),
                    "diffs_per_sec": round(args.diff_iters / max(1e-6, w_diff.t1 - w_diff.t0), 2),
                    "reported_j": round(w_diff.j, 4) if w_diff.j is not None else None,
                    "mj_per_diff": diff_mj,
                },
                "snapshot_blake3_verify": {
                    "runs": args.diff_iters,
                    "p50_ms": ver_h_p50,
                    "p95_ms": percentile(verify_hash_lats, 95),
                    "verifies_per_sec": round(args.diff_iters / max(1e-6, w_ver_hash.t1 - w_ver_hash.t0), 2),
                    "reported_j": round(w_ver_hash.j, 4) if w_ver_hash.j is not None else None,
                    "mj_per_verify": ver_h_mj,
                },
                "snapshot_dual_branch_replay_verify": {
                    "runs": args.replay_iters,
                    "p50_ms": ver_r_p50,
                    "p95_ms": percentile(verify_replay_lats, 95),
                    "dual_replays_per_sec": round(args.replay_iters / max(1e-6, w_ver_replay.t1 - w_ver_replay.t0), 2),
                    "reported_j": round(w_ver_replay.j, 4) if w_ver_replay.j is not None else None,
                    "mj_per_dual_replay": ver_r_mj,
                },
                "posix_zero_ambient_sh": {
                    "runs": args.posix_iters,
                    "p50_ms": posix_p50,
                    "p95_ms": percentile(posix_lats, 95),
                    "reported_j": round(w_posix.j, 4) if w_posix.j is not None else None,
                    "mj_per_exec": posix_mj,
                },
                "dual_replay_speedup_vs_single_posix_x": round(posix_p50 / max(1e-6, ver_r_p50), 2),
            },
            "jcol_view_pushdown_and_packed_u32_joins": {
                "rows": n_rows,
                "raw_uncompressed_bytes": raw_uncompressed_bytes,
                "jcol_disk_bytes": jcol_disk_bytes,
                "compression_ratio_x": round(raw_uncompressed_bytes / jcol_disk_bytes, 3),
                "jfl2_segments_verified": jfl2_segs,
                "copy_ingest_rows_per_sec": round(n_rows / max(1e-6, w_ingest.t1 - w_ingest.t0), 1),
                "copy_ingest_reported_j": round(w_ingest.j, 4) if w_ingest.j is not None else None,
                "q15_double_view_join_p50_ms": q15_p50,
                "q15_double_view_join_p95_ms": percentile(q15_lats, 95),
                "q15_30_runs_reported_j": round(w_q15.j, 4) if w_q15.j is not None else None,
                "packed_u32_sparse_join_p50_ms": pk_p50,
                "packed_u32_sparse_join_p95_ms": percentile(packed_lats, 95),
                "packed_u32_million_rows_per_sec": round((n_rows / 1e6) / (pk_p50 / 1000.0), 2),
                "packed_u32_30_runs_reported_j": round(w_packed.j, 4) if w_packed.j is not None else None,
            },
        }

        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
