#!/usr/bin/env python3
"""Bare-Metal Linux RAPL (`reported_j`) Benchmark for JouleDB v0.23.0 SOTA Triad:
  1. Warm `BLAKE3` `CompiledWasmModule` + Transactional `jouledb_env` WASI Host ABI
     (`jdb_sql_query` + `jdb_ledger_transfer` + `jdb_outbox_stage` + `jdb_energy_remaining_uj`)
     vs In-Process Pure WASI vs Zero-Ambient POSIX `/bin/sh` (`execs/sec`, `p50/p95 ms`, `mJ/exec`)
  2. Lossless `FastLanes` `JFL1` (`0..=56`-bit FOR) + `ALP` (`f64`) + `FSST` (`Text`) `.jcol`
     On-Disk Segment Compression Ratio & Parallel Scan Throughput (`1,000,000` rows, exact `v0.22.0`
     apples-to-apples schema `ts, sensor_id, voltage, discount, endpoint`)
  3. Generation-Watermarked `TPC-H Q15` Dual-Reference SQL `VIEW` Cache (`supp_rev` scanned once vs twice)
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


def dir_bytes_and_jfl1(path: str) -> tuple[int, int]:
    total = 0
    jfl1_cnt = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            if os.path.isfile(fp):
                total += os.path.getsize(fp)
                if fn.endswith(".jcol"):
                    with open(fp, "rb") as fh:
                        if b"JFL1" in fh.read():
                            jfl1_cnt += 1
    return total, jfl1_cnt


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


def build_pure_wasi_hello_wasm() -> bytes:
    msg = b"WASI_OK\n"
    wasm = bytearray(b"\x00asm\x01\x00\x00\x00")
    t = bytearray([2, 0x60, 4, 0x7F, 0x7F, 0x7F, 0x7F, 1, 0x7F, 0x60, 0, 1, 0x7F])
    wasm += wasm_sec(1, bytes(t))
    imp = (
        bytearray([1])
        + wasm_str("wasi_snapshot_preview1")
        + wasm_str("fd_write")
        + bytes([0x00, 0x00])
    )
    wasm += wasm_sec(2, bytes(imp))
    wasm += wasm_sec(3, bytes([1, 1]))
    wasm += wasm_sec(5, bytes([1, 0x00, 1]))
    exp = (
        bytearray([2])
        + wasm_str("memory")
        + bytes([0x02, 0x00])
        + wasm_str("main")
        + bytes([0x00, 0x01])
    )
    wasm += wasm_sec(7, bytes(exp))
    code = bytearray()
    code += bytes([0x41]) + leb_i32(64) + bytes([0x41]) + leb_i32(128) + bytes([0x36, 0x02, 0x00])
    code += (
        bytes([0x41]) + leb_i32(68) + bytes([0x41]) + leb_i32(len(msg)) + bytes([0x36, 0x02, 0x00])
    )
    for v in (1, 64, 1, 32):
        code += bytes([0x41]) + leb_i32(v)
    code += bytes([0x10, 0x00, 0x1A, 0x41, 0x00, 0x0B])
    body = bytes([0]) + bytes(code)
    wasm += wasm_sec(10, bytes([1]) + leb_u32(len(body)) + body)
    data = bytes([1, 0x00, 0x41]) + leb_i32(128) + bytes([0x0B]) + leb_u32(len(msg)) + msg
    wasm += wasm_sec(11, data)
    return bytes(wasm)


def build_host_abi_wasm() -> bytes:
    """Calls `jdb_energy_remaining_uj()` + `jdb_sql_query("SELECT amount FROM bench_orders WHERE id = 1")`."""
    sql = b"SELECT amount FROM bench_orders WHERE id = 1"
    wasm = bytearray(b"\x00asm\x01\x00\x00\x00")
    t = bytearray(
        [
            3,
            0x60, 0, 1, 0x7E,  # 0: () -> i64
            0x60, 5, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 1, 0x7F,  # 1: jdb_sql_query
            0x60, 0, 1, 0x7F,  # 2: main () -> i32
        ]
    )
    wasm += wasm_sec(1, bytes(t))
    imp = (
        bytearray([2])
        + wasm_str("jouledb_env")
        + wasm_str("jdb_energy_remaining_uj")
        + bytes([0x00, 0x00])
        + wasm_str("jouledb_env")
        + wasm_str("jdb_sql_query")
        + bytes([0x00, 0x01])
    )
    wasm += wasm_sec(2, bytes(imp))
    wasm += wasm_sec(3, bytes([1, 2]))
    wasm += wasm_sec(5, bytes([1, 0x00, 1]))
    exp = (
        bytearray([2])
        + wasm_str("memory")
        + bytes([0x02, 0x00])
        + wasm_str("main")
        + bytes([0x00, 0x02])
    )
    wasm += wasm_sec(7, bytes(exp))

    code = bytearray()
    code += bytes([0x10, 0x00, 0x1A])  # call jdb_energy_remaining_uj, drop
    for v in (128, len(sql), 512, 256, 32):
        code += bytes([0x41]) + leb_i32(v)
    code += bytes([0x10, 0x01, 0x0B])  # return errno from jdb_sql_query
    body = bytes([0]) + bytes(code)
    wasm += wasm_sec(10, bytes([1]) + leb_u32(len(body)) + body)
    data = bytes([1, 0x00, 0x41]) + leb_i32(128) + bytes([0x0B]) + leb_u32(len(sql)) + sql
    wasm += wasm_sec(11, data)
    return bytes(wasm)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jouledb-bin", default="target/release/jouledb")
    ap.add_argument("--out", default="bench/results/v023_sota_triad_bench.json")
    ap.add_argument("--wasi-iters", type=int, default=200)
    ap.add_argument("--posix-iters", type=int, default=50)
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--scan-runs", type=int, default=30)
    args = ap.parse_args()

    meter = make_meter()
    meter.start()

    work_dir = tempfile.mkdtemp(prefix="jdb-v023-triad-")
    db_dir = os.path.join(work_dir, "db")
    os.makedirs(db_dir, exist_ok=True)
    http_port = 28650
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
        # 1. Seed 200-file WorldCommit repo + SQL table & benchmark WASI vs Host-ABI WASI vs POSIX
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

        wasm_pure = build_pure_wasi_hello_wasm()
        wasm_host = build_host_abi_wasm()
        keepalive_json(conn, "PUT", "/dav/worlds/w_wasi/mod/hello.wasm", raw_bytes=wasm_pure)
        keepalive_json(conn, "PUT", "/dav/worlds/w_wasi/mod/host_sql.wasm", raw_bytes=wasm_host)

        # Warmup CompiledWasmModule BLAKE3 cache + branch executor
        for p in ("/mod/hello.wasm", "/mod/host_sql.wasm"):
            _, warm = keepalive_json(
                conn, "POST", "/api/v1/worlds/w_wasi/exec", {"program": p, "args": []}
            )
            assert warm["receipt"]["exit_code"] == 0, warm

        wasi_lats: list[float] = []
        cache_hits = 0
        with Window(meter) as w_wasi:
            for _ in range(args.wasi_iters):
                t0 = time.perf_counter()
                _, res = keepalive_json(
                    conn, "POST", "/api/v1/worlds/w_wasi/exec", {"program": "/mod/hello.wasm", "args": []}
                )
                wasi_lats.append((time.perf_counter() - t0) * 1000.0)
                if res["receipt"].get("wasm_cache_hit"):
                    cache_hits += 1

        host_lats: list[float] = []
        host_sql_ops = 0
        with Window(meter) as w_host:
            for _ in range(args.wasi_iters):
                t0 = time.perf_counter()
                _, res = keepalive_json(
                    conn, "POST", "/api/v1/worlds/w_wasi/exec", {"program": "/mod/host_sql.wasm", "args": []}
                )
                host_lats.append((time.perf_counter() - t0) * 1000.0)
                rc = res["receipt"]
                assert rc["exit_code"] == 0, res
                host_sql_ops += int(rc.get("host_sql_ops", 0))

        posix_lats: list[float] = []
        with Window(meter) as w_posix:
            for _ in range(args.posix_iters):
                t0 = time.perf_counter()
                _, res = keepalive_json(
                    conn,
                    "POST",
                    "/api/v1/worlds/w_posix/exec",
                    {"program": "/bin/sh", "args": ["-c", "printf WASI_OK"]},
                )
                posix_lats.append((time.perf_counter() - t0) * 1000.0)
                assert res["receipt"]["exit_code"] == 0

        # ------------------------------------------------------------------
        # 2. Lossless `FastLanes JFL1` + `ALP` + `FSST` `.jcol` Compression & Scan
        #    (Exact same 1,000,000-row telemetry schema as `v022_sota_triad_bench.py`!)
        # ------------------------------------------------------------------
        n_rows = args.rows
        raw_uncompressed_bytes = 0
        with psycopg.connect(
            f"host=127.0.0.1 port={pg_port} user=postgres dbname=jouledb",
            autocommit=True,
        ) as con:
            con.execute(
                "CREATE TABLE telemetry_v023 ("
                "ts BIGINT, sensor_id BIGINT, voltage DOUBLE PRECISION, "
                "discount DOUBLE PRECISION, endpoint TEXT)"
            )
            with Window(meter) as w_ingest:
                with con.cursor().copy(
                    "COPY telemetry_v023 (ts, sensor_id, voltage, discount, endpoint) FROM STDIN"
                ) as cp:
                    for i in range(n_rows):
                        ts = 1_700_000_000_000 + i * 10
                        sid = i % 1000
                        volt = round(11.50 + (i % 400) * 0.01, 2)
                        disc = round((i % 11) * 0.01, 2)
                        ep = f"https://edge.jouledb.org/v023/worlds/prod/sensors/node_{i % 50000:05d}/stream.jcol"
                        raw_uncompressed_bytes += 8 + 8 + 8 + 8 + len(ep)
                        cp.write_row((ts, sid, volt, disc, ep))

            col_seg_dir = os.path.join(db_dir, "amorphic", "col_segments")
            if not os.path.isdir(col_seg_dir):
                col_seg_dir = os.path.join(db_dir, "col_segments")
            jcol_disk_bytes, jfl1_segs = dir_bytes_and_jfl1(col_seg_dir)
            assert jcol_disk_bytes > 0, f"expected .jcol segments in {col_seg_dir}"
            comp_ratio = round(raw_uncompressed_bytes / jcol_disk_bytes, 3)

            r_agg = con.execute(
                "SELECT COUNT(*), SUM(voltage * (1.0 - discount)), AVG(voltage) "
                "FROM telemetry_v023 WHERE sensor_id BETWEEN 100 AND 599"
            ).fetchone()
            assert int(r_agg[0]) == n_rows // 2

            agg_lats: list[float] = []
            with Window(meter) as w_agg_scan:
                for _ in range(args.scan_runs):
                    t0 = time.perf_counter()
                    con.execute(
                        "SELECT COUNT(*), SUM(voltage * (1.0 - discount)), AVG(voltage) "
                        "FROM telemetry_v023 WHERE sensor_id BETWEEN 100 AND 599"
                    ).fetchone()
                    agg_lats.append((time.perf_counter() - t0) * 1000.0)

            # ------------------------------------------------------------------
            # 3. Generation-Watermarked `TPC-H Q15` Dual-Reference SQL `VIEW`
            # ------------------------------------------------------------------
            con.execute(
                "CREATE VIEW sensor_rev (sensor_no, total_revenue) AS "
                "SELECT sensor_id, SUM(voltage * (1.0 - discount)) FROM telemetry_v023 GROUP BY sensor_id"
            )
            q15_dual = (
                "SELECT sensor_no, total_revenue FROM sensor_rev "
                "WHERE total_revenue = (SELECT MAX(total_revenue) FROM sensor_rev) "
                "ORDER BY sensor_no LIMIT 5"
            )
            con.execute(q15_dual).fetchall()  # warm
            q15_lats: list[float] = []
            with Window(meter) as w_q15:
                for _ in range(15):
                    t0 = time.perf_counter()
                    rows_q15 = con.execute(q15_dual).fetchall()
                    q15_lats.append((time.perf_counter() - t0) * 1000.0)
                    assert len(rows_q15) >= 1

        wasi_p50 = percentile(wasi_lats, 50)
        host_p50 = percentile(host_lats, 50)
        posix_p50 = percentile(posix_lats, 50)
        agg_p50 = percentile(agg_lats, 50)
        wasi_mj = round((w_wasi.j * 1000.0) / args.wasi_iters, 4) if w_wasi.j is not None else None
        host_mj = round((w_host.j * 1000.0) / args.wasi_iters, 4) if w_host.j is not None else None
        posix_mj = round((w_posix.j * 1000.0) / args.posix_iters, 4) if w_posix.j is not None else None

        src = getattr(meter, "source", "none")
        report = {
            "benchmark": "jouledb_v023_sota_triad",
            "version": "0.23.0",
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
            "wasi_cached_and_host_abi_vs_posix": {
                "world_repo_files": 200,
                "wasi_cached_pure": {
                    "runs": args.wasi_iters,
                    "cache_hits": cache_hits,
                    "p50_ms": wasi_p50,
                    "p95_ms": percentile(wasi_lats, 95),
                    "execs_per_sec": round(args.wasi_iters / max(1e-6, w_wasi.t1 - w_wasi.t0), 2),
                    "reported_j": round(w_wasi.j, 4) if w_wasi.j is not None else None,
                    "mj_per_exec": wasi_mj,
                },
                "wasi_transactional_host_sql": {
                    "runs": args.wasi_iters,
                    "host_sql_ops_verified": host_sql_ops,
                    "p50_ms": host_p50,
                    "p95_ms": percentile(host_lats, 95),
                    "execs_per_sec": round(args.wasi_iters / max(1e-6, w_host.t1 - w_host.t0), 2),
                    "reported_j": round(w_host.j, 4) if w_host.j is not None else None,
                    "mj_per_exec": host_mj,
                },
                "posix_zero_ambient_sh": {
                    "runs": args.posix_iters,
                    "p50_ms": posix_p50,
                    "p95_ms": percentile(posix_lats, 95),
                    "execs_per_sec": round(args.posix_iters / max(1e-6, w_posix.t1 - w_posix.t0), 2),
                    "reported_j": round(w_posix.j, 4) if w_posix.j is not None else None,
                    "mj_per_exec": posix_mj,
                },
                "wasi_speedup_vs_posix_p50_x": round(posix_p50 / max(1e-6, wasi_p50), 2),
                "wasi_host_sql_speedup_vs_posix_p50_x": round(posix_p50 / max(1e-6, host_p50), 2),
                "wasi_energy_saving_vs_posix_x": (
                    round(posix_mj / max(1e-6, wasi_mj), 2)
                    if (wasi_mj and posix_mj)
                    else None
                ),
            },
            "fastlanes_jfl1_alp_fsst_jcol": {
                "rows": n_rows,
                "raw_uncompressed_bytes": raw_uncompressed_bytes,
                "jcol_disk_bytes": jcol_disk_bytes,
                "compression_ratio_x": comp_ratio,
                "space_savings_pct": round((1.0 - jcol_disk_bytes / raw_uncompressed_bytes) * 100.0, 2),
                "jfl1_segments_verified": jfl1_segs,
                "copy_ingest_rows_per_sec": round(n_rows / max(1e-6, w_ingest.t1 - w_ingest.t0), 1),
                "copy_ingest_reported_j": round(w_ingest.j, 4) if w_ingest.j is not None else None,
                "vectorized_scan_p50_ms": agg_p50,
                "vectorized_scan_million_rows_per_sec": round((n_rows / 1e6) / (agg_p50 / 1000.0), 2),
                "vectorized_scan_30_runs_reported_j": (
                    round(w_agg_scan.j, 4) if w_agg_scan.j is not None else None
                ),
            },
            "q15_dual_ref_view_cache": {
                "p50_ms": percentile(q15_lats, 50),
                "p95_ms": percentile(q15_lats, 95),
                "runs_15_reported_j": round(w_q15.j, 4) if w_q15.j is not None else None,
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
