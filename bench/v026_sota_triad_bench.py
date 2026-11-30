#!/usr/bin/env python3
"""Bare-Metal Linux RAPL (`reported_j`) Benchmark for JouleDB v0.26.0 SOTA Triad:
  1. 8-Way Parallel Speculative `WORLD FANOUT SNAPSHOT` (`std::thread::scope` CoW Forks + 8 Concurrent
     Wasm Snapshot Resumes with Live Host SQL + 4-Sort Algebraic `MERGE INTO`) vs 8-Way POSIX `/bin/sh`
  2. Small-Domain L1/L2 Flat-Array Multi-Table Join `GROUP BY` (`Q09`-Style `nation × EXTRACT(YEAR FROM o_orderdate)`)
  3. Zero-JSON Direct `.jcol -> TableColumns` `VIEW` Pushdown (`10,000`-Supplier `Q15` Double-Reference `VIEW`)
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


def build_fanout_wasm() -> bytes:
    """2-page (128 KiB) Wasm module:
      - Fresh (`jdb_is_resumed() == 0`): writes `mem[8192] = 500`, sets `global[0] = 7`, yields `fanout-cp`.
      - Resumed (`jdb_is_resumed() == 1`): reads branch index `argv[1][0]` (`'0'..'7'`) via `args_get`,
        executes live SQL `SELECT amount FROM bench_orders WHERE id = <digit>` via `jdb_sql_query`,
        and exits `0` (`ok = true`).
    """
    sql_tmpl = b"SELECT amount FROM bench_orders WHERE id = 0"
    assert sql_tmpl[43] == ord("0")

    wasm = bytearray(b"\x00asm\x01\x00\x00\x00")
    t = bytearray(
        [
            4,
            0x60, 0, 1, 0x7F,
            0x60, 3, 0x7F, 0x7F, 0x7F, 1, 0x7F,
            0x60, 2, 0x7F, 0x7F, 1, 0x7F,
            0x60, 5, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 1, 0x7F,
        ]
    )
    wasm += wasm_sec(1, bytes(t))

    imp = (
        bytearray([4])
        + wasm_str("jouledb_env") + wasm_str("jdb_is_resumed") + bytes([0x00, 0x00])
        + wasm_str("jouledb_env") + wasm_str("jdb_snapshot_yield") + bytes([0x00, 0x01])
        + wasm_str("wasi_snapshot_preview1") + wasm_str("args_get") + bytes([0x00, 0x02])
        + wasm_str("jouledb_env") + wasm_str("jdb_sql_query") + bytes([0x00, 0x03])
    )
    wasm += wasm_sec(2, bytes(imp))
    wasm += wasm_sec(3, bytes([1, 0]))
    wasm += wasm_sec(5, bytes([1, 0x00, 2]))  # 2 pages = 128 KiB
    wasm += wasm_sec(6, bytes([1, 0x7F, 0x01, 0x41]) + leb_i32(0) + bytes([0x0B]))
    exp = bytearray([2]) + wasm_str("memory") + bytes([0x02, 0]) + wasm_str("main") + bytes([0x00, 4])
    wasm += wasm_sec(7, bytes(exp))

    tag = b"fanout-cp"
    pad = b"\x00" * (16 - len(tag))
    sql_off = 256 + 16  # 272
    blob = tag + pad + sql_tmpl

    code = bytearray([0x01, 0x01, 0x7F])  # 1 local i32
    code += bytes([0x10, 0x00, 0x45, 0x04, 0x7F])  # if (jdb_is_resumed() == 0)
    code += bytes([0x41]) + leb_i32(8192) + bytes([0x41]) + leb_i32(500) + bytes([0x36, 0x02, 0x00])
    code += bytes([0x41]) + leb_i32(7) + bytes([0x24, 0x00])
    for v in (256, len(tag), 0):
        code += bytes([0x41]) + leb_i32(v)
    code += bytes([0x10, 0x01])

    code += bytes([0x05])  # else
    code += bytes([0x41]) + leb_i32(1024) + bytes([0x41]) + leb_i32(1100) + bytes([0x10, 0x02, 0x1A])
    code += bytes([0x41]) + leb_i32(1028) + bytes([0x28, 0x02, 0x00]) + bytes([0x2D, 0x00, 0x00])
    code += bytes([0x21, 0x00])  # local.set 0
    code += bytes([0x41]) + leb_i32(sql_off + 43) + bytes([0x20, 0x00]) + bytes([0x3A, 0x00, 0x00])
    for v in (sql_off, len(sql_tmpl), 2048, 512, 2400):
        code += bytes([0x41]) + leb_i32(v)
    code += bytes([0x10, 0x03, 0x1A])
    code += bytes([0x41]) + leb_i32(0)
    code += bytes([0x0B, 0x0B])

    wasm += wasm_sec(10, bytes([1]) + leb_u32(len(code)) + bytes(code))
    data = bytes([1, 0x00, 0x41]) + leb_i32(256) + bytes([0x0B]) + leb_u32(len(blob)) + blob
    wasm += wasm_sec(11, data)
    return bytes(wasm)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jouledb-bin", default="target/release/jouledb")
    ap.add_argument("--out", default="bench/results/v026_sota_triad_bench.json")
    ap.add_argument("--fanout-iters", type=int, default=80)
    ap.add_argument("--fanout-k", type=int, default=8)
    ap.add_argument("--posix-iters", type=int, default=30)
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--query-runs", type=int, default=30)
    args = ap.parse_args()

    meter = make_meter()
    meter.start()

    work_dir = tempfile.mkdtemp(prefix="jdb-v026-triad-")
    db_dir = os.path.join(work_dir, "db")
    os.makedirs(db_dir, exist_ok=True)
    http_port = 28680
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
        # 1. 8-Way Parallel Speculative `WORLD FANOUT SNAPSHOT` vs 8-Way POSIX `/bin/sh`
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
        vals_sql = ", ".join(f"({i}, {(i + 1) * 250})" for i in range(16))
        keepalive_json(
            conn,
            "POST",
            "/api/v1/query",
            {"sql": f"INSERT INTO bench_orders VALUES {vals_sql}"},
        )
        keepalive_json(conn, "POST", "/api/v1/query", {"sql": "FORK WORLD 'w_fan' FROM 'main'"})
        keepalive_json(conn, "POST", "/api/v1/query", {"sql": "FORK WORLD 'w_posix' FROM 'main'"})

        for wname in ("w_fan", "w_posix"):
            keepalive_json(
                conn,
                "POST",
                f"/api/v1/worlds/{wname}/capabilities",
                {
                    "allowed_vfs_prefixes": ["/work", "/mod", "/repo"],
                    "allowed_sql_tables": ["bench_orders"],
                    "allowed_egress_hosts": [],
                    "sealed_secret_handles": ["bench_token"],
                    "max_energy_uj": 250000,
                },
            )

        wasm_bytes = build_fanout_wasm()
        keepalive_json(conn, "PUT", "/dav/worlds/w_fan/mod/fanout_v026.wasm", raw_bytes=wasm_bytes)

        _, s_root = keepalive_json(
            conn,
            "POST",
            "/api/v1/worlds/w_fan/snapshots",
            {"wasm_path": "/mod/fanout_v026.wasm", "tag": "fanout-root"},
        )
        snap_root = s_root["snapshot_id"]
        assert snap_root and snap_root.startswith("snap-")

        k_branches = args.fanout_k
        branch_args_matrix = [[str(bi)] for bi in range(k_branches)]

        # Warmup 8-way fan-out + prune intermediate fanout child snapshots
        _, warm_f = keepalive_json(
            conn,
            "POST",
            f"/api/v1/worlds/snapshots/{snap_root}/fanout",
            {"branch_args": branch_args_matrix, "base_world": "w_fan", "cleanup_branches": True},
        )
        assert warm_f["fanout"]["succeeded_count"] == k_branches

        fanout_lats: list[float] = []
        attestation_hex = ""
        with Window(meter) as w_fanout:
            for _ in range(args.fanout_iters):
                t0 = time.perf_counter()
                _, f_res = keepalive_json(
                    conn,
                    "POST",
                    f"/api/v1/worlds/snapshots/{snap_root}/fanout",
                    {
                        "branch_args": branch_args_matrix,
                        "base_world": "w_fan",
                        "cleanup_branches": True,
                    },
                )
                fanout_lats.append((time.perf_counter() - t0) * 1000.0)
                fo = f_res["fanout"]
                assert fo["succeeded_count"] == k_branches
                attestation_hex = fo["fanout_attestation_blake3"]

        # Measure `WORLD PRUNE SNAPSHOTS` reclaiming accumulated fanout child snapshots
        t_pr0 = time.perf_counter()
        _, pr_res = keepalive_json(
            conn,
            "POST",
            "/api/v1/worlds/snapshots/prune",
            {"keep_latest": 1},
        )
        prune_ms = round((time.perf_counter() - t_pr0) * 1000.0, 4)

        # Compare against 8-way POSIX `/bin/sh` execution batch
        posix_8way_lats: list[float] = []
        with Window(meter) as w_posix8:
            for _ in range(args.posix_iters):
                t0 = time.perf_counter()
                for bi in range(k_branches):
                    _, p_res = keepalive_json(
                        conn,
                        "POST",
                        "/api/v1/worlds/w_posix/exec",
                        {"program": "/bin/sh", "args": ["-c", f"printf OK_{bi}"]},
                    )
                    assert p_res["receipt"]["exit_code"] == 0
                posix_8way_lats.append((time.perf_counter() - t0) * 1000.0)

        # ------------------------------------------------------------------
        # 2. Small-Domain L1/L2 Flat-Array Join `GROUP BY` (`Q09`-Style) & `10k`-Key `Q15` `.jcol` `VIEW`
        # ------------------------------------------------------------------
        n_rows = args.rows
        with psycopg.connect(
            f"host=127.0.0.1 port={pg_port} user=postgres dbname=jouledb",
            autocommit=True,
        ) as con:
            con.execute("CREATE TABLE nation_dim (n_key BIGINT, n_name TEXT)")
            con.execute("CREATE TABLE supplier_dim (s_key BIGINT, s_name TEXT, s_nkey BIGINT)")
            con.execute("CREATE TABLE orders_dim (o_key BIGINT, o_orderdate TEXT)")
            con.execute(
                "CREATE TABLE lineitem_fact ("
                "l_okey BIGINT, l_skey BIGINT, l_price DOUBLE PRECISION, "
                "l_disc DOUBLE PRECISION, l_shipdate TEXT)"
            )

            nations_25 = [f"NATION_{i:02d}" for i in range(25)]
            with con.cursor().copy("COPY nation_dim (n_key, n_name) FROM STDIN") as cp_n:
                for ni, nn in enumerate(nations_25):
                    cp_n.write_row((ni, nn))

            # 10,000 suppliers (`4,097..=524,288` medium-domain flat array in `execute_segmented_to_table_columns`!)
            with con.cursor().copy("COPY supplier_dim (s_key, s_name, s_nkey) FROM STDIN") as cp_s:
                for sk in range(1, 10_001):
                    cp_s.write_row((sk, f"Supplier#{sk:05d}", sk % 25))

            with con.cursor().copy("COPY orders_dim (o_key, o_orderdate) FROM STDIN") as cp_o:
                for ok in range(1, 100_001):
                    yr = 1992 + (ok % 7)
                    mo = 1 + (ok % 9)
                    cp_o.write_row((ok * 4, f"{yr:04d}-{mo:02d}-15"))

            with Window(meter) as w_ingest:
                with con.cursor().copy(
                    "COPY lineitem_fact (l_okey, l_skey, l_price, l_disc, l_shipdate) FROM STDIN"
                ) as cp_l:
                    for i in range(n_rows):
                        ok = ((i % 100_000) + 1) * 4
                        sk = (i % 10_000) + 1
                        pr = round(100.0 + (i % 200) * 1.25, 2)
                        dc = round((i % 10) * 0.01, 2)
                        yr = 1995 + (i % 4)
                        mo = 1 + (i % 6)
                        cp_l.write_row((ok, sk, pr, dc, f"{yr:04d}-{mo:02d}-10"))

            con.execute(
                "CREATE VIEW revenue0 (supplier_no, total_revenue) AS "
                "SELECT l_skey, SUM(l_price * (1.0 - l_disc)) "
                "FROM lineitem_fact "
                "WHERE l_shipdate >= CAST('1996-01-01' AS date) "
                "  AND l_shipdate < CAST('1996-04-01' AS date) "
                "GROUP BY l_skey"
            )
            q15_sql = (
                "SELECT s_key, s_name, total_revenue "
                "FROM supplier_dim, revenue0 "
                "WHERE s_key = supplier_no "
                "  AND total_revenue = (SELECT MAX(total_revenue) FROM revenue0) "
                "ORDER BY s_key"
            )
            assert len(con.execute(q15_sql).fetchall()) >= 1

            q15_cold_lats: list[float] = []
            # Measure cold `revenue0` materialization (re-creating view invalidates `view_col_cache`)
            with Window(meter) as w_q15_cold:
                for _ in range(10):
                    con.execute("DROP VIEW revenue0")
                    con.execute(
                        "CREATE VIEW revenue0 (supplier_no, total_revenue) AS "
                        "SELECT l_skey, SUM(l_price * (1.0 - l_disc)) "
                        "FROM lineitem_fact "
                        "WHERE l_shipdate >= CAST('1996-01-01' AS date) "
                        "  AND l_shipdate < CAST('1996-04-01' AS date) "
                        "GROUP BY l_skey"
                    )
                    t0 = time.perf_counter()
                    r_cold = con.execute(q15_sql).fetchall()
                    q15_cold_lats.append((time.perf_counter() - t0) * 1000.0)
                    assert len(r_cold) >= 1

            q15_warm_lats: list[float] = []
            with Window(meter) as w_q15_warm:
                for _ in range(args.query_runs):
                    t0 = time.perf_counter()
                    r_warm = con.execute(q15_sql).fetchall()
                    q15_warm_lats.append((time.perf_counter() - t0) * 1000.0)
                    assert len(r_warm) >= 1

            q09_sql = (
                "SELECT n.n_name, EXTRACT(YEAR FROM o.o_orderdate) AS o_year, "
                "       SUM(l.l_price * (1.0 - l.l_disc)) AS amount "
                "FROM lineitem_fact l "
                "JOIN supplier_dim s ON s.s_key = l.l_skey "
                "JOIN nation_dim n ON n.n_key = s.s_nkey "
                "JOIN orders_dim o ON o.o_key = l.l_okey "
                "GROUP BY n.n_name, EXTRACT(YEAR FROM o.o_orderdate) "
                "ORDER BY n.n_name ASC, o_year DESC"
            )
            warm_q09 = con.execute(q09_sql).fetchall()
            assert len(warm_q09) == 25 * 7  # 175 exact (nation, year) buckets!

            q09_lats: list[float] = []
            with Window(meter) as w_q09:
                for _ in range(args.query_runs):
                    t0 = time.perf_counter()
                    rows_q09 = con.execute(q09_sql).fetchall()
                    q09_lats.append((time.perf_counter() - t0) * 1000.0)
                    assert len(rows_q09) == 175

        fan_p50 = percentile(fanout_lats, 50)
        pos8_p50 = percentile(posix_8way_lats, 50)
        q15_cold_p50 = percentile(q15_cold_lats, 50)
        q15_warm_p50 = percentile(q15_warm_lats, 50)
        q09_p50 = percentile(q09_lats, 50)

        fan_mj = round((w_fanout.j * 1000.0) / args.fanout_iters, 4) if w_fanout.j is not None else None
        pos8_mj = round((w_posix8.j * 1000.0) / args.posix_iters, 4) if w_posix8.j is not None else None

        src = getattr(meter, "source", "none")
        report = {
            "benchmark": "jouledb_v026_sota_triad",
            "version": "0.26.0",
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
            "wasm_snapshot_parallel_fanout": {
                "snapshot_root": snap_root,
                "fanout_branches_k": k_branches,
                "fanout_attestation_blake3": attestation_hex,
                "parallel_8way_wasm_fanout": {
                    "runs": args.fanout_iters,
                    "p50_ms": fan_p50,
                    "p95_ms": percentile(fanout_lats, 95),
                    "per_branch_amortized_ms": round(fan_p50 / k_branches, 4),
                    "total_branch_resumes_per_sec": round(
                        (args.fanout_iters * k_branches) / max(1e-6, w_fanout.t1 - w_fanout.t0), 2
                    ),
                    "reported_j": round(w_fanout.j, 4) if w_fanout.j is not None else None,
                    "mj_per_8way_fanout": fan_mj,
                    "mj_per_branch": round(fan_mj / k_branches, 4) if fan_mj is not None else None,
                },
                "posix_8way_zero_ambient_sh": {
                    "runs": args.posix_iters,
                    "p50_ms": pos8_p50,
                    "p95_ms": percentile(posix_8way_lats, 95),
                    "reported_j": round(w_posix8.j, 4) if w_posix8.j is not None else None,
                    "mj_per_8way_batch": pos8_mj,
                },
                "speedup_vs_posix_8way_x": round(pos8_p50 / max(1e-6, fan_p50), 2),
                "energy_reduction_vs_posix_8way_x": (
                    round(pos8_mj / max(1e-6, fan_mj), 2)
                    if (pos8_mj is not None and fan_mj is not None)
                    else None
                ),
                "prune_snapshots_reclaimed_count": pr_res["prune"]["pruned_count"],
                "prune_snapshots_bytes_reclaimed": pr_res["prune"]["bytes_reclaimed"],
                "prune_snapshots_ms": prune_ms,
            },
            "flat_join_groupby_and_direct_jcol_view": {
                "rows": n_rows,
                "suppliers": 10000,
                "orders": 100000,
                "nations": 25,
                "copy_ingest_rows_per_sec": round(n_rows / max(1e-6, w_ingest.t1 - w_ingest.t0), 1),
                "q15_10k_supp_cold_materialize_p50_ms": q15_cold_p50,
                "q15_10k_supp_cold_materialize_p95_ms": percentile(q15_cold_lats, 95),
                "q15_10k_supp_cold_reported_j": round(w_q15_cold.j, 4) if w_q15_cold.j is not None else None,
                "q15_10k_supp_warm_cached_p50_ms": q15_warm_p50,
                "q15_10k_supp_warm_cached_p95_ms": percentile(q15_warm_lats, 95),
                "q15_10k_supp_warm_reported_j": round(w_q15_warm.j, 4) if w_q15_warm.j is not None else None,
                "q09_4table_flat_array_groupby_p50_ms": q09_p50,
                "q09_4table_flat_array_groupby_p95_ms": percentile(q09_lats, 95),
                "q09_million_rows_per_sec": round((n_rows / 1e6) / (q09_p50 / 1000.0), 2),
                "q09_30_runs_reported_j": round(w_q09.j, 4) if w_q09.j is not None else None,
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
