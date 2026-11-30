#!/usr/bin/env python3
"""Bare-Metal Linux RAPL (`reported_j`) Benchmark for JouleDB v0.27.0 SOTA Triad:
  1. 8-Candidate Parallel `WORLD TOURNAMENT SNAPSHOT` (`std::thread::scope` CoW Forks + 8 Concurrent
     Wasm Snapshot Resumes + Isolated SQL Scoring + `(score, energy_uj)` Pareto Selection +
     Single-Winner 4-Sort `MERGE INTO` + Loser Evaporation) vs 8-Way POSIX `/bin/sh`
  2. `.jcol` `Q01`-Style 8-Aggregate Flat-Dictionary `GROUP BY` (`FlatVColF64Prog`) + `Q14`/`Q12`-Style
     Dictionary-Mask `CASE WHEN` Unique-Branch Joins (`JoinFlatNumProg` + Bounded `par_chunks`)
  3. High-Skew `HOT` Deferred-Secondary-Index OLTP Micro-Burst (`c=16` Concurrent `pgwire` Writers on
     Hot `branches` + `accounts` + `history` + Linearizable Post-Burst Range Scan)
"""
from __future__ import annotations

import argparse
import concurrent.futures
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


def build_tournament_wasm() -> bytes:
    """2-page (128 KiB) Wasm module:
      - Fresh (`jdb_is_resumed() == 0`): writes `mem[8192] = 777`, sets `global[0] = 11`, yields `tourn-cp`.
      - Resumed (`jdb_is_resumed() == 1`): reads candidate digit `argv[1][0]` (`'0'..'7'`) via `args_get`,
        executes live SQL `UPDATE strategy_eval SET score = 10X WHERE id = 1` inside its isolated CoW
        branch via `jdb_sql_query`, and exits `0`.
    """
    sql_tmpl = b"UPDATE strategy_eval SET score = 100 WHERE id = 1"
    assert sql_tmpl[35] == ord("0")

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
    wasm += wasm_sec(5, bytes([1, 0x00, 2]))
    wasm += wasm_sec(6, bytes([1, 0x7F, 0x01, 0x41]) + leb_i32(0) + bytes([0x0B]))
    exp = bytearray([2]) + wasm_str("memory") + bytes([0x02, 0]) + wasm_str("main") + bytes([0x00, 4])
    wasm += wasm_sec(7, bytes(exp))

    tag = b"tourn-cp"
    pad = b"\x00" * (16 - len(tag))
    sql_off = 256 + 16  # 272
    blob = tag + pad + sql_tmpl

    code = bytearray([0x01, 0x01, 0x7F])
    code += bytes([0x10, 0x00, 0x45, 0x04, 0x7F])
    code += bytes([0x41]) + leb_i32(8192) + bytes([0x41]) + leb_i32(777) + bytes([0x36, 0x02, 0x00])
    code += bytes([0x41]) + leb_i32(11) + bytes([0x24, 0x00])
    for v in (256, len(tag), 0):
        code += bytes([0x41]) + leb_i32(v)
    code += bytes([0x10, 0x01])

    code += bytes([0x05])
    code += bytes([0x41]) + leb_i32(1024) + bytes([0x41]) + leb_i32(1100) + bytes([0x10, 0x02, 0x1A])
    code += bytes([0x41]) + leb_i32(1028) + bytes([0x28, 0x02, 0x00]) + bytes([0x2D, 0x00, 0x00])
    code += bytes([0x21, 0x00])
    code += bytes([0x41]) + leb_i32(sql_off + 35) + bytes([0x20, 0x00, 0x3A, 0x00, 0x00])
    for v in (sql_off, len(sql_tmpl), 2048, 512, 2400):
        code += bytes([0x41]) + leb_i32(v)
    code += bytes([0x10, 0x03, 0x1A])
    code += bytes([0x41]) + leb_i32(0)
    code += bytes([0x0B, 0x0B])

    sec_code = bytearray([1]) + leb_u32(len(code)) + code
    wasm += wasm_sec(10, bytes(sec_code))
    sec_data = bytearray([1, 0x00, 0x41]) + leb_i32(256) + bytes([0x0B]) + leb_u32(len(blob)) + blob
    wasm += wasm_sec(11, bytes(sec_data))
    return bytes(wasm)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jouledb-bin", default="./target/release/jouledb")
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--tournament-iters", type=int, default=80)
    ap.add_argument("--posix-iters", type=int, default=30)
    ap.add_argument("--query-runs", type=int, default=30)
    ap.add_argument("--out", default="bench/results/v027_sota_triad_bench.json")
    args = ap.parse_args()

    meter = make_meter()
    meter.start()

    work_dir = tempfile.mkdtemp(prefix="jdb_v027_triad_")
    db_dir = os.path.join(work_dir, "db")
    os.makedirs(db_dir, exist_ok=True)
    http_port = 28780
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
            raise RuntimeError("JouleDB failed to start ports")

        conn = http.client.HTTPConnection("127.0.0.1", http_port, timeout=60.0)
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
            {"sql": "CREATE TABLE strategy_eval (id INT PRIMARY KEY, score INT)"},
        )
        keepalive_json(
            conn,
            "POST",
            "/api/v1/query",
            {"sql": "INSERT INTO strategy_eval VALUES (1, 0)"},
        )
        keepalive_json(conn, "POST", "/api/v1/query", {"sql": "FORK WORLD 'w_posix' FROM 'main'"})

        for wname in ("main", "w_posix"):
            keepalive_json(
                conn,
                "POST",
                f"/api/v1/worlds/{wname}/capabilities",
                {
                    "allowed_vfs_prefixes": ["/work", "/mod", "/repo"],
                    "allowed_sql_tables": ["strategy_eval"],
                    "allowed_egress_hosts": [],
                    "sealed_secret_handles": ["bench_token"],
                    "max_energy_uj": 500000,
                },
            )

        wasm_bytes = build_tournament_wasm()
        keepalive_json(
            conn,
            "PUT",
            "/dav/worlds/main/mod/tournament_v027.wasm",
            raw_bytes=wasm_bytes,
        )
        _, snap_res = keepalive_json(
            conn,
            "POST",
            "/api/v1/worlds/main/snapshots",
            {"wasm_path": "/mod/tournament_v027.wasm", "tag": "tourn-root"},
        )
        snap_root = snap_res["snapshot_id"]
        assert snap_root and snap_root.startswith("snap-")

        # Warmup 8-candidate tournament
        k_candidates = 8
        cand_args = [[str(i)] for i in range(k_candidates)]
        score_sql = "SELECT score FROM strategy_eval WHERE id = 1"
        for _ in range(3):
            _, w_res = keepalive_json(
                conn,
                "POST",
                f"/api/v1/worlds/snapshots/{snap_root}/tournament",
                {
                    "branch_args": cand_args,
                    "score_sql": score_sql,
                    "direction": "MAXIMIZE",
                    "merge_into": "main",
                },
            )
            assert w_res["ok"] and w_res["tournament"]["winner_index"] == 7

        tourn_lats: list[float] = []
        attestation_hex = ""
        pareto_cnt = 0
        with Window(meter) as w_tourn:
            for _ in range(args.tournament_iters):
                t0 = time.perf_counter()
                _, tr_res = keepalive_json(
                    conn,
                    "POST",
                    f"/api/v1/worlds/snapshots/{snap_root}/tournament",
                    {
                        "branch_args": cand_args,
                        "score_sql": score_sql,
                        "direction": "MAXIMIZE",
                        "merge_into": "main",
                    },
                )
                tourn_lats.append((time.perf_counter() - t0) * 1000.0)
                t_obj = tr_res["tournament"]
                assert t_obj["winner_index"] == 7 and t_obj["winner_merged"] is True
                attestation_hex = t_obj["attestation_blake3"]
                pareto_cnt = t_obj["pareto_count"]

        posix_8way_lats: list[float] = []
        with Window(meter) as w_posix8:
            for _ in range(args.posix_iters):
                t0 = time.perf_counter()
                for bi in range(k_candidates):
                    _, p_res = keepalive_json(
                        conn,
                        "POST",
                        "/api/v1/worlds/w_posix/exec",
                        {"program": "/bin/sh", "args": ["-c", f"printf OK_{bi}"]},
                    )
                    assert p_res["receipt"]["exit_code"] == 0
                posix_8way_lats.append((time.perf_counter() - t0) * 1000.0)

        # ------------------------------------------------------------------
        # 2. `.jcol` `Q01` FlatVColF64Prog + `Q14`/`Q12` Dictionary-Mask Joins
        # ------------------------------------------------------------------
        n_rows = args.rows
        with psycopg.connect(
            f"host=127.0.0.1 port={pg_port} user=postgres dbname=jouledb",
            autocommit=True,
        ) as con:
            con.execute("CREATE TABLE part_dim (p_partkey BIGINT, p_type TEXT)")
            con.execute("CREATE TABLE orders_dim (o_orderkey BIGINT, o_orderpriority TEXT)")
            con.execute(
                "CREATE TABLE lineitem_fact ("
                "l_orderkey BIGINT, l_partkey BIGINT, l_quantity DOUBLE PRECISION, "
                "l_extendedprice DOUBLE PRECISION, l_discount DOUBLE PRECISION, "
                "l_tax DOUBLE PRECISION, l_returnflag TEXT, l_linestatus TEXT, "
                "l_shipdate TEXT, l_shipmode TEXT)"
            )

            with con.cursor().copy("COPY part_dim (p_partkey, p_type) FROM STDIN") as cp_p:
                for pk in range(1, 10_001):
                    ptype = "PROMO POLISHED STEEL" if pk % 4 == 0 else "STANDARD ANODIZED BRASS"
                    cp_p.write_row((pk, ptype))

            prios = ["1-URGENT", "2-HIGH", "3-MEDIUM", "4-NOT SPECIFIED", "5-LOW"]
            with con.cursor().copy("COPY orders_dim (o_orderkey, o_orderpriority) FROM STDIN") as cp_o:
                for ok in range(1, 100_001):
                    cp_o.write_row((ok * 4, prios[ok % 5]))

            rflags = ("A", "N", "R")
            lstats = ("F", "O")
            smodes = ("MAIL", "SHIP", "AIR", "TRUCK")
            with Window(meter) as w_ingest:
                with con.cursor().copy(
                    "COPY lineitem_fact (l_orderkey, l_partkey, l_quantity, l_extendedprice, "
                    "l_discount, l_tax, l_returnflag, l_linestatus, l_shipdate, l_shipmode) FROM STDIN"
                ) as cp_l:
                    for i in range(n_rows):
                        ok = ((i % 100_000) + 1) * 4
                        pk = (i % 10_000) + 1
                        qt = float(1 + (i % 30))
                        ep = round(100.0 + (i % 100) * 2.5, 2)
                        dc = round((i % 8) * 0.01, 2)
                        tx = 0.02
                        yr = 1995 + (i % 3)
                        mo = 1 + (i % 9)
                        cp_l.write_row(
                            (
                                ok,
                                pk,
                                qt,
                                ep,
                                dc,
                                tx,
                                rflags[i % 3],
                                lstats[i % 2],
                                f"{yr:04d}-{mo:02d}-15",
                                smodes[i % 4],
                            )
                        )

            q01_sql = (
                "SELECT l_returnflag, l_linestatus, "
                "SUM(l_quantity), SUM(l_extendedprice), "
                "SUM(l_extendedprice * (1 - l_discount)), "
                "SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax)), "
                "AVG(l_quantity), AVG(l_extendedprice), AVG(l_discount), COUNT(*) "
                "FROM lineitem_fact WHERE l_shipdate <= '1998-09-02' "
                "GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus"
            )
            assert len(con.execute(q01_sql).fetchall()) == 6
            q01_lats: list[float] = []
            with Window(meter) as w_q01:
                for _ in range(args.query_runs):
                    t0 = time.perf_counter()
                    r = con.execute(q01_sql).fetchall()
                    q01_lats.append((time.perf_counter() - t0) * 1000.0)
                    assert len(r) == 6

            q14_sql = (
                "SELECT 100.00 * SUM(CASE WHEN p_type LIKE 'PROMO%' "
                "THEN l_extendedprice * (1 - l_discount) ELSE 0 END) "
                "/ SUM(l_extendedprice * (1 - l_discount)) "
                "FROM lineitem_fact, part_dim "
                "WHERE l_partkey = p_partkey AND l_shipdate >= '1995-09-01' AND l_shipdate < '1995-10-01'"
            )
            assert len(con.execute(q14_sql).fetchall()) == 1
            q14_lats: list[float] = []
            with Window(meter) as w_q14:
                for _ in range(args.query_runs):
                    t0 = time.perf_counter()
                    r = con.execute(q14_sql).fetchall()
                    q14_lats.append((time.perf_counter() - t0) * 1000.0)
                    assert len(r) == 1

            q12_sql = (
                "SELECT l_shipmode, "
                "SUM(CASE WHEN o_orderpriority = '1-URGENT' OR o_orderpriority = '2-HIGH' THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN o_orderpriority <> '1-URGENT' AND o_orderpriority <> '2-HIGH' THEN 1 ELSE 0 END) "
                "FROM orders_dim, lineitem_fact "
                "WHERE o_orderkey = l_orderkey AND l_shipmode IN ('MAIL', 'SHIP') "
                "GROUP BY l_shipmode ORDER BY l_shipmode"
            )
            assert len(con.execute(q12_sql).fetchall()) == 2
            q12_lats: list[float] = []
            with Window(meter) as w_q12:
                for _ in range(args.query_runs):
                    t0 = time.perf_counter()
                    r = con.execute(q12_sql).fetchall()
                    q12_lats.append((time.perf_counter() - t0) * 1000.0)
                    assert len(r) == 2

            # ------------------------------------------------------------------
            # 3. High-Skew `HOT` OLTP `c=16` Pipeline Burst (100 Hot Branches + 10k Accounts)
            # ------------------------------------------------------------------
            con.execute("CREATE TABLE hot_branches (id BIGINT PRIMARY KEY, balance BIGINT)")
            con.execute("CREATE TABLE hot_accounts (id BIGINT PRIMARY KEY, bid BIGINT, balance BIGINT)")
            con.execute("CREATE TABLE hot_history (seq BIGINT, aid BIGINT, bid BIGINT, delta BIGINT)")
            with con.cursor().copy("COPY hot_branches (id, balance) FROM STDIN") as cb:
                for bid in range(1, 101):
                    cb.write_row((bid, 1_000_000))
            with con.cursor().copy("COPY hot_accounts (id, bid, balance) FROM STDIN") as ca:
                for aid in range(1, 10_001):
                    ca.write_row((aid, ((aid - 1) % 100) + 1, 10_000))
            # Prime lock-free 64-shard `eq_row_shards`
            con.execute("SELECT balance FROM hot_branches WHERE id = 1").fetchall()
            con.execute("SELECT balance FROM hot_accounts WHERE id = 1").fetchall()

        tx_per_worker = 120
        n_workers = 16

        def hot_worker(wid: int) -> int:
            dsn = f"host=127.0.0.1 port={pg_port} user=postgres dbname=jouledb"
            with psycopg.connect(dsn, autocommit=True) as wcon:
                for it in range(tx_per_worker):
                    aid = wid * 600 + (it % 600) + 1
                    bid = wid * 6 + (it % 6) + 1
                    seq = wid * 100_000 + it
                    with wcon.pipeline():
                        wcon.execute("BEGIN")
                        wcon.execute(
                            "UPDATE hot_accounts SET balance = balance + 1 WHERE id = %s",
                            (aid,),
                            prepare=True,
                        )
                        wcon.execute(
                            "UPDATE hot_branches SET balance = balance + 1 WHERE id = %s",
                            (bid,),
                            prepare=True,
                        )
                        wcon.execute(
                            "INSERT INTO hot_history VALUES (%s, %s, %s, 1)",
                            (seq, aid, bid),
                            prepare=True,
                        )
                        wcon.execute("COMMIT")
            return tx_per_worker

        with Window(meter) as w_hot_oltp:
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                total_tx = sum(pool.map(hot_worker, range(n_workers)))

        with psycopg.connect(
            f"host=127.0.0.1 port={pg_port} user=postgres dbname=jouledb",
            autocommit=True,
        ) as con_chk:
            t_settle0 = time.perf_counter()
            b_sum = con_chk.execute("SELECT SUM(balance) FROM hot_branches").fetchone()[0]
            settle_scan_ms = round((time.perf_counter() - t_settle0) * 1000.0, 4)
            assert b_sum == 100 * 1_000_000 + total_tx

        t_p50 = percentile(tourn_lats, 50)
        pos8_p50 = percentile(posix_8way_lats, 50)
        q01_p50 = percentile(q01_lats, 50)
        q14_p50 = percentile(q14_lats, 50)
        q12_p50 = percentile(q12_lats, 50)

        t_mj = round((w_tourn.j * 1000.0) / args.tournament_iters, 4) if w_tourn.j is not None else None
        pos8_mj = round((w_posix8.j * 1000.0) / args.posix_iters, 4) if w_posix8.j is not None else None
        hot_tps = round(total_tx / max(1e-6, w_hot_oltp.t1 - w_hot_oltp.t0), 1)
        hot_mj_per_tx = round((w_hot_oltp.j * 1000.0) / total_tx, 4) if w_hot_oltp.j is not None else None

        src = getattr(meter, "source", "none")
        report = {
            "benchmark": "jouledb_v027_sota_triad",
            "version": "0.27.0",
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
            "world_tournament_snapshot": {
                "snapshot_root": snap_root,
                "candidates_k": k_candidates,
                "pareto_count": pareto_cnt,
                "attestation_blake3": attestation_hex,
                "parallel_8way_tournament": {
                    "runs": args.tournament_iters,
                    "p50_ms": t_p50,
                    "p95_ms": percentile(tourn_lats, 95),
                    "per_candidate_amortized_ms": round(t_p50 / k_candidates, 4),
                    "reported_j": round(w_tourn.j, 4) if w_tourn.j is not None else None,
                    "mj_per_8way_tournament": t_mj,
                    "mj_per_candidate": round(t_mj / k_candidates, 4) if t_mj is not None else None,
                },
                "posix_8way_zero_ambient_sh": {
                    "runs": args.posix_iters,
                    "p50_ms": pos8_p50,
                    "p95_ms": percentile(posix_8way_lats, 95),
                    "reported_j": round(w_posix8.j, 4) if w_posix8.j is not None else None,
                    "mj_per_8way_batch": pos8_mj,
                },
                "speedup_vs_posix_8way_x": round(pos8_p50 / max(1e-6, t_p50), 2),
                "energy_reduction_vs_posix_8way_x": (
                    round(pos8_mj / max(1e-6, t_mj), 2)
                    if (pos8_mj is not None and t_mj is not None)
                    else None
                ),
            },
            "flat_vcol_prog_and_dict_case_joins": {
                "rows": n_rows,
                "copy_ingest_rows_per_sec": round(n_rows / max(1e-6, w_ingest.t1 - w_ingest.t0), 1),
                "q01_8agg_dict_groupby_p50_ms": q01_p50,
                "q01_8agg_dict_groupby_p95_ms": percentile(q01_lats, 95),
                "q01_million_rows_per_sec": round((n_rows / 1e6) / (q01_p50 / 1000.0), 2),
                "q01_reported_j": round(w_q01.j, 4) if w_q01.j is not None else None,
                "q14_dict_mask_promo_join_p50_ms": q14_p50,
                "q14_dict_mask_promo_join_p95_ms": percentile(q14_lats, 95),
                "q14_reported_j": round(w_q14.j, 4) if w_q14.j is not None else None,
                "q12_int_case_mask_join_p50_ms": q12_p50,
                "q12_int_case_mask_join_p95_ms": percentile(q12_lats, 95),
                "q12_reported_j": round(w_q12.j, 4) if w_q12.j is not None else None,
            },
            "hot_deferred_secondary_index_oltp": {
                "concurrency": n_workers,
                "total_transactions": total_tx,
                "hot_branches": 100,
                "hot_accounts": 10000,
                "tps": hot_tps,
                "reported_j": round(w_hot_oltp.j, 4) if w_hot_oltp.j is not None else None,
                "mj_per_tx": hot_mj_per_tx,
                "post_burst_secondary_settle_scan_ms": settle_scan_ms,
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
