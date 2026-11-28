#!/usr/bin/env python3
"""Bare-Metal RAPL Benchmark for JouleDB v0.22.0 SOTA Triad:
  1. In-Process Sandboxed WASI (`.wasm`) Execution vs Zero-Ambient POSIX `/bin/sh` & `git worktree`
  2. Lossless `ALP` (`f64`) + `FSST` (`Text`) `.jcol` On-Disk Segment Compression Ratio & Scan Throughput

All energy figures segregate hardware RAPL/SMC (`reported_j`) from analytical estimates.
"""
import argparse
import base64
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
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import Window, make_meter  # noqa: E402


def percentile(vals, pct: float):
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return round(s[f], 4)
    return round(s[f] + (s[c] - s[f]) * (k - f), 4)


def leb_u32(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            b |= 0x80
        out.append(b)
        if not v:
            return bytes(out)


def leb_i32(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if (v == 0 and (b & 0x40) == 0) or (v == -1 and (b & 0x40) != 0):
            out.append(b)
            return bytes(out)
        out.append(b | 0x80)


def wasm_section(sec_id: int, payload: bytes) -> bytes:
    return bytes([sec_id]) + leb_u32(len(payload)) + payload


def build_wasi_transform_wasm() -> bytes:
    """Standard WebAssembly v1 (`\\0asm\\x01`) WASI module:
    Reads `/work/in.txt`, uppercases ASCII in a loop, writes `/work/out.txt`,
    verifies `/etc/shadow` returns `ERRNO_ACCES == 2`, and prints `WASI_OK\\n` to stdout.
    """
    wasm = bytearray(b"\x00asm\x01\x00\x00\x00")
    sec_types = bytearray()
    sec_types += leb_u32(4)
    sec_types += bytes([0x60, 9, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 0x7E, 0x7E, 0x7F, 0x7F, 1, 0x7F])  # path_open
    sec_types += bytes([0x60, 4, 0x7F, 0x7F, 0x7F, 0x7F, 1, 0x7F])  # fd_read / fd_write
    sec_types += bytes([0x60, 1, 0x7F, 1, 0x7F])  # fd_close
    sec_types += bytes([0x60, 0, 0])  # _start
    wasm += wasm_section(1, bytes(sec_types))

    mod = b"wasi_snapshot_preview1"
    sec_imp = bytearray(leb_u32(4))
    for fname, tidx in [(b"path_open", 0), (b"fd_read", 1), (b"fd_write", 1), (b"fd_close", 2)]:
        sec_imp += leb_u32(len(mod)) + mod + leb_u32(len(fname)) + fname + bytes([0x00]) + leb_u32(tidx)
    wasm += wasm_section(2, bytes(sec_imp))
    wasm += wasm_section(3, bytes([1, 3]))  # func 4 = _start
    wasm += wasm_section(5, bytes([1, 1, 1, 4]))  # memory 1..4 pages

    sec_exp = bytearray(leb_u32(2))
    sec_exp += bytes([6]) + b"memory" + bytes([0x02, 0])
    sec_exp += bytes([6]) + b"_start" + bytes([0x00, 4])
    wasm += wasm_section(7, bytes(sec_exp))

    c = bytearray()
    c += leb_u32(1) + leb_u32(4) + bytes([0x7F])  # 4 i32 locals

    def i32c(val: int):
        c.append(0x41)
        c.extend(leb_i32(val))

    def i64c(val: int):
        c.append(0x42)
        c.extend(leb_i32(val))

    # Open & read `/work/in.txt` (0..12)
    for x in (3, 0, 0, 12, 0):
        i32c(x)
    i64c(0)
    i64c(0)
    i32c(0)
    i32c(128)
    c += bytes([0x10, 0, 0x1A])
    i32c(128)
    c += bytes([0x28, 2, 0, 0x21, 0])
    i32c(136)
    i32c(256)
    c += bytes([0x36, 2, 0])
    i32c(140)
    i32c(128)
    c += bytes([0x36, 2, 0])
    c += bytes([0x20, 0])
    i32c(136)
    i32c(1)
    i32c(144)
    c += bytes([0x10, 1, 0x1A])
    i32c(144)
    c += bytes([0x28, 2, 0, 0x21, 1])
    c += bytes([0x20, 0, 0x10, 3, 0x1A])

    # Uppercase loop
    i32c(0)
    c += bytes([0x21, 2, 0x02, 0x40, 0x03, 0x40, 0x20, 2, 0x20, 1, 0x4E, 0x0D, 1, 0x20, 2])
    i32c(256)
    c += bytes([0x6A, 0x2D, 0, 0, 0x21, 3, 0x20, 3])
    i32c(97)
    c += bytes([0x4E, 0x20, 3])
    i32c(122)
    c += bytes([0x4C, 0x71, 0x04, 0x40, 0x20, 2])
    i32c(256)
    c += bytes([0x6A, 0x20, 3])
    i32c(32)
    c += bytes([0x6B, 0x3A, 0, 0, 0x0B, 0x20, 2])
    i32c(1)
    c += bytes([0x6A, 0x21, 2, 0x0C, 0, 0x0B, 0x0B])

    # Create & write `/work/out.txt` (16..29)
    for x in (3, 0, 16, 13, 9):
        i32c(x)
    i64c(64)
    i64c(0)
    i32c(0)
    i32c(128)
    c += bytes([0x10, 0, 0x1A])
    i32c(128)
    c += bytes([0x28, 2, 0, 0x21, 0])
    i32c(136)
    i32c(256)
    c += bytes([0x36, 2, 0])
    i32c(140)
    c += bytes([0x20, 1, 0x36, 2, 0, 0x20, 0])
    i32c(136)
    i32c(1)
    i32c(144)
    c += bytes([0x10, 2, 0x1A, 0x20, 0, 0x10, 3, 0x1A])

    # Check `/etc/shadow` (64..75) => ERRNO_ACCES == 2 => stdout `WASI_OK\n` (80..88)
    for x in (3, 0, 64, 11, 0):
        i32c(x)
    i64c(0)
    i64c(0)
    i32c(0)
    i32c(128)
    c += bytes([0x10, 0])
    i32c(2)
    c += bytes([0x46, 0x04, 0x40])
    i32c(136)
    i32c(80)
    c += bytes([0x36, 2, 0])
    i32c(140)
    i32c(8)
    c += bytes([0x36, 2, 0])
    i32c(1)
    i32c(136)
    i32c(1)
    i32c(144)
    c += bytes([0x10, 2, 0x1A, 0x0B, 0x0B])

    sec_code = leb_u32(1) + leb_u32(len(c)) + bytes(c)
    wasm += wasm_section(10, sec_code)

    data_blob = bytearray(96)
    data_blob[0:12] = b"/work/in.txt"
    data_blob[16:29] = b"/work/out.txt"
    data_blob[64:75] = b"/etc/shadow"
    data_blob[80:88] = b"WASI_OK\n"
    sec_data = leb_u32(1) + bytes([0x00, 0x41, 0x00, 0x0B]) + leb_u32(len(data_blob)) + bytes(data_blob)
    wasm += wasm_section(11, sec_data)
    return bytes(wasm)


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_tcp(host: str, port: int, timeout_s: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.05)
    return False


def keepalive_json(conn: http.client.HTTPConnection, method: str, path: str, payload=None, raw_bytes=None):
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


def dir_bytes(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            if os.path.isfile(fp):
                total += os.path.getsize(fp)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="target/release/jouledb")
    ap.add_argument("--wasi-runs", type=int, default=100)
    ap.add_argument("--jcol-rows", type=int, default=1_000_000)
    ap.add_argument("--scan-runs", type=int, default=30)
    ap.add_argument("--out", default="bench/results/v022_sota_triad_bench.json")
    args = ap.parse_args()

    meter = make_meter()
    meter.start()

    work_dir = tempfile.mkdtemp(prefix="jdb-v022-triad-")
    db_dir = os.path.join(work_dir, "db")
    os.makedirs(db_dir, exist_ok=True)
    http_port = 28640
    pg_port = http_port + 2

    env = os.environ.copy()
    env["JOULEDB_COL_SPILL_ROWS"] = "131072"
    env["JOULEDB_SYNC_COMMIT"] = "on"
    env["JOULEDB_AUTH_ENABLED"] = "false"
    env["JOULEDB_DISABLE_RATE_LIMIT"] = "1"

    proc = subprocess.Popen(
        [args.bin, "-p", str(http_port), "-d", db_dir, "--no-jwp"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        if not wait_tcp("127.0.0.1", http_port) or not wait_tcp("127.0.0.1", pg_port):
            raise RuntimeError("jouledb server failed to listen")

        conn = http.client.HTTPConnection("127.0.0.1", http_port, timeout=30.0)

        # ------------------------------------------------------------------
        # 1. Seed 200-file WorldCommit repo & benchmark In-Process WASI vs POSIX /bin/sh
        # ------------------------------------------------------------------
        for idx in range(200):
            keepalive_json(
                conn,
                "POST",
                "/api/v1/query",
                {"sql": f"WORLD WRITE FILE '/repo/f_{idx:03d}.txt' CONTENT 'module_line_{idx}' IN main"},
            )
        keepalive_json(
            conn,
            "POST",
            "/api/v1/query",
            {"sql": "WORLD WRITE FILE '/work/in.txt' CONTENT 'jouledb_v022_wasi_payload\\n' IN main"},
        )
        keepalive_json(
            conn,
            "POST",
            "/api/v1/query",
            {"sql": "WORLD WRITE FILE '/etc/shadow' CONTENT 'restricted' IN main"},
        )
        keepalive_json(conn, "POST", "/api/v1/query", {"sql": "FORK WORLD w_wasi FROM main"})
        keepalive_json(conn, "POST", "/api/v1/query", {"sql": "FORK WORLD w_posix FROM main"})

        for wname in ("w_wasi", "w_posix"):
            keepalive_json(
                conn,
                "POST",
                f"/api/v1/worlds/{wname}/capabilities",
                {
                    "allowed_vfs_prefixes": ["/work", "/mod", "/repo"],
                    "allowed_sql_tables": [],
                    "allowed_egress_hosts": [],
                    "sealed_secret_handles": ["bench_token"],
                    "max_energy_uj": 50000,
                },
            )

        wasm_bin = build_wasi_transform_wasm()
        st, _ = keepalive_json(
            conn,
            "PUT",
            "/dav/worlds/w_wasi/mod/pipeline.wasm",
            raw_bytes=wasm_bin,
        )
        assert st in (200, 201, 204), f"unexpected WebDAV PUT status: {st}"

        # Warmup 1 WASI call
        _, warm_resp = keepalive_json(
            conn,
            "POST",
            "/api/v1/worlds/w_wasi/exec",
            {"program": "/mod/pipeline.wasm", "args": []},
        )
        warm_rcpt = warm_resp.get("receipt", warm_resp)
        assert warm_rcpt.get("exit_code") == 0, f"WASI warmup failed: {warm_resp}"
        assert warm_rcpt.get("stdout") == "WASI_OK\n", f"WASI stdout mismatch: {warm_resp}"

        wasi_lats = []
        with Window(meter) as w_wasi:
            for i in range(args.wasi_runs):
                t0 = time.perf_counter()
                _, rc_wrap = keepalive_json(
                    conn,
                    "POST",
                    "/api/v1/worlds/w_wasi/exec",
                    {"program": "/mod/pipeline.wasm", "args": [str(i)]},
                )
                wasi_lats.append((time.perf_counter() - t0) * 1000.0)
                rc = rc_wrap.get("receipt", rc_wrap)
                if rc.get("exit_code") != 0:
                    raise RuntimeError(f"WASI exec failed: {rc_wrap}")

        posix_runs = max(20, args.wasi_runs // 2)
        posix_lats = []
        with Window(meter) as w_posix:
            for i in range(posix_runs):
                t0 = time.perf_counter()
                _, rc_wrap = keepalive_json(
                    conn,
                    "POST",
                    "/api/v1/worlds/w_posix/exec",
                    {
                        "program": "/bin/sh",
                        "args": ["-c", "tr 'a-z' 'A-Z' < work/in.txt > work/out.txt && printf 'POSIX_OK\\n'"],
                    },
                )
                posix_lats.append((time.perf_counter() - t0) * 1000.0)
                rc = rc_wrap.get("receipt", rc_wrap)
                if rc.get("exit_code") != 0:
                    raise RuntimeError(f"POSIX exec failed: {rc_wrap}")
        conn.close()

        # ------------------------------------------------------------------
        # 2. Benchmark ALP + FSST `.jcol` Segment Compression & Vectorized Scans
        # ------------------------------------------------------------------
        import psycopg

        n_rows = args.jcol_rows
        raw_uncompressed_bytes = 0

        with psycopg.connect(
            host="127.0.0.1", port=pg_port, user="postgres", dbname="jouledb", sslmode="disable", autocommit=True
        ) as con:
            con.execute(
                "CREATE TABLE telemetry_v022 ("
                "ts BIGINT, sensor_id BIGINT, voltage DOUBLE PRECISION, "
                "discount DOUBLE PRECISION, endpoint TEXT)"
            )
            with Window(meter) as w_ingest:
                with con.cursor().copy(
                    "COPY telemetry_v022 (ts, sensor_id, voltage, discount, endpoint) FROM STDIN"
                ) as cp:
                    for i in range(n_rows):
                        ts = 1_700_000_000_000 + i * 10
                        sid = i % 1000
                        volt = round(11.50 + (i % 400) * 0.01, 2)
                        disc = round((i % 11) * 0.01, 2)
                        ep = f"https://edge.jouledb.org/v022/worlds/prod/sensors/node_{i % 50000:05d}/stream.jcol"
                        raw_uncompressed_bytes += 8 + 8 + 8 + 8 + len(ep)
                        cp.write_row((ts, sid, volt, disc, ep))

            col_seg_dir = os.path.join(db_dir, "amorphic", "col_segments")
            if not os.path.isdir(col_seg_dir):
                col_seg_dir = os.path.join(db_dir, "col_segments")
            jcol_disk_bytes = dir_bytes(col_seg_dir)
            assert jcol_disk_bytes > 0, f"expected non-zero .jcol disk segments in {col_seg_dir}"
            comp_ratio = round(raw_uncompressed_bytes / jcol_disk_bytes, 3)

            # Warmup analytical queries
            r_agg = con.execute(
                "SELECT COUNT(*), SUM(voltage * (1.0 - discount)), AVG(voltage) "
                "FROM telemetry_v022 WHERE sensor_id BETWEEN 100 AND 599"
            ).fetchone()
            r_dist = con.execute("SELECT COUNT(DISTINCT endpoint) FROM telemetry_v022").fetchone()
            assert int(r_agg[0]) == n_rows // 2
            assert int(r_dist[0]) == min(50000, n_rows)

            agg_lats = []
            with Window(meter) as w_agg_scan:
                for _ in range(args.scan_runs):
                    t0 = time.perf_counter()
                    con.execute(
                        "SELECT COUNT(*), SUM(voltage * (1.0 - discount)), AVG(voltage) "
                        "FROM telemetry_v022 WHERE sensor_id BETWEEN 100 AND 599"
                    ).fetchone()
                    agg_lats.append((time.perf_counter() - t0) * 1000.0)

            dist_lats = []
            with Window(meter) as w_dist_scan:
                for _ in range(max(10, args.scan_runs // 3)):
                    t0 = time.perf_counter()
                    con.execute("SELECT COUNT(DISTINCT endpoint) FROM telemetry_v022").fetchone()
                    dist_lats.append((time.perf_counter() - t0) * 1000.0)

        wasi_p50 = percentile(wasi_lats, 50)
        posix_p50 = percentile(posix_lats, 50)
        wasi_mj = round((w_wasi.j * 1000.0) / args.wasi_runs, 4) if w_wasi.j is not None else None
        posix_mj = round((w_posix.j * 1000.0) / posix_runs, 4) if w_posix.j is not None else None
        agg_p50 = percentile(agg_lats, 50)

        report = {
            "benchmark": "jouledb_v022_sota_triad",
            "version": "0.22.0",
            "platform": {
                "system": platform.system(),
                "machine": platform.machine(),
                "release": platform.release(),
                "cpu_count": os.cpu_count(),
                "energy_source": getattr(meter, "source", "none"),
                "energy_evidence": (
                    "reported_j"
                    if getattr(meter, "source", "none") != "none"
                    and not getattr(meter, "source", "none").startswith("none")
                    else "unmetered"
                ),
            },
            "wasi_sandbox_vs_posix": {
                "wasi_module_bytes": len(wasm_bin),
                "world_repo_files": 202,
                "wasi_in_process": {
                    "runs": args.wasi_runs,
                    "p50_ms": wasi_p50,
                    "p95_ms": percentile(wasi_lats, 95),
                    "execs_per_sec": round(args.wasi_runs / max(1e-6, w_wasi.t1 - w_wasi.t0), 2),
                    "reported_j": round(w_wasi.j, 4) if w_wasi.j is not None else None,
                    "mj_per_exec": wasi_mj,
                    "capability_acces_verified": True,
                },
                "posix_zero_ambient_sh": {
                    "runs": posix_runs,
                    "p50_ms": posix_p50,
                    "p95_ms": percentile(posix_lats, 95),
                    "execs_per_sec": round(posix_runs / max(1e-6, w_posix.t1 - w_posix.t0), 2),
                    "reported_j": round(w_posix.j, 4) if w_posix.j is not None else None,
                    "mj_per_exec": posix_mj,
                },
                "wasi_speedup_vs_posix_p50": round(posix_p50 / max(1e-6, wasi_p50), 2),
                "wasi_energy_saving_vs_posix": (
                    round(posix_mj / max(1e-6, wasi_mj), 2)
                    if (wasi_mj is not None and posix_mj is not None and wasi_mj > 0)
                    else None
                ),
            },
            "alp_fsst_jcol_compression": {
                "rows": n_rows,
                "raw_uncompressed_bytes": raw_uncompressed_bytes,
                "jcol_compressed_disk_bytes": jcol_disk_bytes,
                "compression_ratio_x": comp_ratio,
                "space_savings_pct": round((1.0 - (jcol_disk_bytes / max(1, raw_uncompressed_bytes))) * 100.0, 2),
                "copy_ingest": {
                    "elapsed_s": round(w_ingest.t1 - w_ingest.t0, 4),
                    "rows_per_sec": round(n_rows / max(1e-6, w_ingest.t1 - w_ingest.t0), 1),
                    "reported_j": round(w_ingest.j, 4) if w_ingest.j is not None else None,
                },
                "vectorized_alp_scan": {
                    "runs": args.scan_runs,
                    "p50_ms": agg_p50,
                    "p95_ms": percentile(agg_lats, 95),
                    "million_rows_per_sec_p50": round((n_rows / 1e6) / max(1e-6, agg_p50 / 1000.0), 2),
                    "reported_j": round(w_agg_scan.j, 4) if w_agg_scan.j is not None else None,
                },
                "fsst_distinct_text_scan": {
                    "runs": len(dist_lats),
                    "distinct_uris": int(r_dist[0]),
                    "p50_ms": percentile(dist_lats, 50),
                    "p95_ms": percentile(dist_lats, 95),
                    "reported_j": round(w_dist_scan.j, 4) if w_dist_scan.j is not None else None,
                },
            },
        }

        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(json.dumps(report, indent=2))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        meter.stop()
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
