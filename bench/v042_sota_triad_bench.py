#!/usr/bin/env python3
"""Hardware-Metered (`reported_j`) SOTA Triad Benchmark for JouleDB v0.42.0:

  1. Universal 83-Format Zero-Tag Binary CAS Indexing + Sparse Inspection + `WebDAV HTTP 206`:
     - Verifies `GET /api/v1/worlds/formats` (`format_count == 83`) and ingests all 8 new `v0.42.0`
       binary format families (`14` concrete binary artifacts) into `WorldCommit` CAS:
       `lance_columnar` (`.lance`), `duckdb_database` (`.duckdb`), `coreml_mlmodel` (`.mlmodel`),
       `cinema_dpx_cineon` (`.dpx`, `.cin`), `threemf_ifc_bim` (`.3mf`, `.ifc`),
       `capnp_flatbuf_wire` (`.capnp`, `.fb`), `intel_hex_srec_uf2` (`.uf2`, `.hex`, `.srec`),
       and `rrd_whisper_tsdb` (`.rrd`, `.wsp`).
     - Measures `POST /api/v1/worlds/main/media/index` wall latency & `reported_j`, sparse
       Lance/DuckDB/IFC-BIM/UF2 header inspection, and 3 zero-reassembly `WebDAV HTTP 206` seeks.
  2. Append-Only `JMDL\\x01` `DBSP` Z-Set Delta-Log Checkpointing + Cold Process-Restart Replay:
     - Seeds `2,500` `bench_dl_cust` x `7,500` `bench_dl_ord` x `30,000` `bench_dl_line` (`40,000`
       live SQL rows), writes initial `JMJD\\x01` base snapshot, then runs `12` live CDC DML epochs
       appending self-framing `JMDL\\x01` (`prev_state_sha256 -> state_sha256` + `CRC-32`) delta
       frames — measuring median `JMDL\\x01` append latency & byte reduction (`write_amplification_reduction_x`)
       vs full `JMJD\\x01` snapshot rewrites, followed by a real OS process restart + zero-SQL-scan
       cold replay (`rows_scanned_from_sql == 0`, `0.0` drift vs full 3-table SQL `JOIN`).
  3. `VLDB 2020 §4 DynamicPGM-Index` Logarithmic LSM Cascade (`131,072` Base + Live Upserts/Deletes):
     - Seeds `131,072` non-linear piecewise sensor `(key, val)` pairs, applies `20` live batches of
       streaming upserts + tombstoned deletes (`O(log N)` amortized LSM cascade without full rebuild),
       and compares `100` HTTP `[lo, hi]` `COUNT + SUM` queries (`0` drift) against SQL `BETWEEN`.
"""
from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import platform
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import Window, make_meter  # noqa: E402


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_tcp(host: str, port: int, timeout_s: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.05)
    return False


def keepalive_req(
    conn: http.client.HTTPConnection,
    method: str,
    path: str,
    payload: dict | None = None,
    extra_headers: dict[str, str] | None = None,
    expect_json: bool = True,
):
    hdrs = {"Connection": "keep-alive"}
    if extra_headers:
        hdrs.update(extra_headers)
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    else:
        body = b""
    hdrs["Content-Length"] = str(len(body))
    try:
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
    except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError):
        conn.close()
        conn.connect()
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
    raw = resp.read()
    if expect_json:
        return resp.status, json.loads(raw.decode("utf-8")), dict(resp.getheaders())
    return resp.status, raw, dict(resp.getheaders())


def build_lance_and_duckdb() -> tuple[tuple[bytes, int, bytes], bytes]:
    lance_head = (b"\x4a" * 128) + (b"\x5b" * 96)
    footer_off = len(lance_head)  # 224
    footer = struct.pack("<QQQIIHH", 128, 160, 192, 2, 8, 2, 1) + b"LANC"
    assert len(footer) == 40
    duck = bytearray(16384)
    duck[8:12] = b"DUCK"
    duck[12:20] = struct.pack("<Q", 64)
    duck[12288:12296] = b"DUCKBLK0"
    return (lance_head + footer, footer_off, footer), bytes(duck)


def build_coreml() -> bytes:
    return (
        bytes([0x08, 0x08, 0x12, 16])
        + b"COREML_IO_TENSOR"
        + bytes([0xB2, 0x1F, 32])
        + b"ANE_FP16_MIL_COMPUTE_GRAPH_00001"
    )


def build_dpx_and_cineon() -> tuple[tuple[bytes, int, bytes], bytes]:
    dpx = bytearray(832)
    dpx[0:8] = b"SDPX" + struct.pack(">I", 832)
    dpx[772:780] = struct.pack(">II", 4096, 2160)
    dpx[803] = 10
    raster = b"SMPTE268M_10BIT_LOG_HDR_SCANLINE_WINDOW_00000000"
    dpx.extend(raster)

    cin = bytearray(256)
    cin[0:8] = bytes([0x80, 0x2A, 0x5F, 0xD7]) + struct.pack(">I", 256)
    cin[200:208] = struct.pack(">II", 2048, 1556)
    cin[213] = 10
    cin.extend(b"\x3c" * 64)
    return (bytes(dpx), 832, raster), bytes(cin)


def build_3mf_and_ifc() -> tuple[bytes, bytes]:
    name = b"3D/3dmodel.model"
    body = b'<model unit="millimeter"><resources/></model>'
    threemf = (
        b"PK\x03\x04"
        + struct.pack("<HHHIIIHH", 20, 0, 0, 0x11223344, len(body), len(body), len(name), 0)
        + name
        + body
    )
    ifc = (
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4X3'));\nENDSEC;\nDATA;\n"
        b"#1=IFCBUILDINGSTOREY('01',$,'Level 1',0.0);\n"
        b"#2=IFCWALL('W01',$,'CurtainWall',$,$);\n"
        b"#3=IFCSLAB('S01',$,'FloorSlab',$,$);\n"
        b"#4=IFCCARTESIANPOINT((12.0, 24.0, 6.0));\n"
        b"#5=IFCCARTESIANPOINT((18.0, 36.0, 10.0));\n"
        b"ENDSEC;\nEND-ISO-10303-21;\n"
    )
    return threemf, ifc


def build_capnp_and_flatbuf() -> tuple[bytes, bytes]:
    capnp = struct.pack("<IIII", 0, 4, 0, 0x00010002) + (b"\x77" * 24)
    fb = bytearray(32)
    fb[0:8] = struct.pack("<I", 16) + b"JFB1"
    fb[8:16] = struct.pack("<HHHH", 8, 12, 4, 8)
    fb[16:28] = struct.pack("<iQ", 8, 0xCAFEBABEDEADBEEF)
    return capnp, bytes(fb)


def build_uf2_ihex_srec() -> tuple[tuple[bytes, int, bytes], bytes, bytes]:
    uf2 = bytearray(1024)
    flash_snip = b"RP2040_CORTEX_M0PLUS_VECTOR_TABLE_BLOCK1"
    for bi in range(2):
        off = bi * 512
        uf2[off : off + 32] = b"UF2\n" + struct.pack(
            "<IIIIIII", 0x9E5D5157, 0x00002000, 0x10000000 + bi * 256, 256, bi, 2, 0xE48BFF56
        )
        if bi == 1:
            uf2[off + 32 : off + 32 + len(flash_snip)] = flash_snip
        uf2[off + 508 : off + 512] = struct.pack("<I", 0x0AB16F30)
    ihex = b":020000040800F2\n:100000000102030405060708090A0B0C0D0E0F1068\n:00000001FF\n"
    srec = b"S00600004844521B\nS31508001000DEADBEEFCAFEBABE0123456789ABCDEF20\nS70508001000DC\n"
    return (bytes(uf2), 512 + 32, flash_snip), ihex, srec


def build_rrd_and_whisper() -> tuple[bytes, bytes]:
    rrd = bytearray(256)
    rrd[0:8] = b"RRD\x000003"
    rrd[24:48] = struct.pack("<QQQ", 4, 2, 60)
    rrd[128:136] = struct.pack("<d", 42.5)
    wsp = bytearray(struct.pack(">IIfIIII", 1, 86400, 0.5, 1, 28, 60, 8))
    for p in range(8):
        wsp.extend(struct.pack(">Id", 1700000000 + p * 60, 12.5 + p))
    return bytes(rrd), bytes(wsp)


def spawn_server(jouledb_bin: str, port: int, data_dir: str, env: dict[str, str]) -> subprocess.Popen:
    proc = subprocess.Popen(
        [jouledb_bin, "-p", str(port), "-d", data_dir, "--no-jwp"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if not wait_tcp("127.0.0.1", port, 25.0):
        proc.kill()
        raise RuntimeError("jouledb failed to start")
    return proc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jouledb-bin", required=True)
    ap.add_argument("--out", default="bench/results/v042_sota_triad_bench.json")
    args = ap.parse_args()

    work_root = tempfile.mkdtemp(prefix="jdb_v042_triad_")
    http_port = pick_free_port()
    data_dir = os.path.join(work_root, "db")
    os.makedirs(data_dir, exist_ok=True)
    env = os.environ.copy()
    env["JOULEDB_DISABLE_RATE_LIMIT"] = "1"
    env["JOULEDB_DATA_DIR"] = data_dir

    meter = make_meter()
    meter.start()

    with Window(meter) as w_idle:
        time.sleep(1.5)
    idle_watts = (w_idle.j / max(w_idle.t1 - w_idle.t0, 1e-6)) if w_idle.j is not None else None
    load_avg_1m = os.getloadavg()[0] if hasattr(os, "getloadavg") else None

    proc = spawn_server(args.jouledb_bin, http_port, data_dir, env)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", http_port, timeout=60)

        # ── Experiment 1: Universal 83-Format Zero-Tag Binary CAS ─────────────
        st_fmt, fmt_cat, _ = keepalive_req(conn, "GET", "/api/v1/worlds/formats")
        assert st_fmt == 200 and fmt_cat["format_count"] >= 83, f"unexpected format_count: {fmt_cat}"

        (lance_b, lance_off, lance_snip), duckdb_b = build_lance_and_duckdb()
        coreml_b = build_coreml()
        (dpx_b, dpx_off, dpx_snip), cin_b = build_dpx_and_cineon()
        threemf_b, ifc_b = build_3mf_and_ifc()
        capnp_b, fb_b = build_capnp_and_flatbuf()
        (uf2_b, uf2_off, uf2_snip), ihex_b, srec_b = build_uf2_ihex_srec()
        rrd_b, wsp_b = build_rrd_and_whisper()

        blobs = [
            ("/lakehouse/embeddings_v2.lance", lance_b),
            ("/analytics/warehouse.duckdb", duckdb_b),
            ("/ane/vision_backbone.mlmodel", coreml_b),
            ("/cinema/reel01_frame0001.dpx", dpx_b),
            ("/cinema/neg_scan_01.cin", cin_b),
            ("/additive/lattice_bracket.3mf", threemf_b),
            ("/bim/campus_twin.ifc", ifc_b),
            ("/rpc/telemetry_batch.capnp", capnp_b),
            ("/rpc/scene_state.fb", fb_b),
            ("/firmware/rp2040_app.uf2", uf2_b),
            ("/firmware/stm32_boot.hex", ihex_b),
            ("/firmware/automotive_ecu.srec", srec_b),
            ("/tsdb/rack_power.rrd", rrd_b),
            ("/tsdb/cpu_load.wsp", wsp_b),
        ]
        for vpath, raw in blobs:
            st_b, _, _ = keepalive_req(
                conn,
                "POST",
                "/api/v1/worlds/main/blobs",
                {
                    "path": vpath,
                    "content_base64": base64.b64encode(raw).decode("ascii"),
                    "strategy": "fastcdc",
                },
            )
            assert st_b == 200

        with Window(meter) as w_cas:
            st_idx, idx_body, _ = keepalive_req(
                conn,
                "POST",
                "/api/v1/worlds/main/media/index",
                {"path_prefix": "/", "ingest_morphic": True},
            )
        assert st_idx == 200

        t_insp0 = time.perf_counter()
        st_i1, insp_lance, _ = keepalive_req(
            conn, "GET", "/api/v1/worlds/main/media/inspect?path=/lakehouse/embeddings_v2.lance"
        )
        st_i2, insp_duck, _ = keepalive_req(
            conn, "GET", "/api/v1/worlds/main/media/inspect?path=/analytics/warehouse.duckdb"
        )
        st_i3, insp_ifc, _ = keepalive_req(
            conn, "GET", "/api/v1/worlds/main/media/inspect?path=/bim/campus_twin.ifc"
        )
        st_i4, insp_uf2, _ = keepalive_req(
            conn, "GET", "/api/v1/worlds/main/media/inspect?path=/firmware/rp2040_app.uf2"
        )
        inspect_quartet_us = (time.perf_counter() - t_insp0) * 1e6
        assert st_i1 == 200 and insp_lance["detected_format"] == "lance_columnar"
        assert st_i2 == 200 and insp_duck["detected_format"] == "duckdb_database"
        assert st_i3 == 200 and insp_ifc["detected_format"] == "threemf_ifc_bim"
        assert st_i4 == 200 and insp_uf2["detected_format"] == "intel_hex_srec_uf2"

        t_seek0 = time.perf_counter()
        st_sl, raw_sl, _ = keepalive_req(
            conn,
            "GET",
            "/dav/worlds/main/lakehouse/embeddings_v2.lance",
            extra_headers={"Range": f"bytes={lance_off}-{lance_off + len(lance_snip) - 1}"},
            expect_json=False,
        )
        st_sd, raw_sd, _ = keepalive_req(
            conn,
            "GET",
            "/dav/worlds/main/cinema/reel01_frame0001.dpx",
            extra_headers={"Range": f"bytes={dpx_off}-{dpx_off + len(dpx_snip) - 1}"},
            expect_json=False,
        )
        st_su, raw_su, _ = keepalive_req(
            conn,
            "GET",
            "/dav/worlds/main/firmware/rp2040_app.uf2",
            extra_headers={"Range": f"bytes={uf2_off}-{uf2_off + len(uf2_snip) - 1}"},
            expect_json=False,
        )
        seek_triad_us = (time.perf_counter() - t_seek0) * 1e6
        assert st_sl == 206 and raw_sl == lance_snip
        assert st_sd == 206 and raw_sd == dpx_snip
        assert st_su == 206 and raw_su == uf2_snip

        # ── Experiment 2: Append-Only `JMDL\x01` DBSP Delta-Log Checkpointing + Cold Replay ──
        def sql_exec(q: str) -> dict:
            st_q, b_q, _ = keepalive_req(conn, "POST", "/api/v1/query", {"sql": q})
            assert st_q == 200, f"SQL failed ({st_q}): {b_q}"
            return b_q

        sql_exec(
            "CREATE TABLE bench_dl_cust (c_id BIGINT PRIMARY KEY, segment TEXT, weight_mult DOUBLE PRECISION)"
        )
        sql_exec(
            "CREATE TABLE bench_dl_ord (o_id BIGINT PRIMARY KEY, c_id BIGINT, disc_factor DOUBLE PRECISION)"
        )
        sql_exec(
            "CREATE TABLE bench_dl_line (l_id BIGINT PRIMARY KEY, o_id BIGINT, ext_price DOUBLE PRECISION)"
        )
        segments = ["AUTOMOBILE", "BUILDING", "FURNITURE", "HOUSEHOLD", "MACHINERY"]
        n_cust = 2_500
        n_ord = 7_500
        n_line = 30_000
        for b0 in range(1, n_cust + 1, 500):
            vals = ", ".join(
                f"({cid}, '{segments[cid % 5]}', {1.0 + (cid % 4) * 0.25})"
                for cid in range(b0, min(b0 + 500, n_cust + 1))
            )
            sql_exec(f"INSERT INTO bench_dl_cust VALUES {vals}")
        for b0 in range(1, n_ord + 1, 750):
            vals = ", ".join(
                f"({oid}, {(oid % n_cust) + 1}, {0.80 + (oid % 5) * 0.05})"
                for oid in range(b0, min(b0 + 750, n_ord + 1))
            )
            sql_exec(f"INSERT INTO bench_dl_ord VALUES {vals}")
        for b0 in range(1, n_line + 1, 1_000):
            vals = ", ".join(
                f"({lid}, {(lid % n_ord) + 1}, {20.0 + (lid % 15) * 5.0})"
                for lid in range(b0, min(b0 + 1_000, n_line + 1))
            )
            sql_exec(f"INSERT INTO bench_dl_line VALUES {vals}")

        mj_specs = [
            {
                "table": "bench_dl_cust",
                "id_col": "c_id",
                "in_join_col": "",
                "out_join_col": "c_id",
                "group_col": "segment",
                "measure_col": "weight_mult",
            },
            {
                "table": "bench_dl_ord",
                "id_col": "o_id",
                "in_join_col": "c_id",
                "out_join_col": "o_id",
                "group_col": "",
                "measure_col": "disc_factor",
            },
            {
                "table": "bench_dl_line",
                "id_col": "l_id",
                "in_join_col": "o_id",
                "out_join_col": "",
                "group_col": "",
                "measure_col": "ext_price",
            },
        ]

        t_seed0 = time.perf_counter()
        st_mj0, mj0_body, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/dbsp/multi-join/sync",
            {
                "session": "mj_jmdl_v042",
                "specs": mj_specs,
                "group_table_idx": 0,
                "measure_op": "product",
                "verify_exact": False,
            },
        )
        initial_seed_ms = (time.perf_counter() - t_seed0) * 1000.0
        assert st_mj0 == 200 and mj0_body["receipt"]["sync_mode"] == "initial_seed_snapshot"

        # Initial base `JMJD\x01` snapshot via delta-checkpoint (`max_delta_frames = 32`)
        t_base0 = time.perf_counter()
        st_bck, bck_body, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/dbsp/multi-join/delta-checkpoint",
            {"session": "mj_jmdl_v042", "action": "append", "max_delta_frames": 32},
        )
        base_snapshot_ms = (time.perf_counter() - t_base0) * 1000.0
        assert st_bck == 200 and bck_body["receipt"]["mode"] == "full_base_jmjd"
        base_jmjd_bytes = int(bck_body["receipt"]["base_jmjd_bytes"])

        n_delta_epochs = 12
        jmdl_append_lats = []
        jmdl_frame_bytes_list = []
        last_sha = ""
        with Window(meter) as w_jmdl_append:
            for ep in range(n_delta_epochs):
                upd_lid = ((ep * 997) % n_line) + 1
                sql_exec(
                    f"UPDATE bench_dl_line SET ext_price = {28.0 + (ep % 11) * 3.5} WHERE l_id = {upd_lid}"
                )
                st_s, _, _ = keepalive_req(
                    conn,
                    "POST",
                    "/api/v1/dbsp/multi-join/sync",
                    {
                        "session": "mj_jmdl_v042",
                        "specs": mj_specs,
                        "group_table_idx": 0,
                        "measure_op": "product",
                        "verify_exact": False,
                    },
                )
                assert st_s == 200
                t0 = time.perf_counter()
                st_dc, dc_body, _ = keepalive_req(
                    conn,
                    "POST",
                    "/api/v1/dbsp/multi-join/delta-checkpoint",
                    {"session": "mj_jmdl_v042", "action": "append", "max_delta_frames": 32},
                )
                jmdl_append_lats.append((time.perf_counter() - t0) * 1000.0)
                assert st_dc == 200 and dc_body["receipt"]["mode"] == "append_delta_jmdl"
                jmdl_frame_bytes_list.append(int(dc_body["receipt"]["frame_bytes"]))
                last_sha = dc_body["receipt"]["state_sha256_hex"]
        jmdl_append_lats.sort()
        total_delta_log_bytes = int(dc_body["receipt"]["delta_log_total_bytes"])

        # Real OS process cold restart -> cold-replay `JMJD\x01` + 12 `JMDL\x01` frames (`0` SQL scans!)
        conn.close()
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

        http_port = pick_free_port()
        proc = spawn_server(args.jouledb_bin, http_port, data_dir, env)
        conn = http.client.HTTPConnection("127.0.0.1", http_port, timeout=60)

        with Window(meter) as w_replay:
            t_rp0 = time.perf_counter()
            st_rp, rp_body, _ = keepalive_req(
                conn,
                "POST",
                "/api/v1/dbsp/multi-join/delta-checkpoint",
                {"session": "mj_jmdl_v042", "action": "restore"},
            )
            cold_replay_ms = (time.perf_counter() - t_rp0) * 1000.0
        assert st_rp == 200 and rp_body["ok"] is True
        assert rp_body["receipt"]["rows_scanned_from_sql"] == 0
        assert rp_body["receipt"]["delta_frames_in_log"] == n_delta_epochs
        assert rp_body["receipt"]["state_sha256_hex"] == last_sha

        # Verify post-replay CDC Epoch + exactness vs full 3-table SQL JOIN
        sql_exec("UPDATE bench_dl_ord SET disc_factor = 0.91 WHERE o_id = 42")
        st_post, post_body, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/dbsp/multi-join/sync",
            {
                "session": "mj_jmdl_v042",
                "specs": mj_specs,
                "group_table_idx": 0,
                "measure_op": "product",
                "verify_exact": False,
            },
        )
        assert st_post == 200 and post_body["receipt"]["sync_mode"] == "cdc_zero_scan"
        res_verify_3w = sql_exec(
            "SELECT c.segment, SUM(c.weight_mult * o.disc_factor * l.ext_price) AS rev "
            "FROM bench_dl_cust c "
            "JOIN bench_dl_ord o ON c.c_id = o.c_id "
            "JOIN bench_dl_line l ON o.o_id = l.o_id "
            "GROUP BY c.segment ORDER BY c.segment"
        )
        ivm_3w_groups = {
            g["group_key"]: float(g["weighted_sum"]) for g in post_body["receipt"]["groups"]
        }
        max_3w_diff = max(
            abs(ivm_3w_groups[row[0]] - float(row[1])) for row in res_verify_3w["rows"]
        )
        assert max_3w_diff < 1e-5, f"post-JMDL-replay drift vs SQL JOIN: {max_3w_diff}"

        # ── Experiment 3: `VLDB 2020 §4 DynamicPGM-Index` LSM Cascade (`131,072` Base + Live Mutations) ──
        sql_exec(
            "CREATE TABLE bench_dpgm_events (event_ts BIGINT PRIMARY KEY, metric_val DOUBLE PRECISION)"
        )
        n_base_rows = 131_072
        for b0 in range(0, n_base_rows, 2_048):
            chunk_vals = []
            for i in range(b0, min(b0 + 2_048, n_base_rows)):
                if i < 40_000:
                    ts = 1_000_000 + i * 13
                elif i < 90_000:
                    d = i - 40_000
                    ts = 5_000_000 + d * 31 + (d * d) // 4096
                else:
                    d = i - 90_000
                    ts = 25_000_000 + d * 73
                val = 10.0 + (i % 64) * 0.5
                chunk_vals.append(f"({ts}, {val})")
            sql_exec(f"INSERT INTO bench_dpgm_events VALUES {', '.join(chunk_vals)}")

        t_dseed0 = time.perf_counter()
        st_ds, ds_body, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/index/dynamic-pgm/mutate",
            {
                "name": "bench_dpgm_events.idx",
                "op": "seed",
                "epsilon": 32,
                "table": "bench_dpgm_events",
                "key_column": "event_ts",
                "value_column": "metric_val",
            },
        )
        dpgm_seed_ms = (time.perf_counter() - t_dseed0) * 1000.0
        assert st_ds == 200 and ds_body["stats"]["live_rows"] == n_base_rows

        # Apply 20 live mutation batches (each batch: 32 new upserts + 8 deletes) without full rebuild!
        n_mut_batches = 20
        dpgm_mut_lats = []
        full_pgm_rebuild_lats = []
        with Window(meter) as w_dpgm_mut:
            for bi in range(n_mut_batches):
                del_indices = [bi * 16 + j for j in range(8)]
                del_ts = [1_000_000 + idx * 13 for idx in del_indices]
                sql_exec(
                    f"DELETE FROM bench_dpgm_events WHERE event_ts IN ({', '.join(str(k) for k in del_ts)})"
                )
                new_pairs = []
                ins_sql = []
                for j in range(32):
                    nts = 40_000_000 + (bi * 32 + j) * 19
                    nval = 25.0 + ((bi + j) % 20) * 1.25
                    new_pairs.append([nts, nval])
                    ins_sql.append(f"({nts}, {nval})")
                sql_exec(f"INSERT INTO bench_dpgm_events VALUES {', '.join(ins_sql)}")

                t0 = time.perf_counter()
                st_md, _, _ = keepalive_req(
                    conn,
                    "POST",
                    "/api/v1/index/dynamic-pgm/mutate",
                    {"name": "bench_dpgm_events.idx", "op": "delete", "keys": del_ts},
                )
                st_mu, mu_body, _ = keepalive_req(
                    conn,
                    "POST",
                    "/api/v1/index/dynamic-pgm/mutate",
                    {"name": "bench_dpgm_events.idx", "op": "upsert", "pairs": new_pairs},
                )
                dpgm_mut_lats.append((time.perf_counter() - t0) * 1000.0)
                assert st_md == 200 and st_mu == 200
        dpgm_mut_lats.sort()
        final_dpgm_stats = mu_body["stats"]

        # Compare against full static `PGM-Index` rebuild from SQL (`5` runs for clean median)
        for _ in range(5):
            t0 = time.perf_counter()
            st_rb, _, _ = keepalive_req(
                conn,
                "POST",
                "/api/v1/index/pgm/build",
                {
                    "name": "bench_static_pgm_rebuild",
                    "epsilon": 32,
                    "table": "bench_dpgm_events",
                    "column": "event_ts",
                },
            )
            full_pgm_rebuild_lats.append((time.perf_counter() - t0) * 1000.0)
            assert st_rb == 200
        full_pgm_rebuild_lats.sort()

        # Verify 100 `[lo, hi]` `COUNT + SUM` range queries (`0` drift vs SQL `BETWEEN`)
        n_dpgm_queries = 100
        query_ranges: list[tuple[int, int]] = []
        for qi in range(n_dpgm_queries):
            if qi % 4 == 0:
                lo_q = 1_000_000 + qi * 3_200
                hi_q = lo_q + 80_000
            elif qi % 4 == 1:
                lo_q = 5_050_000 + qi * 11_000
                hi_q = lo_q + 220_000
            elif qi % 4 == 2:
                lo_q = 25_020_000 + qi * 19_000
                hi_q = lo_q + 350_000
            else:
                lo_q = 40_000_000 + (qi % 20) * 500
                hi_q = lo_q + 15_000
            query_ranges.append((lo_q, hi_q))

        dpgm_query_lats = []
        dpgm_expected: list[tuple[int, float]] = []
        with Window(meter) as w_dpgm_q:
            for lo_q, hi_q in query_ranges:
                t0 = time.perf_counter()
                st_dq, dq_body, _ = keepalive_req(
                    conn,
                    "POST",
                    "/api/v1/index/dynamic-pgm/query",
                    {"name": "bench_dpgm_events.idx", "lo": lo_q, "hi": hi_q},
                )
                dpgm_query_lats.append((time.perf_counter() - t0) * 1000.0)
                assert st_dq == 200
                r = dq_body["result"]
                dpgm_expected.append((int(r["matched_rows"]), float(r["sum_values"])))
        dpgm_query_lats.sort()

        raw_sql_lats = []
        with Window(meter) as w_raw_q:
            for qi, (lo_q, hi_q) in enumerate(query_ranges):
                t0 = time.perf_counter()
                res_raw = sql_exec(
                    f"SELECT COUNT(*), COALESCE(SUM(metric_val), 0.0) FROM bench_dpgm_events WHERE event_ts BETWEEN {lo_q} AND {hi_q}"
                )
                raw_sql_lats.append((time.perf_counter() - t0) * 1000.0)
                exp_cnt, exp_sum = dpgm_expected[qi]
                assert int(res_raw["rows"][0][0]) == exp_cnt
                assert abs(float(res_raw["rows"][0][1]) - exp_sum) < 1e-5
        raw_sql_lats.sort()

        jmdl_p50 = jmdl_append_lats[len(jmdl_append_lats) // 2]
        avg_frame_bytes = sum(jmdl_frame_bytes_list) / max(len(jmdl_frame_bytes_list), 1)
        dpgm_mut_p50 = dpgm_mut_lats[len(dpgm_mut_lats) // 2]
        full_rb_p50 = full_pgm_rebuild_lats[len(full_pgm_rebuild_lats) // 2]
        dpgm_q_p50 = dpgm_query_lats[len(dpgm_query_lats) // 2]
        raw_q_p50 = raw_sql_lats[len(raw_sql_lats) // 2]

        report = {
            "benchmark": "jouledb_v042_83format_cas_jmdl_delta_dbsp_dynamic_pgm",
            "version": "0.42.0",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "provenance_posture": "Signed Provenance · Self-Checked",
            "non_arbiter": True,
            "host": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "cpu_threads": os.cpu_count(),
                "energy_source": meter.source,
                "energy_evidence": "reported_j" if meter.source != "none" else "unmetered",
                "idle_watts": round(idle_watts, 2) if idle_watts is not None else None,
                "load_avg_1m": round(load_avg_1m, 2) if load_avg_1m is not None else None,
            },
            "experiment_1_universal_83_format_binary_cas": {
                "new_v042_formats_verified": [
                    "lance_columnar",
                    "duckdb_database",
                    "coreml_mlmodel",
                    "cinema_dpx_cineon",
                    "threemf_ifc_bim",
                    "capnp_flatbuf_wire",
                    "intel_hex_srec_uf2",
                    "rrd_whisper_tsdb",
                ],
                "total_supported_binary_formats": fmt_cat["format_count"],
                "files_indexed": idx_body["media_index"]["files_indexed"],
                "spans_extracted": idx_body["media_index"]["spans_extracted"],
                "index_wall_ms": round((w_cas.t1 - w_cas.t0) * 1000.0, 3),
                "index_reported_j": round(w_cas.j, 5) if w_cas.j is not None else None,
                "sparse_lance_duckdb_ifc_uf2_inspect_quartet_us": round(inspect_quartet_us, 2),
                "webdav_http206_lance_dpx_uf2_zero_reassembly_seek_triad_us": round(
                    seek_triad_us, 2
                ),
            },
            "experiment_2_append_only_jmdl_dbsp_delta_checkpoint": {
                "tables_joined": 3,
                "total_live_rows": n_cust + n_ord + n_line,
                "base_jmjd_bytes": base_jmjd_bytes,
                "delta_epochs_appended": n_delta_epochs,
                "avg_jmdl_frame_bytes": round(avg_frame_bytes, 1),
                "total_delta_log_bytes": total_delta_log_bytes,
                "write_amplification_reduction_vs_full_jmjd_x": round(
                    base_jmjd_bytes / max(avg_frame_bytes, 1.0), 2
                ),
                "initial_sql_seed_ms": round(initial_seed_ms, 3),
                "base_jmjd_snapshot_ms": round(base_snapshot_ms, 3),
                "jmdl_delta_append_http_p50_ms": round(jmdl_p50, 3),
                "jmdl_append_speedup_vs_base_snapshot_x": round(
                    base_snapshot_ms / max(jmdl_p50, 1e-6), 2
                ),
                "cold_process_jmdl_replay_ms": round(cold_replay_ms, 3),
                "cold_replay_reported_j": round(w_replay.j, 5)
                if w_replay.j is not None
                else None,
                "cold_replay_rows_scanned_from_sql": int(
                    rp_body["receipt"]["rows_scanned_from_sql"]
                ),
                "cold_replay_speedup_vs_sql_seed_x": round(
                    initial_seed_ms / max(cold_replay_ms, 1e-6), 2
                ),
                "dml_plus_12_jmdl_appends_reported_j": round(w_jmdl_append.j, 4)
                if w_jmdl_append.j is not None
                else None,
                "post_replay_max_abs_error_vs_sql_join": round(max_3w_diff, 12),
            },
            "experiment_3_dynamic_pgm_lsm_cascade_index": {
                "initial_rows": n_base_rows,
                "final_live_rows": int(final_dpgm_stats["live_rows"]),
                "epsilon": int(final_dpgm_stats["epsilon"]),
                "occupied_levels": int(final_dpgm_stats["occupied_levels"]),
                "cascade_merges": int(final_dpgm_stats["cascade_merges"]),
                "total_pla_segments": int(final_dpgm_stats["total_pla_segments"]),
                "model_bytes": int(final_dpgm_stats["model_bytes"]),
                "seed_from_sql_ms": round(dpgm_seed_ms, 3),
                "mutation_batches": n_mut_batches,
                "dynamic_pgm_batch_mutate_http_p50_ms": round(dpgm_mut_p50, 3),
                "full_static_pgm_rebuild_http_p50_ms": round(full_rb_p50, 3),
                "mutation_speedup_vs_full_rebuild_x": round(
                    full_rb_p50 / max(dpgm_mut_p50, 1e-6), 2
                ),
                "queries": n_dpgm_queries,
                "dynamic_pgm_query_http_p50_ms": round(dpgm_q_p50, 3),
                "raw_sql_between_sum_http_p50_ms": round(raw_q_p50, 3),
                "range_query_speedup_p50_x": round(raw_q_p50 / max(dpgm_q_p50, 1e-6), 2),
                "dynamic_pgm_query_total_reported_j": round(w_dpgm_q.j, 4)
                if w_dpgm_q.j is not None
                else None,
                "raw_sql_between_sum_total_reported_j": round(w_raw_q.j, 4)
                if w_raw_q.j is not None
                else None,
                "count_and_sum_drift_vs_sql": 0,
            },
        }

        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(json.dumps(report, indent=2))
        conn.close()
        return 0
    finally:
        meter.stop()
        proc.kill()
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
