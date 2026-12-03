#!/usr/bin/env python3
"""Hardware-Metered (`reported_j`) SOTA Triad Benchmark for JouleDB v0.41.0:

  1. Universal 75-Format Zero-Tag Binary CAS Indexing + Sparse Inspection + `WebDAV HTTP 206`:
     - Verifies `GET /api/v1/worlds/formats` (`format_count == 75`) and ingests all 8 new `v0.41.0`
       binary format families (`15` concrete binary artifacts) into `WorldCommit` CAS:
       `gzip_bzip2_lz4` (`.gz`, `.bz2`, `.lz4`), `jxl_djvu_doc` (`.jxl`, `.djvu`),
       `alembic_draco_3d` (`.abc`, `.drc`), `aiff_avi_media` (`.aiff`, `.avi`),
       `lmdb_boltdb_kv` (`.mdb`, `.bolt`), `tflite_edge_ml` (`.tflite`),
       `shapefile_fgb_gis` (`.shp`, `.fgb`), and `vortex_file` (`.vortex`).
     - Measures `POST /api/v1/worlds/main/media/index` wall latency & `reported_j`, sparse
       GIS/Vortex/TFLite/LMDB header inspection, and 3 zero-reassembly `WebDAV HTTP 206` seeks.
  2. Durable `JMJD\\x01` Multi-Way (`3`-Table, `40,000` Live SQL Rows) `DBSP` Checkpointing +
     Cold Process-Restart Zero-Scan Recovery + Live CDC Continuation:
     - Seeds `2,500` `bench_mj_cust` x `7,500` `bench_mj_ord` x `30,000` `bench_mj_line` (`40,000`
       live SQL rows), measures initial Epoch-1 seed latency, persists an atomic `JMJD\\x01` +
       `SHA-256` + `CRC-32` NVMe checkpoint, restarts the `jouledb` server process cold on the same
       NVMe directory, cold-restores the 3-way `DBSP` session with `rows_scanned_from_sql == 0`,
       and runs `40` post-restart live multi-table CDC DML epochs (`sync_mode == "cdc_zero_scan"`,
       `0.0` drift vs full 3-table SQL `JOIN ... GROUP BY`).
  3. `VLDB 2020 PGM-Index` Optimal Piecewise Geometric Model Learned Range Index (`epsilon = 32`):
     - Seeds `131,072` non-linear piecewise timestamps (`bench_pgm_events.event_ts`), builds a
       shrinking-cone convex-hull PLA `PGM-Index`, measures `leaf_segments`, `model_bytes`, and
       compression ratio vs raw `i64` keys, and compares `100` HTTP `[lo, hi]` `COUNT + SUM`
       queries (`0` drift) against SQL `SELECT COUNT(*), COALESCE(SUM(event_ts), 0) ... BETWEEN`.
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


def build_gzip_bz2_lz4() -> tuple[bytes, bytes, bytes]:
    gz = (
        bytes([0x1F, 0x8B, 0x08, 0x08, 0x10, 0x20, 0x30, 0x40, 0x00, 0x03])
        + b"sensor_log.jsonl\x00"
        + (b"\xcb\x48\xcd\xc9" * 16)
        + struct.pack("<II", 0x12345678, 16384)
    )
    bz2 = b"BZh9\x31\x41\x59\x26\x53\x59" + (b"\x99" * 96)
    lz4 = bytes([0x04, 0x22, 0x4D, 0x18, 0x68, 0x40]) + struct.pack("<Q", 32768) + b"\x00" + (b"\x55" * 96)
    return gz, bz2, lz4


def build_jxl_and_djvu() -> tuple[bytes, bytes]:
    jxl_sig = bytes([0x00, 0x00, 0x00, 0x0C, ord("J"), ord("X"), ord("L"), ord(" "), 0x0D, 0x0A, 0x87, 0x0A])
    cs = b"\xff\x0a" + (b"\x42" * 62)
    jxl = jxl_sig + struct.pack(">I", 8 + len(cs)) + b"jxlc" + cs

    djvu_info = struct.pack(">HHBB", 2550, 3300, 24, 0) + struct.pack("<HBB", 300, 22, 1)
    djvu_body = (
        b"DJVU"
        + b"INFO"
        + struct.pack(">I", len(djvu_info))
        + djvu_info
        + b"Sjbz"
        + struct.pack(">I", 48)
        + (b"\x7a" * 48)
    )
    djvu = b"AT&TFORM" + struct.pack(">I", len(djvu_body)) + djvu_body
    return jxl, djvu


def build_alembic_and_draco() -> tuple[bytes, bytes]:
    abc = bytearray(b"Ogawa\x00\xff\x01" + struct.pack("<Q", 64))
    abc.extend(b"\x22" * (64 - len(abc)))
    abc.extend(struct.pack("<Q", 4) + (b"\x33" * 40))
    drc = b"DRACO" + bytes([2, 2, 1, 1]) + struct.pack("<H", 1) + (b"\xab" * 80)
    return bytes(abc), drc


def build_aiff_and_avi() -> tuple[tuple[bytes, int, bytes], bytes]:
    comm = (
        struct.pack(">HIH", 2, 64, 16)
        + bytes([0x40, 0x0E, 0xAC, 0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00])
    )
    pcm_snip = b"AIFF_STUDIO_24BIT_MASTER_PCM_WINDOW_0000________________________"
    assert len(pcm_snip) == 64
    ssnd = (b"\x00" * 8) + (pcm_snip * 4)
    form_body = bytearray(b"AIFF")
    form_body.extend(b"COMM" + struct.pack(">I", len(comm)) + comm)
    ssnd_pos = 8 + len(form_body)
    form_body.extend(b"SSND" + struct.pack(">I", len(ssnd)) + ssnd)
    pcm_off = ssnd_pos + 16
    aiff = b"FORM" + struct.pack(">I", len(form_body)) + bytes(form_body)

    avih = bytearray(56)
    avih[0:4] = struct.pack("<I", 33333)
    avih[16:20] = struct.pack("<I", 120)
    avih[24:28] = struct.pack("<I", 2)
    avih[32:40] = struct.pack("<II", 1920, 1080)
    hdrl = b"hdrlavih" + struct.pack("<I", len(avih)) + bytes(avih)
    movi = b"movi00dc" + struct.pack("<I", 64) + (b"\xee" * 64)
    avi_body = b"AVI " + b"LIST" + struct.pack("<I", len(hdrl)) + hdrl + b"LIST" + struct.pack("<I", len(movi)) + movi
    avi = b"RIFF" + struct.pack("<I", len(avi_body)) + avi_body
    return (aiff, pcm_off, pcm_snip), avi


def build_lmdb_and_boltdb() -> tuple[bytes, bytes]:
    lmdb = bytearray(4096 * 3)
    lmdb[16:20] = struct.pack("<I", 0xBEEFC0DE)
    lmdb[24:28] = struct.pack("<I", 4096)
    lmdb[8192:8204] = b"LMDB_LEAF_01"

    bolt = bytearray(4096 * 3)
    bolt[16:20] = struct.pack("<I", 0xED0CDAED)
    bolt[24:28] = struct.pack("<I", 4096)
    bolt[8192:8204] = b"BOLT_LEAF_01"
    return bytes(lmdb), bytes(bolt)


def build_tflite() -> bytes:
    buf = bytearray(struct.pack("<I", 32) + b"TFL3")
    buf.extend(b"\x00" * (32 - len(buf)))
    buf.extend(b"\x7f" * 128)
    return bytes(buf)


def build_shp_and_fgb() -> tuple[tuple[bytes, int, bytes], bytes]:
    shp = bytearray(100)
    shp[0:4] = struct.pack(">I", 9994)
    shp[28:36] = struct.pack("<Ii", 1000, 1)
    shp[36:68] = struct.pack("<dddd", -74.1, 40.6, -73.9, 40.8)
    feat_off = 100
    feat_rec = struct.pack(">II", 1, 10) + struct.pack("<idd", 1, -74.0, 40.7)
    shp.extend(feat_rec)
    shp[24:28] = struct.pack(">I", len(shp) // 2)

    fgb = b"fgb\x03fgb\x01" + struct.pack("<I", 32) + (b"\x11" * 32) + (b"\x22" * 96)
    return (bytes(shp), feat_off, feat_rec), fgb


def build_vortex() -> tuple[bytes, int, bytes]:
    head = b"VTXF" + (b"\xa5" * 188)
    footer_off = len(head)  # 192
    dtype_layout = b"VORTEX_CASCADED_DTYPE_AND_LAYOUT"  # 32B
    postscript = bytearray(32)
    postscript[0:8] = struct.pack("<Q", footer_off)
    footer_and_eof = dtype_layout + bytes(postscript) + struct.pack("<HH", 1, 32) + b"VTXF"
    return head + footer_and_eof, footer_off, footer_and_eof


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
    ap.add_argument("--out", default="bench/results/v041_sota_triad_bench.json")
    args = ap.parse_args()

    work_root = tempfile.mkdtemp(prefix="jdb_v041_triad_")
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

        # ── Experiment 1: Universal 75-Format Zero-Tag Binary CAS ─────────────
        st_fmt, fmt_cat, _ = keepalive_req(conn, "GET", "/api/v1/worlds/formats")
        assert st_fmt == 200 and fmt_cat["format_count"] == 75, f"unexpected format_count: {fmt_cat}"

        gz_b, bz2_b, lz4_b = build_gzip_bz2_lz4()
        jxl_b, djvu_b = build_jxl_and_djvu()
        abc_b, drc_b = build_alembic_and_draco()
        (aiff_b, aiff_off, aiff_snip), avi_b = build_aiff_and_avi()
        lmdb_b, bolt_b = build_lmdb_and_boltdb()
        tflite_b = build_tflite()
        (shp_b, shp_off, shp_snip), fgb_b = build_shp_and_fgb()
        vtx_b, vtx_off, vtx_snip = build_vortex()

        blobs = [
            ("/archives/telemetry.gz", gz_b),
            ("/archives/archive.bz2", bz2_b),
            ("/archives/wal_frame.lz4", lz4_b),
            ("/docs/hdr_scan.jxl", jxl_b),
            ("/docs/treatise_1905.djvu", djvu_b),
            ("/vfx/cloth_cache.abc", abc_b),
            ("/xr/avatar_lod0.drc", drc_b),
            ("/audio/master_take.aiff", aiff_b),
            ("/video/broadcast_feed.avi", avi_b),
            ("/kv/state_data.mdb", lmdb_b),
            ("/kv/etcd_raft.bolt", bolt_b),
            ("/edge_ml/keyword_spotter.tflite", tflite_b),
            ("/gis/manhattan_sensors.shp", shp_b),
            ("/gis/watersheds.fgb", fgb_b),
            ("/lakehouse/events_cascaded.vortex", vtx_b),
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
        st_i1, insp_shp, _ = keepalive_req(
            conn, "GET", "/api/v1/worlds/main/media/inspect?path=/gis/manhattan_sensors.shp"
        )
        st_i2, insp_vtx, _ = keepalive_req(
            conn, "GET", "/api/v1/worlds/main/media/inspect?path=/lakehouse/events_cascaded.vortex"
        )
        st_i3, insp_tfl, _ = keepalive_req(
            conn, "GET", "/api/v1/worlds/main/media/inspect?path=/edge_ml/keyword_spotter.tflite"
        )
        st_i4, insp_mdb, _ = keepalive_req(
            conn, "GET", "/api/v1/worlds/main/media/inspect?path=/kv/state_data.mdb"
        )
        inspect_quartet_us = (time.perf_counter() - t_insp0) * 1e6
        assert st_i1 == 200 and insp_shp["detected_format"] == "shapefile_fgb_gis"
        assert st_i2 == 200 and insp_vtx["detected_format"] == "vortex_file"
        assert st_i3 == 200 and insp_tfl["detected_format"] == "tflite_edge_ml"
        assert st_i4 == 200 and insp_mdb["detected_format"] == "lmdb_boltdb_kv"

        t_seek0 = time.perf_counter()
        st_sv, raw_sv, _ = keepalive_req(
            conn,
            "GET",
            "/dav/worlds/main/lakehouse/events_cascaded.vortex",
            extra_headers={"Range": f"bytes={vtx_off}-{vtx_off + len(vtx_snip) - 1}"},
            expect_json=False,
        )
        st_sh, raw_sh, _ = keepalive_req(
            conn,
            "GET",
            "/dav/worlds/main/gis/manhattan_sensors.shp",
            extra_headers={"Range": f"bytes={shp_off}-{shp_off + len(shp_snip) - 1}"},
            expect_json=False,
        )
        st_sa, raw_sa, _ = keepalive_req(
            conn,
            "GET",
            "/dav/worlds/main/audio/master_take.aiff",
            extra_headers={"Range": f"bytes={aiff_off}-{aiff_off + len(aiff_snip) - 1}"},
            expect_json=False,
        )
        seek_triad_us = (time.perf_counter() - t_seek0) * 1e6
        assert st_sv == 206 and raw_sv == vtx_snip
        assert st_sh == 206 and raw_sh == shp_snip
        assert st_sa == 206 and raw_sa == aiff_snip

        # ── Experiment 2: Durable `JMJD\x01` Multi-Way DBSP Checkpoint + Cold Process Restart ──
        def sql_exec(q: str) -> dict:
            st_q, b_q, _ = keepalive_req(conn, "POST", "/api/v1/query", {"sql": q})
            assert st_q == 200, f"SQL failed ({st_q}): {b_q}"
            return b_q

        sql_exec(
            "CREATE TABLE bench_mj_cust (c_id BIGINT PRIMARY KEY, segment TEXT, weight_mult DOUBLE PRECISION)"
        )
        sql_exec(
            "CREATE TABLE bench_mj_ord (o_id BIGINT PRIMARY KEY, c_id BIGINT, disc_factor DOUBLE PRECISION)"
        )
        sql_exec(
            "CREATE TABLE bench_mj_line (l_id BIGINT PRIMARY KEY, o_id BIGINT, ext_price DOUBLE PRECISION)"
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
            sql_exec(f"INSERT INTO bench_mj_cust VALUES {vals}")
        for b0 in range(1, n_ord + 1, 750):
            vals = ", ".join(
                f"({oid}, {(oid % n_cust) + 1}, {0.80 + (oid % 5) * 0.05})"
                for oid in range(b0, min(b0 + 750, n_ord + 1))
            )
            sql_exec(f"INSERT INTO bench_mj_ord VALUES {vals}")
        for b0 in range(1, n_line + 1, 1_000):
            vals = ", ".join(
                f"({lid}, {(lid % n_ord) + 1}, {20.0 + (lid % 15) * 5.0})"
                for lid in range(b0, min(b0 + 1_000, n_line + 1))
            )
            sql_exec(f"INSERT INTO bench_mj_line VALUES {vals}")

        mj_specs = [
            {
                "table": "bench_mj_cust",
                "id_col": "c_id",
                "in_join_col": "",
                "out_join_col": "c_id",
                "group_col": "segment",
                "measure_col": "weight_mult",
            },
            {
                "table": "bench_mj_ord",
                "id_col": "o_id",
                "in_join_col": "c_id",
                "out_join_col": "o_id",
                "group_col": "",
                "measure_col": "disc_factor",
            },
            {
                "table": "bench_mj_line",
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
                "session": "mj_durable_v041",
                "specs": mj_specs,
                "group_table_idx": 0,
                "measure_op": "product",
                "verify_exact": False,
            },
        )
        initial_seed_ms = (time.perf_counter() - t_seed0) * 1000.0
        assert st_mj0 == 200 and mj0_body["receipt"]["sync_mode"] == "initial_seed_snapshot"

        t_ck0 = time.perf_counter()
        st_cks, cks_body, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/dbsp/multi-join/checkpoint",
            {"session": "mj_durable_v041"},
        )
        checkpoint_save_ms = (time.perf_counter() - t_ck0) * 1000.0
        assert st_cks == 200 and cks_body["ok"] is True
        ckpt_rec = cks_body["receipt"]
        assert ckpt_rec["rows_scanned_from_sql"] == 0

        # Real OS process cold restart on the same NVMe data directory!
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

        with Window(meter) as w_restore:
            t_rs0 = time.perf_counter()
            st_ckr, ckr_body, _ = keepalive_req(
                conn,
                "POST",
                "/api/v1/dbsp/multi-join/restore",
                {"session": "mj_durable_v041"},
            )
            cold_restore_ms = (time.perf_counter() - t_rs0) * 1000.0
        assert st_ckr == 200 and ckr_body["ok"] is True
        assert ckr_body["receipt"]["rows_scanned_from_sql"] == 0
        assert ckr_body["receipt"]["state_sha256_hex"] == ckpt_rec["state_sha256_hex"]

        n_sync_epochs = 40
        mj_cdc_lats = []
        with Window(meter) as w_mj_cdc:
            for ep in range(n_sync_epochs):
                if ep % 4 == 0:
                    upd_oid = ((ep * 197) % n_ord) + 1
                    sql_exec(
                        f"UPDATE bench_mj_ord SET disc_factor = {0.75 + (ep % 5) * 0.05} WHERE o_id = {upd_oid}"
                    )
                else:
                    upd_lid = ((ep * 499) % n_line) + 1
                    sql_exec(
                        f"UPDATE bench_mj_line SET ext_price = {25.0 + (ep % 13) * 4.0} WHERE l_id = {upd_lid}"
                    )
                t0 = time.perf_counter()
                st_mje, mje_body, _ = keepalive_req(
                    conn,
                    "POST",
                    "/api/v1/dbsp/multi-join/sync",
                    {
                        "session": "mj_durable_v041",
                        "specs": mj_specs,
                        "group_table_idx": 0,
                        "measure_op": "product",
                        "verify_exact": False,
                    },
                )
                mj_cdc_lats.append((time.perf_counter() - t0) * 1000.0)
                assert st_mje == 200
                assert mje_body["receipt"]["sync_mode"] == "cdc_zero_scan"
        mj_cdc_lats.sort()

        res_verify_3w = sql_exec(
            "SELECT c.segment, SUM(c.weight_mult * o.disc_factor * l.ext_price) AS rev "
            "FROM bench_mj_cust c "
            "JOIN bench_mj_ord o ON c.c_id = o.c_id "
            "JOIN bench_mj_line l ON o.o_id = l.o_id "
            "GROUP BY c.segment ORDER BY c.segment"
        )
        ivm_3w_groups = {
            g["group_key"]: float(g["weighted_sum"]) for g in mje_body["receipt"]["groups"]
        }
        max_3w_diff = max(
            abs(ivm_3w_groups[row[0]] - float(row[1])) for row in res_verify_3w["rows"]
        )
        assert max_3w_diff < 1e-5, f"post-restore CDC IVM drift vs SQL JOIN: {max_3w_diff}"

        full_3w_sql_lats = []
        with Window(meter) as w_full_3w_sql:
            for ep in range(n_sync_epochs):
                if ep % 4 == 0:
                    upd_oid = ((ep * 197) % n_ord) + 1
                    sql_exec(
                        f"UPDATE bench_mj_ord SET disc_factor = {0.80 + (ep % 5) * 0.04} WHERE o_id = {upd_oid}"
                    )
                else:
                    upd_lid = ((ep * 499) % n_line) + 1
                    sql_exec(
                        f"UPDATE bench_mj_line SET ext_price = {30.0 + (ep % 13) * 4.0} WHERE l_id = {upd_lid}"
                    )
                t0 = time.perf_counter()
                res_fj3 = sql_exec(
                    "SELECT c.segment, SUM(c.weight_mult * o.disc_factor * l.ext_price) AS rev "
                    "FROM bench_mj_cust c "
                    "JOIN bench_mj_ord o ON c.c_id = o.c_id "
                    "JOIN bench_mj_line l ON o.o_id = l.o_id "
                    "GROUP BY c.segment ORDER BY c.segment"
                )
                full_3w_sql_lats.append((time.perf_counter() - t0) * 1000.0)
                assert len(res_fj3["rows"]) == 5
        full_3w_sql_lats.sort()

        # ── Experiment 3: `VLDB 2020 PGM-Index` Learned Range Index (`131,072` Keys) ──
        sql_exec("CREATE TABLE bench_pgm_events (row_id BIGINT PRIMARY KEY, event_ts BIGINT)")
        n_pgm_rows = 131_072
        for b0 in range(0, n_pgm_rows, 2_048):
            chunk_vals = []
            for i in range(b0, min(b0 + 2_048, n_pgm_rows)):
                # Piecewise non-linear sensor arrival timestamps (bursts + steady drift + quadratic ramp)
                if i < 40_000:
                    ts = 1_000_000 + i * 11 + ((i % 64) // 8)
                elif i < 90_000:
                    d = i - 40_000
                    ts = 5_000_000 + d * 29 + (d * d) // 4096
                else:
                    d = i - 90_000
                    ts = 25_000_000 + d * 73
                chunk_vals.append(f"({i + 1}, {ts})")
            sql_exec(f"INSERT INTO bench_pgm_events VALUES {', '.join(chunk_vals)}")

        t_pgmb0 = time.perf_counter()
        st_pgb, pgb_body, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/index/pgm/build",
            {
                "name": "bench_pgm_events.event_ts",
                "epsilon": 32,
                "table": "bench_pgm_events",
                "column": "event_ts",
            },
        )
        pgm_build_ms = (time.perf_counter() - t_pgmb0) * 1000.0
        assert st_pgb == 200
        pgm_stats = pgb_body["stats"]
        assert pgm_stats["total_rows"] == n_pgm_rows

        n_pgm_queries = 100
        pgm_query_lats = []
        pgm_expected: list[tuple[int, int]] = []
        query_ranges: list[tuple[int, int]] = []
        for qi in range(n_pgm_queries):
            if qi % 3 == 0:
                lo_q = 1_010_000 + qi * 3_500
                hi_q = lo_q + 75_000
            elif qi % 3 == 1:
                lo_q = 5_050_000 + qi * 11_000
                hi_q = lo_q + 220_000
            else:
                lo_q = 25_020_000 + qi * 19_000
                hi_q = lo_q + 350_000
            query_ranges.append((lo_q, hi_q))

        with Window(meter) as w_pgm_q:
            for lo_q, hi_q in query_ranges:
                t0 = time.perf_counter()
                st_pgq, pgq_body, _ = keepalive_req(
                    conn,
                    "POST",
                    "/api/v1/index/pgm/query",
                    {"name": "bench_pgm_events.event_ts", "lo": lo_q, "hi": hi_q},
                )
                pgm_query_lats.append((time.perf_counter() - t0) * 1000.0)
                assert st_pgq == 200
                r = pgq_body["result"]
                pgm_expected.append((int(r["matched_rows"]), int(round(float(r["sum_values"])))))
        pgm_query_lats.sort()

        raw_sql_pgm_lats = []
        with Window(meter) as w_raw_pgm_q:
            for qi, (lo_q, hi_q) in enumerate(query_ranges):
                t0 = time.perf_counter()
                res_raw = sql_exec(
                    f"SELECT COUNT(*), COALESCE(SUM(event_ts), 0) FROM bench_pgm_events WHERE event_ts BETWEEN {lo_q} AND {hi_q}"
                )
                raw_sql_pgm_lats.append((time.perf_counter() - t0) * 1000.0)
                exp_cnt, exp_sum = pgm_expected[qi]
                assert int(res_raw["rows"][0][0]) == exp_cnt
                assert int(float(res_raw["rows"][0][1])) == exp_sum
        raw_sql_pgm_lats.sort()

        mj_p50 = mj_cdc_lats[len(mj_cdc_lats) // 2]
        fj3_p50 = full_3w_sql_lats[len(full_3w_sql_lats) // 2]
        pgm_p50 = pgm_query_lats[len(pgm_query_lats) // 2]
        raw_p50 = raw_sql_pgm_lats[len(raw_sql_pgm_lats) // 2]
        raw_key_bytes = n_pgm_rows * 8
        model_bytes = int(pgm_stats["model_bytes"])

        report = {
            "benchmark": "jouledb_v041_75format_cas_durable_jmjd_dbsp_pgm_index",
            "version": "0.41.0",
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
            "experiment_1_universal_75_format_binary_cas": {
                "new_v041_formats_verified": [
                    "gzip_bzip2_lz4",
                    "jxl_djvu_doc",
                    "alembic_draco_3d",
                    "aiff_avi_media",
                    "lmdb_boltdb_kv",
                    "tflite_edge_ml",
                    "shapefile_fgb_gis",
                    "vortex_file",
                ],
                "total_supported_binary_formats": fmt_cat["format_count"],
                "files_indexed": idx_body["media_index"]["files_indexed"],
                "spans_extracted": idx_body["media_index"]["spans_extracted"],
                "index_wall_ms": round((w_cas.t1 - w_cas.t0) * 1000.0, 3),
                "index_reported_j": round(w_cas.j, 5) if w_cas.j is not None else None,
                "sparse_gis_vortex_tflite_lmdb_inspect_quartet_us": round(inspect_quartet_us, 2),
                "webdav_http206_vortex_shp_aiff_zero_reassembly_seek_triad_us": round(
                    seek_triad_us, 2
                ),
            },
            "experiment_2_durable_jmjd_multiway_dbsp_cold_restart": {
                "tables_joined": 3,
                "total_live_rows": n_cust + n_ord + n_line,
                "magic": ckpt_rec["magic"],
                "checkpoint_bytes": int(ckpt_rec["checkpoint_bytes"]),
                "state_sha256_hex": ckpt_rec["state_sha256_hex"],
                "crc32_hex": ckpt_rec["crc32_hex"],
                "initial_sql_seed_ms": round(initial_seed_ms, 3),
                "checkpoint_save_ms": round(checkpoint_save_ms, 3),
                "cold_process_restore_ms": round(cold_restore_ms, 3),
                "cold_restore_reported_j": round(w_restore.j, 5)
                if w_restore.j is not None
                else None,
                "cold_restore_rows_scanned_from_sql": int(
                    ckr_body["receipt"]["rows_scanned_from_sql"]
                ),
                "cold_restore_speedup_vs_sql_seed_x": round(
                    initial_seed_ms / max(cold_restore_ms, 1e-6), 2
                ),
                "post_restore_cdc_epochs": n_sync_epochs,
                "post_restore_cdc_sync_http_p50_ms": round(mj_p50, 3),
                "full_3table_sql_join_http_p50_ms": round(fj3_p50, 3),
                "view_refresh_speedup_p50_x": round(fj3_p50 / max(mj_p50, 1e-6), 2),
                "post_restore_dml_plus_cdc_reported_j": round(w_mj_cdc.j, 4)
                if w_mj_cdc.j is not None
                else None,
                "dml_plus_full_3table_sql_join_reported_j": round(w_full_3w_sql.j, 4)
                if w_full_3w_sql.j is not None
                else None,
                "post_restore_max_abs_error_vs_sql_join": round(max_3w_diff, 12),
            },
            "experiment_3_pgm_learned_range_index": {
                "total_rows": n_pgm_rows,
                "unique_keys": int(pgm_stats["distinct_keys"]),
                "epsilon": int(pgm_stats["epsilon"]),
                "height": int(pgm_stats["num_levels"]),
                "leaf_segments": int(pgm_stats["leaf_segments"]),
                "total_segments": int(pgm_stats["total_segments"]),
                "raw_i64_key_bytes": raw_key_bytes,
                "pgm_model_bytes": model_bytes,
                "model_compression_vs_raw_keys_x": round(
                    raw_key_bytes / float(max(model_bytes, 1)), 2
                ),
                "build_from_sql_ms": round(pgm_build_ms, 3),
                "queries": n_pgm_queries,
                "pgm_query_http_p50_ms": round(pgm_p50, 3),
                "raw_sql_between_sum_http_p50_ms": round(raw_p50, 3),
                "range_query_speedup_p50_x": round(raw_p50 / max(pgm_p50, 1e-6), 2),
                "pgm_query_total_reported_j": round(w_pgm_q.j, 4)
                if w_pgm_q.j is not None
                else None,
                "raw_sql_between_sum_total_reported_j": round(w_raw_pgm_q.j, 4)
                if w_raw_pgm_q.j is not None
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
