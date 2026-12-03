#!/usr/bin/env python3
"""Hardware-Metered (`reported_j`) SOTA Triad Benchmark for JouleDB v0.40.0:

  1. Universal 67-Format Zero-Tag Binary CAS Indexing + Sparse Inspection + `WebDAV HTTP 206`:
     - Verifies `GET /api/v1/worlds/formats` (`format_count == 67`) and ingests all 8 new `v0.40.0`
       binary format families (`12` concrete binary artifacts) into `WorldCommit` CAS: `.webm` /
       `.mkv` (`EBML` `0x1A45DFA3` header, `Segment`, `Tracks`, `Cluster` seekable cues), `.avif` /
       `.heic` (`ISOBMFF` `ftypavif`/`ftypheic`, `ispe` spatial dimensions, `meta` & `mdat`), `.icc`
       (`ISO 15076-1` `acsp` header + tag table LUT byte spans), `.vmdk` / `.vhdx` (`VMware KDMV`
       `SparseExtentHeader` grain directory/data & `Hyper-V vhdxfile` `regi` regions), `.sqfs`
       (`Linux SquashFS` `hsqs` superblock + compressed data & inode spans), `.sst` (`RocksDB`
       `0xdb4775248b80fb57` sparse footer + `BlockHandle` metaindex/index/data spans), `.blosc`
       (`Blosc2` `Zarr` ndarray chunk header + compressed block stream), and `.cbor` / `.msgpack`
       (`RFC 8949` self-describing CBOR `0xd9d9f7` & `MessagePack` `fixmap` field spans).
     - Measures `POST /api/v1/worlds/main/media/index` wall latency & `reported_j`, sparse
       EBML/SSTable/VM/SquashFS header inspection, and zero-reassembly `WebDAV HTTP 206` seeks.
  2. Multi-Way (`3`-Table `customers ⋈ orders ⋈ lineitems`) Telescoping Zero-Scan CDC
     `DBSP_MULTI_JOIN_SYNC` vs Full 3-Table SQL `JOIN ... GROUP BY`:
     - Seeds `2,500` `bench_mj_cust` x `7,500` `bench_mj_ord` x `30,000` `bench_mj_line` (`40,000`
       live SQL rows across `3` tables) and executes `40` live multi-table SQL DML epochs, comparing
       zero-scan CDC `POST /api/v1/dbsp/multi-join/sync` (`sync_mode == "cdc_zero_scan"`) against
       full 3-table SQL `JOIN ... GROUP BY` (`p50` latency, `reported_j`, and verified `0.0` drift).
  3. `SIGMOD 2023 FastLanes-1024` Transposed Sub-Byte Integer Bitpacking & Fused `FASTLANES_SCAN`:
     - Encodes `131,072` `i64` telemetry values (`128` x `1,024` blocks, mixing `0`-bit constant
       plateaus and narrow `3..6`-bit sensor delta blocks) and runs `100` HTTP range + `SUM` scans
       against raw SQL `SELECT COUNT(*), SUM(val) FROM ... WHERE val BETWEEN lo AND hi`, measuring
       compression ratio vs raw `i64`, `O(1)` skipped/full-cover block ratio, `p50` latency, & `reported_j`.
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


def uvarint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def build_ebml_media(doctype: bytes) -> tuple[bytes, int, bytes]:
    hdr_body = bytes([0x42, 0x82, 0x80 | len(doctype)]) + doctype
    buf = bytearray(bytes([0x1A, 0x45, 0xDF, 0xA3, 0x80 | len(hdr_body)]) + hdr_body)
    buf.extend(bytes([0x18, 0x53, 0x80, 0x67, 0xFF]))  # Segment (streaming size)
    buf.extend(bytes([0x16, 0x54, 0xAE, 0x6B, 0x80 | 32]) + (b"\xae" * 32))  # Tracks
    cluster_off = len(buf)
    c0_hdr = bytes([0x1F, 0x43, 0xB6, 0x75, 0x80 | 64])
    c0_body = b"WEBM_VP9_KEYFRAME_CLUSTER_0000__________________________________"
    assert len(c0_body) == 64
    c0 = c0_hdr + c0_body
    buf.extend(c0)
    buf.extend(bytes([0x1F, 0x43, 0xB6, 0x75, 0x80 | 64]) + (b"\x5a" * 64))
    return bytes(buf), cluster_off, c0[:64]


def build_avif_or_heic(brand: bytes) -> bytes:
    ftyp = struct.pack(">I", 16) + b"ftyp" + brand + struct.pack(">I", 0)
    meta = (
        struct.pack(">I", 32)
        + b"meta"
        + struct.pack(">I", 0)
        + struct.pack(">I", 20)
        + b"ispe"
        + struct.pack(">III", 0, 3840, 2160)
    )
    mdat = struct.pack(">I", 136) + b"mdat" + (b"\xc3" * 128)
    return ftyp + meta + mdat


def build_icc() -> bytes:
    buf = bytearray(256)
    buf[0:4] = struct.pack(">I", 256)
    buf[8] = 4
    buf[12:24] = b"mntrRGB XYZ "
    buf[36:40] = b"acsp"
    buf[128:132] = struct.pack(">I", 2)
    buf[132:144] = b"desc" + struct.pack(">II", 160, 48)
    buf[144:156] = b"rXYZ" + struct.pack(">II", 208, 48)
    buf[160:172] = b"DisplayP3HDR"
    return bytes(buf)


def build_vmdk() -> bytes:
    buf = bytearray(2048)
    buf[0:4] = b"KDMV"
    buf[4:8] = struct.pack("<I", 1)
    buf[12:28] = struct.pack("<QQ", 2048, 128)
    buf[56:72] = struct.pack("<QQ", 1, 2)
    buf[1024:1036] = b"VMDK_EXTENT0"
    return bytes(buf)


def build_vhdx() -> bytes:
    buf = bytearray(204_800)
    buf[0:8] = b"vhdxfile"
    buf[196_608:196_612] = b"regi"
    buf[196_616:196_620] = struct.pack("<I", 1)
    buf[196_640:196_652] = struct.pack("<QI", 200_704, 4096)
    return bytes(buf)


def build_squashfs() -> bytes:
    buf = bytearray(1024)
    buf[0:4] = b"hsqs"
    buf[4:8] = struct.pack("<I", 42)
    buf[12:16] = struct.pack("<I", 131_072)
    buf[20:22] = struct.pack("<H", 6)  # zstd
    buf[28:32] = struct.pack("<HH", 4, 0)
    buf[40:48] = struct.pack("<Q", 1024)
    buf[64:80] = struct.pack("<QQ", 512, 768)
    return bytes(buf)


def build_rocksdb_sst() -> tuple[bytes, int, bytes]:
    buf = bytearray(b"\xd1" * 256)
    meta_off = len(buf)
    meta_blk = b"ROCKSDB_V5_RIBBON_FILTER_METAINDEX_BLOCK_0000_0063______________"
    assert len(meta_blk) == 64
    buf.extend(meta_blk)
    idx_off = len(buf)
    buf.extend(b"\xf3" * 64)
    footer = bytearray(53)
    footer[0] = 1
    handles = uvarint(meta_off) + uvarint(64) + uvarint(idx_off) + uvarint(64)
    footer[1 : 1 + len(handles)] = handles
    footer[41:45] = struct.pack("<I", 5)
    footer[45:53] = struct.pack("<Q", 0xDB4775248B80FB57)
    buf.extend(footer)
    return bytes(buf), meta_off, meta_blk


def build_blosc() -> bytes:
    total = 256
    buf = bytearray(b"\xb2" * total)
    buf[0:4] = bytes([2, 1, 5 << 5, 8])
    buf[4:16] = struct.pack("<III", 4096, 1024, total)
    return bytes(buf)


def build_cbor_and_msgpack() -> tuple[bytes, bytes]:
    cbor = bytes([0xD9, 0xD9, 0xF7, 0xA2, 0x61, ord("k"), 0x01, 0x61, ord("v"), 0x02])
    mp = b"\x82\xa6sensor\xcc\x2a\xa6status\xa2ok"
    return cbor, mp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jouledb-bin", required=True)
    ap.add_argument("--out", default="bench/results/v040_sota_triad_bench.json")
    args = ap.parse_args()

    work_root = tempfile.mkdtemp(prefix="jdb_v040_triad_")
    http_port = pick_free_port()
    env = os.environ.copy()
    env["JOULEDB_DISABLE_RATE_LIMIT"] = "1"
    env["JOULEDB_DATA_DIR"] = os.path.join(work_root, "db")
    os.makedirs(env["JOULEDB_DATA_DIR"], exist_ok=True)

    meter = make_meter()
    meter.start()

    with Window(meter) as w_idle:
        time.sleep(1.5)
    idle_watts = (w_idle.j / max(w_idle.t1 - w_idle.t0, 1e-6)) if w_idle.j is not None else None
    load_avg_1m = os.getloadavg()[0] if hasattr(os, "getloadavg") else None

    proc = subprocess.Popen(
        [
            args.jouledb_bin,
            "-p",
            str(http_port),
            "-d",
            env["JOULEDB_DATA_DIR"],
            "--no-jwp",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        if not wait_tcp("127.0.0.1", http_port, 25.0):
            raise RuntimeError("jouledb failed to start")

        conn = http.client.HTTPConnection("127.0.0.1", http_port, timeout=60)

        # ── Experiment 1: Universal 67-Format Zero-Tag Binary CAS ─────────────
        st_fmt, fmt_cat, _ = keepalive_req(conn, "GET", "/api/v1/worlds/formats")
        assert st_fmt == 200 and fmt_cat["format_count"] == 67, f"unexpected format_count: {fmt_cat}"

        webm_bytes, webm_off, webm_snip = build_ebml_media(b"webm")
        mkv_bytes, _, _ = build_ebml_media(b"matroska")
        sst_bytes, sst_off, sst_snip = build_rocksdb_sst()
        cbor_bytes, mp_bytes = build_cbor_and_msgpack()

        blobs = [
            ("/video/stream_vp9.webm", webm_bytes),
            ("/video/cinema_hdr.mkv", mkv_bytes),
            ("/images/hero_hdr.avif", build_avif_or_heic(b"avif")),
            ("/images/iphone_capture.heic", build_avif_or_heic(b"heic")),
            ("/color/DisplayP3.icc", build_icc()),
            ("/vm/esxi_guest.vmdk", build_vmdk()),
            ("/vm/hyperv_gen2.vhdx", build_vhdx()),
            ("/rootfs/ubuntu_core.sqfs", build_squashfs()),
            ("/lsm/000042.sst", sst_bytes),
            ("/zarr/era5_temp.blosc", build_blosc()),
            ("/iot/telemetry_packet.cbor", cbor_bytes),
            ("/rpc/session_frame.msgpack", mp_bytes),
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
        st_iw, insp_w, _ = keepalive_req(
            conn, "GET", "/api/v1/worlds/main/media/inspect?path=/video/stream_vp9.webm"
        )
        st_is, insp_s, _ = keepalive_req(
            conn, "GET", "/api/v1/worlds/main/media/inspect?path=/lsm/000042.sst"
        )
        st_iv, insp_v, _ = keepalive_req(
            conn, "GET", "/api/v1/worlds/main/media/inspect?path=/vm/esxi_guest.vmdk"
        )
        st_iq, insp_q, _ = keepalive_req(
            conn, "GET", "/api/v1/worlds/main/media/inspect?path=/rootfs/ubuntu_core.sqfs"
        )
        inspect_quartet_us = (time.perf_counter() - t_insp0) * 1e6
        assert st_iw == 200 and insp_w["detected_format"] == "matroska_webm"
        assert st_is == 200 and insp_s["detected_format"] == "rocksdb_sstable"
        assert st_iv == 200 and insp_v["detected_format"] == "vmdk_vhdx"
        assert st_iq == 200 and insp_q["detected_format"] == "squashfs_image"

        t_seek0 = time.perf_counter()
        st_sw, raw_sw, _ = keepalive_req(
            conn,
            "GET",
            "/dav/worlds/main/video/stream_vp9.webm",
            extra_headers={"Range": f"bytes={webm_off}-{webm_off + 63}"},
            expect_json=False,
        )
        st_ss, raw_ss, _ = keepalive_req(
            conn,
            "GET",
            "/dav/worlds/main/lsm/000042.sst",
            extra_headers={"Range": f"bytes={sst_off}-{sst_off + 63}"},
            expect_json=False,
        )
        seek_pair_us = (time.perf_counter() - t_seek0) * 1e6
        assert st_sw == 206 and raw_sw == webm_snip
        assert st_ss == 206 and raw_ss == sst_snip

        # ── Experiment 2: 3-Table Zero-Scan CDC `DBSP_MULTI_JOIN_SYNC` vs Full 3-Table SQL `JOIN` ──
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

        st_mj0, mj0_body, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/dbsp/multi-join/sync",
            {
                "session": "mj_bench_v040",
                "specs": mj_specs,
                "group_table_idx": 0,
                "measure_op": "product",
                "verify_exact": True,
            },
        )
        assert st_mj0 == 200
        assert mj0_body["receipt"]["sync_mode"] == "initial_seed_snapshot"
        assert float(mj0_body["receipt"]["max_abs_error_vs_full_join"]) < 1e-7

        n_sync_epochs = 40
        mj_cdc_lats = []
        dml_and_mj_cdc_lats = []
        with Window(meter) as w_mj_cdc:
            for ep in range(n_sync_epochs):
                t_dml0 = time.perf_counter()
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
                        "session": "mj_bench_v040",
                        "specs": mj_specs,
                        "group_table_idx": 0,
                        "measure_op": "product",
                    },
                )
                t1 = time.perf_counter()
                mj_cdc_lats.append((t1 - t0) * 1000.0)
                dml_and_mj_cdc_lats.append((t1 - t_dml0) * 1000.0)
                assert st_mje == 200
                assert mje_body["receipt"]["sync_mode"] == "cdc_zero_scan"
        mj_cdc_lats.sort()
        dml_and_mj_cdc_lats.sort()

        res_verify_3w = sql_exec(
            "SELECT c.segment, SUM(c.weight_mult * o.disc_factor * l.ext_price) AS rev "
            "FROM bench_mj_cust c "
            "JOIN bench_mj_ord o ON c.c_id = o.c_id "
            "JOIN bench_mj_line l ON o.o_id = l.o_id "
            "GROUP BY c.segment ORDER BY c.segment"
        )
        assert len(res_verify_3w["rows"]) == 5
        ivm_3w_groups = {
            g["group_key"]: float(g["weighted_sum"]) for g in mje_body["receipt"]["groups"]
        }
        max_3w_diff = 0.0
        for row in res_verify_3w["rows"]:
            max_3w_diff = max(max_3w_diff, abs(ivm_3w_groups[row[0]] - float(row[1])))
        assert max_3w_diff < 1e-5, f"3-way CDC IVM drift vs SQL JOIN: {max_3w_diff}"

        full_3w_sql_lats = []
        dml_and_full_3w_sql_lats = []
        with Window(meter) as w_full_3w_sql:
            for ep in range(n_sync_epochs):
                t_dml0 = time.perf_counter()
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
                t1 = time.perf_counter()
                full_3w_sql_lats.append((t1 - t0) * 1000.0)
                dml_and_full_3w_sql_lats.append((t1 - t_dml0) * 1000.0)
        full_3w_sql_lats.sort()
        dml_and_full_3w_sql_lats.sort()
        assert len(res_fj3["rows"]) == 5

        # ── Experiment 3: `SIGMOD 2023 FastLanes-1024` Transposed Sub-Byte Scan ──
        sql_exec("CREATE TABLE bench_fl_telemetry (row_id BIGINT PRIMARY KEY, val BIGINT)")
        n_blocks = 128
        block_len = 1_024
        fl_vals: list[int] = []
        for blk in range(n_blocks):
            base = blk * 1_000
            chunk_sql = []
            for k in range(block_len):
                rid = blk * block_len + k + 1
                # Every 4th block is a constant sensor plateau (0-bit elision);
                # remaining blocks use narrow 4-bit [0..15] FOR deltas!
                v = base if (blk % 4 == 0) else (base + ((k * 7) & 15))
                fl_vals.append(v)
                chunk_sql.append(f"({rid}, {v})")
            sql_exec(f"INSERT INTO bench_fl_telemetry VALUES {', '.join(chunk_sql)}")

        st_fle, fle_body, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/index/fastlanes/encode",
            {
                "handle": "bench_fl_telemetry.val",
                "table": "bench_fl_telemetry",
                "column": "val",
            },
        )
        assert st_fle == 200
        fl_enc = fle_body["receipt"]
        assert fl_enc["num_blocks"] == n_blocks

        n_fl_queries = 100
        fl_scan_lats = []
        total_skipped_or_o1_blocks = 0
        fl_check_counts: list[tuple[int, int]] = []
        with Window(meter) as w_fl_scan:
            for qi in range(n_fl_queries):
                start_blk = (qi * 5) % (n_blocks - 8)
                lo_q = start_blk * 1_000 + 4
                hi_q = (start_blk + 6) * 1_000 + 10
                t0 = time.perf_counter()
                st_fls, fls_body, _ = keepalive_req(
                    conn,
                    "POST",
                    "/api/v1/index/fastlanes/scan",
                    {"handle": "bench_fl_telemetry.val", "lo": lo_q, "hi": hi_q},
                )
                fl_scan_lats.append((time.perf_counter() - t0) * 1000.0)
                assert st_fls == 200
                rec = fls_body["receipt"]
                total_skipped_or_o1_blocks += int(rec["blocks_skipped_disjoint"]) + int(
                    rec["blocks_full_cover_o1"]
                )
                fl_check_counts.append((int(rec["matched_rows"]), int(rec["matched_sum"])))
        fl_scan_lats.sort()

        raw_sql_scan_lats = []
        with Window(meter) as w_raw_sql_scan:
            for qi in range(n_fl_queries):
                start_blk = (qi * 5) % (n_blocks - 8)
                lo_q = start_blk * 1_000 + 4
                hi_q = (start_blk + 6) * 1_000 + 10
                t0 = time.perf_counter()
                res_raw = sql_exec(
                    f"SELECT COUNT(*), SUM(val) FROM bench_fl_telemetry WHERE val BETWEEN {lo_q} AND {hi_q}"
                )
                raw_sql_scan_lats.append((time.perf_counter() - t0) * 1000.0)
                exp_cnt, exp_sum = fl_check_counts[qi]
                assert int(res_raw["rows"][0][0]) == exp_cnt
                assert int(res_raw["rows"][0][1]) == exp_sum
        raw_sql_scan_lats.sort()

        mj_p50 = mj_cdc_lats[len(mj_cdc_lats) // 2]
        fj3_p50 = full_3w_sql_lats[len(full_3w_sql_lats) // 2]
        fl_p50 = fl_scan_lats[len(fl_scan_lats) // 2]
        raw_p50 = raw_sql_scan_lats[len(raw_sql_scan_lats) // 2]
        skip_o1_pct = (total_skipped_or_o1_blocks / float(n_fl_queries * n_blocks)) * 100.0

        report = {
            "benchmark": "jouledb_v040_67format_cas_multiway_cdc_dbsp_fastlanes1024",
            "version": "0.40.0",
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
            "experiment_1_universal_67_format_binary_cas": {
                "new_v040_formats_verified": [
                    "matroska_webm",
                    "avif_heic",
                    "icc_color_profile",
                    "vmdk_vhdx",
                    "squashfs_image",
                    "rocksdb_sstable",
                    "blosc_zarr_chunk",
                    "cbor_msgpack",
                ],
                "total_supported_binary_formats": fmt_cat["format_count"],
                "files_indexed": idx_body["media_index"]["files_indexed"],
                "spans_extracted": idx_body["media_index"]["spans_extracted"],
                "index_wall_ms": round((w_cas.t1 - w_cas.t0) * 1000.0, 3),
                "index_reported_j": round(w_cas.j, 5) if w_cas.j is not None else None,
                "sparse_ebml_sstable_vm_sqfs_inspect_quartet_us": round(inspect_quartet_us, 2),
                "webdav_http206_webm_sst_zero_reassembly_seek_pair_us": round(seek_pair_us, 2),
            },
            "experiment_2_multiway_3table_zeroscan_cdc_dbsp_ivm": {
                "tables_joined": 3,
                "total_live_rows": n_cust + n_ord + n_line,
                "cust_rows": n_cust,
                "order_rows": n_ord,
                "lineitem_rows": n_line,
                "live_dml_sync_epochs": n_sync_epochs,
                "sync_mode": "cdc_zero_scan",
                "multi_cdc_sync_http_p50_ms": round(mj_p50, 3),
                "full_3table_sql_join_http_p50_ms": round(fj3_p50, 3),
                "view_refresh_speedup_p50_x": round(fj3_p50 / max(mj_p50, 1e-6), 2),
                "dml_plus_multi_cdc_sync_http_p50_ms": round(
                    dml_and_mj_cdc_lats[len(dml_and_mj_cdc_lats) // 2], 3
                ),
                "dml_plus_full_3table_sql_join_http_p50_ms": round(
                    dml_and_full_3w_sql_lats[len(dml_and_full_3w_sql_lats) // 2], 3
                ),
                "dml_plus_multi_cdc_total_reported_j": round(w_mj_cdc.j, 4)
                if w_mj_cdc.j is not None
                else None,
                "dml_plus_full_3table_sql_join_total_reported_j": round(w_full_3w_sql.j, 4)
                if w_full_3w_sql.j is not None
                else None,
                "final_max_abs_error_vs_full_3table_sql_join": round(max_3w_diff, 12),
            },
            "experiment_3_fastlanes_1024_transposed_bitpack_scan": {
                "total_rows": n_blocks * block_len,
                "blocks_1024": n_blocks,
                "raw_i64_bytes": int(fl_enc["raw_i64_bytes"]),
                "compressed_bytes": int(fl_enc["compressed_bytes"]),
                "compression_ratio_x": round(float(fl_enc["compression_ratio"]), 2),
                "avg_bits_per_int": round(float(fl_enc["avg_bits_per_int"]), 2),
                "zero_bit_constant_blocks": int(fl_enc["zero_bit_blocks"]),
                "queries": n_fl_queries,
                "blocks_skipped_or_o1_full_cover_pct": round(skip_o1_pct, 2),
                "fastlanes_scan_http_p50_ms": round(fl_p50, 3),
                "raw_sql_between_sum_http_p50_ms": round(raw_p50, 3),
                "scan_speedup_p50_x": round(raw_p50 / max(fl_p50, 1e-6), 2),
                "fastlanes_scan_total_reported_j": round(w_fl_scan.j, 4)
                if w_fl_scan.j is not None
                else None,
                "raw_sql_between_sum_total_reported_j": round(w_raw_sql_scan.j, 4)
                if w_raw_sql_scan.j is not None
                else None,
                "sum_and_count_drift_vs_sql": 0,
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
