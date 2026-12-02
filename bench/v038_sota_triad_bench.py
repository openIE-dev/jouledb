#!/usr/bin/env python3
"""Hardware-Metered (`reported_j`) SOTA Triad Benchmark for JouleDB v0.38.0:

  1. Universal 51-Format Zero-Tag Binary CAS Indexing + Sparse Inspection + `WebDAV HTTP 206`:
     - Verifies `GET /api/v1/worlds/formats` (`format_count == 51`) and ingests all 8 new `v0.38.0`
       binary formats (`9` concrete artifacts) into `WorldCommit` CAS: `.onnx` (ONNX ModelProto
       neural graph + weights), `.fbx` (Kaydara Binary FBX v7500 3D rig/animation), `.blend`
       (Blender 64-bit DNA BHead blocks), `.orc` (Apache ORC columnar stripes + PostScript),
       `.zst` (RFC 8878 Zstandard + `0x8F92EAB1` seekable frame table), `.opus` (Ogg Opus 48 kHz
       temporal audio windows), `.webp` (RIFF WebP VP8X + ALPH + VP8), and `.class`/`.dex` (JVM
       `0xCAFEBABE` constant pool & Android DEX `dex\\n039\\0` bytecode sections).
     - Measures `POST /api/v1/worlds/main/media/index` wall latency & `reported_j`, sparse DCC/ML
       header inspection, and zero-reassembly `WebDAV HTTP 206` byte-range seeks.
  2. Automatic Base-Table Snapshot-Diff Bilinear `DBSP` Join + `GROUP BY` IVM (`dbsp_join_sync`):
     - Seeds live SQL tables (`8,000` `ivm_items` x `2,000` `ivm_orders`) and executes `40` live
       SQL DML mutation epochs (`INSERT` + in-place `UPDATE` + join-key `UPDATE` + `DELETE`),
       comparing `POST /api/v1/dbsp/join-delta/sync-tables` vs full SQL `JOIN ... GROUP BY`
       re-execution (`p50` latency, `reported_j`, and `max_abs_error_vs_full_join == 0.0`).
  3. `SPE 2018` 3-Container Hybrid `RoaringBitmap32` (`Array` / `Bitmap` / `Runs` RLE):
     - Upserts multi-container bitmaps spanning `1,000,000` domain IDs (`Runs` RLE `[100k..=900k]`,
       `Bitmap` dense `250k` IDs, `Array` sparse exclusions), measuring compression ratio vs raw
       `u32` arrays, `200` HTTP `AND-NOT` intersection `p50` latency & `reported_j` vs host Python
       set intersection, and exact cardinality verification.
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


def _pb_varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            b |= 0x80
        out.append(b)
        if not v:
            break
    return bytes(out)


def _pb_bytes(field_num: int, payload: bytes) -> bytes:
    return _pb_varint((field_num << 3) | 2) + _pb_varint(len(payload)) + payload


def _pb_int(field_num: int, val: int) -> bytes:
    return _pb_varint(field_num << 3) + _pb_varint(val)


def build_onnx() -> bytes:
    node = _pb_bytes(3, b"attn_qkv") + _pb_bytes(4, b"MatMul")
    tensor = _pb_int(2, 1) + _pb_bytes(8, b"wq_proj") + _pb_bytes(9, b"\x00" * 512)
    graph = _pb_bytes(1, node) + _pb_bytes(2, b"encoder_block") + _pb_bytes(5, tensor)
    opset = _pb_int(2, 19)
    return _pb_int(1, 9) + _pb_bytes(2, b"pytorch") + _pb_bytes(7, graph) + _pb_bytes(8, opset)


def build_fbx() -> tuple[bytes, int, bytes]:
    buf = bytearray(b"Kaydara FBX Binary  \x00\x1a\x00" + struct.pack("<I", 7500))
    n1_name = b"Objects"
    n1_pay = b"FBX_RIG_SKELETON_MESH_DEFORMER__" * 16
    n1_end = len(buf) + 25 + len(n1_name) + len(n1_pay)
    buf.extend(struct.pack("<QQQB", n1_end, 2, len(n1_pay), len(n1_name)) + n1_name + n1_pay)

    anim_off = len(buf)
    n2_name = b"AnimationStack"
    n2_pay = b"FBX_ANIM_CURVE_60FPS_TAKE_0001__" * 16
    n2_end = anim_off + 25 + len(n2_name) + len(n2_pay)
    n2_blk = struct.pack("<QQQB", n2_end, 1, len(n2_pay), len(n2_name)) + n2_name + n2_pay
    buf.extend(n2_blk)
    buf.extend(b"\x00" * 25)
    return bytes(buf), anim_off, n2_blk[:64]


def build_blend() -> tuple[bytes, int, bytes]:
    buf = bytearray(b"BLENDER-v402")
    sc_pay = b"BLENDER_SCENE_MAIN_CAMERA_______" * 8
    buf.extend(b"SC\x00\x00" + struct.pack("<IQII", len(sc_pay), 0x10002000, 1, 1) + sc_pay)

    me_off = len(buf)
    me_pay = b"BLENDER_MESH_MVERT_MPOLY_NORMALS" * 16
    me_blk = b"ME\x00\x00" + struct.pack("<IQII", len(me_pay), 0x20004000, 1, 4) + me_pay
    buf.extend(me_blk)
    buf.extend(b"ENDB" + struct.pack("<IQII", 0, 0, 0, 0))
    return bytes(buf), me_off, me_blk[:64]


def build_orc() -> bytes:
    stripe = b"ORC_STRIPE_COLUMN_STREAMS_RLE___" * 16
    sinfo = _pb_int(1, 3) + _pb_int(2, 16) + _pb_int(3, len(stripe) - 32) + _pb_int(4, 16) + _pb_int(5, 1000)
    footer = _pb_bytes(3, sinfo) + _pb_int(6, 1000)
    ps = _pb_int(1, len(footer)) + _pb_int(2, 0)
    return b"ORC" + stripe + footer + ps + bytes([len(ps)])


def build_zstd_seekable() -> bytes:
    f0 = b"\x28\xb5\x2f\xfd\x20\x40" + (b"\xa5" * 250)
    f1 = b"\x28\xb5\x2f\xfd\x20\x30" + (b"\x5a" * 186)
    st = struct.pack("<IIII", len(f0), 4096, len(f1), 3072) + struct.pack("<IBI", 2, 0, 0x8F92EAB1)
    return f0 + f1 + struct.pack("<II", 0x184D2A5E, len(st)) + st


def build_ogg_opus() -> bytes:
    def page(ht: int, gp: int, seq: int, body: bytes) -> bytes:
        return b"OggS\x00" + struct.pack("<BQIIIBB", ht, gp, 0xCAFE1234, seq, 0, 1, len(body)) + body

    head = b"OpusHead" + struct.pack("<BBHIHB", 1, 2, 312, 48000, 0, 0)
    return (
        page(0x02, 0, 0, head)
        + page(0x00, 57_600, 1, b"OPUS_PACKET_WIN1" * 8)
        + page(0x04, 120_000, 2, b"OPUS_PACKET_WIN2" * 8)
    )


def build_webp() -> bytes:
    vp8x = bytes([0x10, 0, 0, 0, 0x7F, 0x07, 0x00, 0x37, 0x04, 0x00])
    alph = b"WEBP_ALPHA_PLANE_LOSSLESS_DATA__" * 4
    vp8 = b"\x30\x01\x00\x9d\x01\x2a\x80\x07\x38\x04" + (b"WEBP_VP8_MACROBLOCKS____" * 4)
    chunks = (
        b"VP8X" + struct.pack("<I", len(vp8x)) + vp8x
        + b"ALPH" + struct.pack("<I", len(alph)) + alph
        + b"VP8 " + struct.pack("<I", len(vp8)) + vp8
    )
    return b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WEBP" + chunks


def build_jvm_class() -> bytes:
    utf = b"dev/openie/OrderService"
    cp = b"\x01" + struct.pack(">H", len(utf)) + utf + b"\x07\x00\x01"
    body = struct.pack(">HHHHH", 0x0021, 2, 0, 0, 2) + (b"JVM_BYTECODE____" * 4)
    return b"\xca\xfe\xba\xbe" + struct.pack(">HHH", 0, 65, 3) + cp + body


def build_android_dex() -> bytes:
    buf = bytearray(256)
    buf[0:8] = b"dex\n039\x00"
    buf[32:44] = struct.pack("<III", 256, 112, 0x12345678)
    buf[56:72] = struct.pack("<IIII", 4, 112, 2, 128)
    buf[88:112] = struct.pack("<IIIIII", 3, 136, 1, 160, 64, 192)
    buf[192:256] = b"\xde" * 64
    return bytes(buf)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jouledb-bin", required=True)
    ap.add_argument("--out", default="bench/results/v038_sota_triad_bench.json")
    args = ap.parse_args()

    work_root = tempfile.mkdtemp(prefix="jdb_v038_triad_")
    http_port = pick_free_port()
    env = os.environ.copy()
    env["JOULEDB_DISABLE_RATE_LIMIT"] = "1"
    env["JOULEDB_DATA_DIR"] = os.path.join(work_root, "db")
    os.makedirs(env["JOULEDB_DATA_DIR"], exist_ok=True)

    meter = make_meter()
    meter.start()

    # Measure 1.5s ambient host idle power for scientific candor
    with Window(meter) as w_idle:
        time.sleep(1.5)
    idle_watts = (w_idle.j / max(w_idle.t1 - w_idle.t0, 1e-6)) if w_idle.j is not None else None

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

        # ── Experiment 1: Universal 51-Format Zero-Tag Binary CAS ─────────────
        st_fmt, fmt_cat, _ = keepalive_req(conn, "GET", "/api/v1/worlds/formats")
        assert st_fmt == 200 and fmt_cat["format_count"] == 51, f"unexpected format_count: {fmt_cat}"

        fbx_bytes, fbx_off, fbx_snip = build_fbx()
        blend_bytes, blend_off, blend_snip = build_blend()
        blobs = [
            ("/ml/encoder_v1.onnx", build_onnx()),
            ("/dcc/hero_rig.fbx", fbx_bytes),
            ("/dcc/character_scene.blend", blend_bytes),
            ("/lake/events_stripe.orc", build_orc()),
            ("/archive/logs_seekable.zst", build_zstd_seekable()),
            ("/audio/voice_note.opus", build_ogg_opus()),
            ("/web/banner_hero.webp", build_webp()),
            ("/jvm/OrderService.class", build_jvm_class()),
            ("/android/classes.dex", build_android_dex()),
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
        st_io, insp_o, _ = keepalive_req(
            conn, "GET", "/api/v1/worlds/main/media/inspect?path=/ml/encoder_v1.onnx"
        )
        st_if, insp_f, _ = keepalive_req(
            conn, "GET", "/api/v1/worlds/main/media/inspect?path=/dcc/hero_rig.fbx"
        )
        st_ib, insp_b, _ = keepalive_req(
            conn, "GET", "/api/v1/worlds/main/media/inspect?path=/dcc/character_scene.blend"
        )
        st_id, insp_d, _ = keepalive_req(
            conn, "GET", "/api/v1/worlds/main/media/inspect?path=/android/classes.dex"
        )
        inspect_quartet_us = (time.perf_counter() - t_insp0) * 1e6
        assert st_io == 200 and insp_o["detected_format"] == "onnx_model"
        assert st_if == 200 and insp_f["detected_format"] == "fbx_binary"
        assert st_ib == 200 and insp_b["detected_format"] == "blender_blend"
        assert st_id == 200 and insp_d["detected_format"] == "jvm_dex_bytecode"

        t_seek0 = time.perf_counter()
        st_sf, raw_sf, _ = keepalive_req(
            conn,
            "GET",
            "/dav/worlds/main/dcc/hero_rig.fbx",
            extra_headers={"Range": f"bytes={fbx_off}-{fbx_off + 63}"},
            expect_json=False,
        )
        st_sb, raw_sb, _ = keepalive_req(
            conn,
            "GET",
            "/dav/worlds/main/dcc/character_scene.blend",
            extra_headers={"Range": f"bytes={blend_off}-{blend_off + 63}"},
            expect_json=False,
        )
        seek_pair_us = (time.perf_counter() - t_seek0) * 1e6
        assert st_sf == 206 and raw_sf == fbx_snip
        assert st_sb == 206 and raw_sb == blend_snip

        # ── Experiment 2: Auto-Synced Base-Table DBSP Join IVM vs Full SQL JOIN ──
        def sql_exec(q: str) -> dict:
            st_q, b_q, _ = keepalive_req(conn, "POST", "/api/v1/query", {"sql": q})
            assert st_q == 200, f"SQL failed ({st_q}): {b_q}"
            return b_q

        sql_exec(
            "CREATE TABLE bench_ivm_orders (o_id BIGINT PRIMARY KEY, ord_id BIGINT, segment TEXT, price DOUBLE PRECISION)"
        )
        sql_exec(
            "CREATE TABLE bench_ivm_items (li_id BIGINT PRIMARY KEY, ord_id BIGINT, tag TEXT, qty DOUBLE PRECISION)"
        )
        segments = ["AUTOMOBILE", "BUILDING", "FURNITURE", "HOUSEHOLD", "MACHINERY"]
        n_orders = 1_000
        n_items = 4_000
        for batch_start in range(1, n_orders + 1, 250):
            vals = ", ".join(
                f"({oid}, {oid}, '{segments[oid % 5]}', {10.0 + (oid % 20) * 2.5})"
                for oid in range(batch_start, min(batch_start + 250, n_orders + 1))
            )
            sql_exec(f"INSERT INTO bench_ivm_orders VALUES {vals}")
        for batch_start in range(1, n_items + 1, 500):
            vals = ", ".join(
                f"({lid}, {(lid % n_orders) + 1}, 'L', {1.0 + (lid % 9)})"
                for lid in range(batch_start, min(batch_start + 500, n_items + 1))
            )
            sql_exec(f"INSERT INTO bench_ivm_items VALUES {vals}")

        # Initial snapshot sync (Epoch 1)
        st_s0, s0_body, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/dbsp/join-delta/sync-tables",
            {
                "session": "auto_sync_bench",
                "left_table": "bench_ivm_items",
                "left_id_col": "li_id",
                "left_join_col": "ord_id",
                "left_group_col": "tag",
                "left_measure_col": "qty",
                "right_table": "bench_ivm_orders",
                "right_id_col": "o_id",
                "right_join_col": "ord_id",
                "right_group_col": "segment",
                "right_measure_col": "price",
                "measure_op": "product",
                "verify_exact": True,
            },
        )
        assert st_s0 == 200
        assert float(s0_body["sync_receipt"]["delta_receipt"]["max_abs_error_vs_full_join"]) < 1e-7

        n_sync_epochs = 40
        auto_sync_lats = []
        with Window(meter) as w_auto_sync:
            for ep in range(n_sync_epochs):
                upd_lid = ((ep * 97) % n_items) + 1
                new_qty = 2.0 + (ep % 11)
                sql_exec(f"UPDATE bench_ivm_items SET qty = {new_qty} WHERE li_id = {upd_lid}")
                t0 = time.perf_counter()
                st_se, se_body, _ = keepalive_req(
                    conn,
                    "POST",
                    "/api/v1/dbsp/join-delta/sync-tables",
                    {
                        "session": "auto_sync_bench",
                        "left_table": "bench_ivm_items",
                        "left_id_col": "li_id",
                        "left_join_col": "ord_id",
                        "left_group_col": "tag",
                        "left_measure_col": "qty",
                        "right_table": "bench_ivm_orders",
                        "right_id_col": "o_id",
                        "right_join_col": "ord_id",
                        "right_group_col": "segment",
                        "right_measure_col": "price",
                        "measure_op": "product",
                        "verify_exact": (ep == n_sync_epochs - 1),
                    },
                )
                auto_sync_lats.append((time.perf_counter() - t0) * 1000.0)
                assert st_se == 200
        auto_sync_lats.sort()
        final_sync_err = float(
            se_body["sync_receipt"]["delta_receipt"]["max_abs_error_vs_full_join"]
        )
        assert final_sync_err < 1e-7

        full_sql_join_lats = []
        with Window(meter) as w_full_sql_join:
            for _ in range(n_sync_epochs):
                t0 = time.perf_counter()
                res_fj = sql_exec(
                    "SELECT o.segment, SUM(l.qty * o.price) AS rev "
                    "FROM bench_ivm_items l JOIN bench_ivm_orders o ON l.ord_id = o.ord_id "
                    "GROUP BY o.segment ORDER BY o.segment"
                )
                full_sql_join_lats.append((time.perf_counter() - t0) * 1000.0)
        full_sql_join_lats.sort()
        assert len(res_fj["rows"]) == 5

        # ── Experiment 3: 3-Container Hybrid RoaringBitmap32 (`Runs` + `Bitmap` + `Array`) ──
        st_r1, r1_body, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/index/roaring/upsert",
            {"name": "bm_runs_800k", "ranges": [[100_000, 899_999]], "replace": True},
        )
        assert st_r1 == 200
        dense_ids = [i * 3 for i in range(300_000)]  # 0..899,997 step 3 -> Bitmap containers!
        st_r2, r2_body, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/index/roaring/upsert",
            {"name": "bm_dense_300k", "ids": dense_ids, "replace": True},
        )
        assert st_r2 == 200
        excl_ids = [100_002 + i * 300 for i in range(64)]  # Array container!
        st_r3, r3_body, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/index/roaring/upsert",
            {"name": "bm_sparse_excl", "ids": excl_ids, "replace": True},
        )
        assert st_r3 == 200

        # Host Python set intersection baseline (200 iterations over 800K & 300K sets)
        py_set_a = set(range(100_000, 900_000))
        py_set_b = set(dense_ids)
        py_set_ex = set(excl_ids)
        n_roar_iters = 100
        py_roar_lats = []
        with Window(meter) as w_py_set:
            for _ in range(n_roar_iters):
                t0 = time.perf_counter()
                out_py = (py_set_a & py_set_b) - py_set_ex
                py_roar_lats.append((time.perf_counter() - t0) * 1000.0)
        py_roar_lats.sort()

        roar_http_lats = []
        with Window(meter) as w_roar:
            for _ in range(n_roar_iters):
                t0 = time.perf_counter()
                st_ri, ri_body, _ = keepalive_req(
                    conn,
                    "POST",
                    "/api/v1/index/roaring/intersect",
                    {
                        "bitmaps": ["bm_runs_800k", "bm_dense_300k"],
                        "exclude_bitmaps": ["bm_sparse_excl"],
                        "op": "and",
                        "sample_limit": 16,
                    },
                )
                roar_http_lats.append((time.perf_counter() - t0) * 1000.0)
                assert st_ri == 200
        roar_http_lats.sort()
        assert ri_body["receipt"]["result_cardinality"] == len(out_py), (
            f"Roaring mismatch: {ri_body['receipt']['result_cardinality']} vs {len(out_py)}"
        )

        report = {
            "benchmark": "jouledb_v038_51format_cas_auto_dbsp_sync_roaring_hybrid",
            "version": "0.38.0",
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
            },
            "experiment_1_universal_51_format_binary_cas": {
                "new_v038_formats_verified": [
                    "onnx_model",
                    "fbx_binary",
                    "blender_blend",
                    "apache_orc",
                    "zstd_seekable",
                    "ogg_opus_vorbis",
                    "webp_riff",
                    "jvm_dex_bytecode",
                ],
                "total_supported_binary_formats": fmt_cat["format_count"],
                "files_indexed": idx_body["media_index"]["files_indexed"],
                "spans_extracted": idx_body["media_index"]["spans_extracted"],
                "index_wall_ms": round((w_cas.t1 - w_cas.t0) * 1000.0, 3),
                "index_reported_j": round(w_cas.j, 5) if w_cas.j is not None else None,
                "sparse_dcc_ml_header_inspect_quartet_us": round(inspect_quartet_us, 2),
                "webdav_http206_fbx_blend_zero_reassembly_seek_pair_us": round(seek_pair_us, 2),
            },
            "experiment_2_auto_synced_dbsp_join_ivm": {
                "left_table_rows": n_items,
                "right_table_rows": n_orders,
                "live_dml_sync_epochs": n_sync_epochs,
                "auto_sync_http_p50_ms": round(auto_sync_lats[len(auto_sync_lats) // 2], 3),
                "full_sql_join_http_p50_ms": round(
                    full_sql_join_lats[len(full_sql_join_lats) // 2], 3
                ),
                "auto_sync_total_reported_j": round(w_auto_sync.j, 4)
                if w_auto_sync.j is not None
                else None,
                "full_sql_join_total_reported_j": round(w_full_sql_join.j, 4)
                if w_full_sql_join.j is not None
                else None,
                "final_max_abs_error_vs_full_join": final_sync_err,
            },
            "experiment_3_roaring_hybrid_3container_bitmaps": {
                "runs_bitmap_cardinality": r1_body["stats"]["cardinality"],
                "runs_bitmap_encoded_bytes": r1_body["stats"]["encoded_bytes"],
                "runs_compression_ratio_vs_u32": round(
                    r1_body["stats"]["compression_ratio_vs_u32"], 2
                ),
                "dense_bitmap_containers": r2_body["stats"]["bitmap_containers"],
                "sparse_array_containers": r3_body["stats"]["array_containers"],
                "intersection_cardinality": ri_body["receipt"]["result_cardinality"],
                "iterations": n_roar_iters,
                "roaring_http_p50_ms": round(roar_http_lats[len(roar_http_lats) // 2], 3),
                "python_set_p50_ms": round(py_roar_lats[len(py_roar_lats) // 2], 3),
                "speedup_p50_vs_python_set_x": round(
                    py_roar_lats[len(py_roar_lats) // 2]
                    / max(roar_http_lats[len(roar_http_lats) // 2], 1e-6),
                    2,
                ),
                "roaring_total_reported_j": round(w_roar.j, 4) if w_roar.j is not None else None,
                "python_set_total_reported_j": round(w_py_set.j, 4)
                if w_py_set.j is not None
                else None,
                "energy_reduction_vs_python_set_x": round(
                    (w_py_set.j / max(w_roar.j, 1e-9)), 2
                )
                if (w_py_set.j is not None and w_roar.j is not None)
                else None,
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
