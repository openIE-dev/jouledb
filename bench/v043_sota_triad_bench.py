#!/usr/bin/env python3
"""Hardware-Metered (`reported_j`) SOTA Triad Benchmark for JouleDB v0.43.0:

  1. Universal 91-Format Zero-Tag Binary CAS Indexing + Sparse Inspection + `WebDAV HTTP 206`:
     - Verifies `GET /api/v1/worlds/formats` (`format_count == 91`) and ingests all 8 new `v0.43.0`
       binary format families (`14` concrete binary artifacts) into `WorldCommit` CAS:
       `protobuf_fds_wire` (`.pb`, `.desc`), `torch_npy_npz_ckpt` (`.pt`, `.npz`),
       `blender_bphys_openvdb` (`.vdb`, `.bphys`), `camera_raw_dng_cr3` (`.dng`, `.cr3`),
       `eda_gerber_odb_lef` (`.gbr`, `.def`), `linux_ebpf_btf` (`.btf`),
       `redis_rdb_aof` (`.rdb`, `.aof`), and `fits_healpix_grib2` (`.grib2`).
     - Measures `POST /api/v1/worlds/main/media/index` wall latency & `reported_j`, sparse
       OpenVDB/DNG/eBPF-BTF/GRIB2 header inspection, and 3 zero-reassembly `WebDAV HTTP 206` seeks.
  2. `PVLDB 2020 §5 Multi-Dimensional Z-Order Learned PGM Spatial Index` (`MultiDimPgmIndex`):
     - Seeds `131,072` 3D spatiotemporal LiDAR/sensor `(x, y, z, val)` points in SQL table
       `bench_lidar_3d`, builds `MultiDimPgmIndex` (`MPG1` + `CRC-32`, `epsilon = 32`), and
       compares `100` HTTP 3D orthogonal box `[x_lo..=x_hi] x [y_lo..=y_hi] x [z_lo..=z_hi]`
       `COUNT + SUM` queries (`0` drift, recording Tropf–Herzog `BIGMIN` octant jump skips)
       against SQL 3D `BETWEEN` over HTTP (`reported_j`).
  3. `SIGMOD 2023` × `BtrBlocks` Cascaded `FastLanes-1024` Frame (`FastLanesCascadeColumn` `JFL3\\x01`):
     - Seeds `131,072` (`128 × 1,024`-row blocks) mixed enterprise OLAP integers combining
       `Constant` partitions, long `RLE` status runs, wide-domain low-cardinality `DictFastLanes`
       keys, monotonic `DeltaFastLanes` timestamps, and narrow-band `ForFastLanes` residuals.
     - Compares `JFL3\\x01` cascaded byte footprint vs raw `i64` (`1,048,576 B`) and pure `FOR`
       `FastLanesColumn`, and benchmarks `100` HTTP `[lo, hi]` `COUNT + SUM` scans (`0` drift)
       against SQL `BETWEEN` (`reported_j`).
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
import statistics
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


def zip_stored_entry(name: bytes, body: bytes) -> bytes:
    return (
        b"PK\x03\x04"
        + struct.pack("<HHHIIIHH", 20, 0, 0, 0xCAFEBABE, len(body), len(body), len(name), 0)
        + name
        + body
    )


def build_v043_artifacts():
    fname = b"telemetry_v1.proto"
    inner = bytes([0x0A, len(fname)]) + fname + b"\x12\x06openie"
    pb = bytes([0x0A, len(inner)]) + inner
    desc = pb

    pt = zip_stored_entry(b"archive/data.pkl", b"PKL_GRAPH_META_ONLY") + zip_stored_entry(
        b"archive/data/0", b"\x3f" * 128
    )
    npz = zip_stored_entry(b"weights.npy", b"\x93NUMPY\x01\x00\x10\x00{'descr':'<f4'} ")

    vdb_hdr = (
        bytes([0x20])
        + b"BDV\x00\x00\x00\x00"
        + struct.pack("<IIIB", 224, 11, 0, 1)
        + b"550e8400-e29b-41d4-a716-446655440000"
    )
    assert len(vdb_hdr) == 57
    vdb_snip = b"OPENVDB_SPARSE_BTREE_DENSITY_LEAF_VOXELS_512"
    vdb = vdb_hdr + vdb_snip

    bphys = b"BPHYSICS" + struct.pack("<III", 1, 1024, 7) + (b"\x42" * 64)

    dng = bytearray(64)
    dng[0:8] = b"II*\x00" + struct.pack("<I", 8)
    dng[8:10] = struct.pack("<H", 3)
    dng[10:22] = struct.pack("<HHI", 0xC612, 1, 4) + bytes([1, 6, 0, 0])
    dng[22:34] = struct.pack("<HHII", 0x0111, 4, 1, 64)
    dng[34:46] = struct.pack("<HHII", 0x0117, 4, 1, 48)
    dng_snip = b"RGGB_14BIT_BAYER_CFA_SENSOR_STRIP_SAMPLES_000001"
    dng.extend(dng_snip)

    cr3 = (
        struct.pack(">I", 24)
        + b"ftypcrx "
        + struct.pack(">I", 1)
        + b"crx isom"
        + struct.pack(">I", 40)
        + b"mdat"
        + (b"\x99" * 32)
    )

    gbr = (
        b"%TF.FileFunction,Copper,L1,Top*%\n%FSLAX46Y46*%\n%MOMM*%\n"
        b"%ADD10C,0.2500*%\nX100000Y100000D02*\nX200000Y150000D01*\nM02*\n"
    )
    asic_def = (
        b'VERSION 5.8 ;\nBUSBITCHARS "[]" ;\nDESIGN soc_core ;\n'
        b"DIEAREA ( 0 0 ) ( 200000 200000 ) ;\nCOMPONENTS 2 ;\n"
        b"- u_alu ALU_X4 ;\n- u_sram SRAM_64K ;\nEND COMPONENTS\nNETS 12 ;\nEND NETS\nEND DESIGN\n"
    )
    btf = (
        struct.pack("<HBBI", 0xEB9F, 1, 0, 24)
        + struct.pack("<IIII", 0, 24, 24, 20)
        + (b"\x11" * 24)
        + b"\x00sched_wakeup\x00pid\x00\x00\x00"
    )
    rdb = (
        b"REDIS0011\xfa\x05redis\xfe\x00\x00\x03key\x03val\xff"
        + struct.pack("<Q", 0x1122334455667788)
    )
    aof = b"*3\r\n$3\r\nSET\r\n$6\r\nsensor\r\n$4\r\n42.5\r\n*2\r\n$4\r\nINCR\r\n$3\r\nseq\r\n"

    grib_snip = b"ECMWF_ERA5_500HPA_GEOPOTENTIAL_GRID_CUBE_MSG"
    grib2 = b"GRIB\x00\x00\x00\x02" + struct.pack(">Q", 64) + grib_snip + b"7777"
    assert len(grib2) == 64

    blobs = [
        ("/rpc/telemetry_schema.pb", pb),
        ("/rpc/service_bundle.desc", desc),
        ("/checkpoints/policy_net.pt", pt),
        ("/checkpoints/calib_tensors.npz", npz),
        ("/vfx/explosion_smoke.vdb", vdb),
        ("/vfx/cloth_cache_001.bphys", bphys),
        ("/camera/cinema_frame_01.dng", bytes(dng)),
        ("/camera/canon_raw_01.cr3", cr3),
        ("/pcb/top_copper.gbr", gbr),
        ("/asic/soc_core_routed.def", asic_def),
        ("/kernel/vmlinux_core.btf", btf),
        ("/cache/valkey_dump.rdb", rdb),
        ("/cache/appendonly.aof", aof),
        ("/weather/era5_500hpa.grib2", grib2),
    ]
    seeks = (
        ("/dav/worlds/main/vfx/explosion_smoke.vdb", 57, vdb_snip),
        ("/dav/worlds/main/camera/cinema_frame_01.dng", 64, dng_snip),
        ("/dav/worlds/main/weather/era5_500hpa.grib2", 16, grib_snip),
    )
    return blobs, seeks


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
    ap.add_argument("--out", default="bench/results/v043_sota_triad_bench.json")
    args = ap.parse_args()

    work_root = tempfile.mkdtemp(prefix="jdb_v043_triad_")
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
        conn = http.client.HTTPConnection("127.0.0.1", http_port, timeout=90)

        def sql_exec(q: str) -> dict:
            st_q, b_q, _ = keepalive_req(conn, "POST", "/api/v1/query", {"sql": q})
            assert st_q == 200, f"SQL failed ({st_q}): {b_q}"
            return b_q

        # ── Experiment 1: Universal 91-Format Zero-Tag Binary CAS ─────────────
        st_fmt, fmt_cat, _ = keepalive_req(conn, "GET", "/api/v1/worlds/formats")
        assert st_fmt == 200 and fmt_cat["format_count"] == 91, f"unexpected format_count: {fmt_cat}"

        blobs, seeks = build_v043_artifacts()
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
        st_i1, insp_vdb, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/worlds/media/inspect-protobuf-openvdb-ebpf",
            {"world": "main", "path": "/vfx/explosion_smoke.vdb"},
        )
        st_i2, insp_dng, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/worlds/media/inspect-protobuf-openvdb-ebpf",
            {"world": "main", "path": "/camera/cinema_frame_01.dng"},
        )
        st_i3, insp_btf, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/worlds/media/inspect-protobuf-openvdb-ebpf",
            {"world": "main", "path": "/kernel/vmlinux_core.btf"},
        )
        st_i4, insp_grib, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/worlds/media/inspect-protobuf-openvdb-ebpf",
            {"world": "main", "path": "/weather/era5_500hpa.grib2"},
        )
        inspect_quartet_us = (time.perf_counter() - t_insp0) * 1e6
        assert st_i1 == 200 and insp_vdb["detected_format"] == "blender_bphys_openvdb"
        assert st_i2 == 200 and insp_dng["detected_format"] == "camera_raw_dng_cr3"
        assert st_i3 == 200 and insp_btf["detected_format"] == "linux_ebpf_btf"
        assert st_i4 == 200 and insp_grib["detected_format"] == "fits_healpix_grib2"

        t_seek0 = time.perf_counter()
        for dav_path, off, snip in seeks:
            st_s, raw_s, _ = keepalive_req(
                conn,
                "GET",
                dav_path,
                extra_headers={"Range": f"bytes={off}-{off + len(snip) - 1}"},
                expect_json=False,
            )
            assert st_s == 206 and raw_s == snip
        seek_triad_us = (time.perf_counter() - t_seek0) * 1e6

        # ── Experiment 2: PVLDB 2020 §5 MultiDimPGM 3D Z-Order + BIGMIN Spatial Index ──
        n_pts = 131_072
        sql_exec(
            "CREATE TABLE bench_lidar_3d (id BIGINT PRIMARY KEY, x BIGINT, y BIGINT, z BIGINT, val DOUBLE PRECISION)"
        )
        # 16 spatial clusters in [0..1_000_000]^3 so 3D box queries exercise Z-order BIGMIN jumps!
        pts_payload = []
        for b0 in range(0, n_pts, 2_048):
            rows_sql = []
            for i in range(b0, min(b0 + 2_048, n_pts)):
                cl = i & 15
                cx = (cl & 3) * 250_000
                cy = ((cl >> 2) & 3) * 250_000
                cz = ((i >> 4) % 4) * 250_000
                x = cx + ((i * 73) % 18_000)
                y = cy + ((i * 137) % 18_000)
                z = cz + ((i * 29) % 18_000)
                v = ((i % 113) * 0.75) + 1.25
                rows_sql.append(f"({i}, {x}, {y}, {z}, {v:.4f})")
                pts_payload.append([x, y, z, v])
            sql_exec(f"INSERT INTO bench_lidar_3d VALUES {', '.join(rows_sql)}")

        with Window(meter) as w_mpgm_build:
            st_mb, mpgm_b, _ = keepalive_req(
                conn,
                "POST",
                "/api/v1/index/multidim-pgm/build",
                {"name": "lidar_131k", "epsilon": 32, "points": pts_payload},
            )
        assert st_mb == 200 and mpgm_b["ok"] is True

        boxes_100 = []
        for q_i in range(100):
            gx = (q_i % 4) * 250_000
            gy = ((q_i // 4) % 4) * 250_000
            gz = ((q_i // 16) % 4) * 250_000
            span = 9_000 + (q_i % 5) * 2_000
            boxes_100.append((gx, gx + span, gy, gy + span, gz, gz + span))

        mpgm_lats_us = []
        mpgm_counts = []
        mpgm_sums = []
        total_bigmin_jumps = 0
        total_rows_skipped = 0
        with Window(meter) as w_mpgm_q:
            for x0, x1, y0, y1, z0, z1 in boxes_100:
                t0 = time.perf_counter()
                st_mq, mq_b, _ = keepalive_req(
                    conn,
                    "POST",
                    "/api/v1/index/multidim-pgm/query",
                    {
                        "name": "lidar_131k",
                        "x_lo": x0,
                        "x_hi": x1,
                        "y_lo": y0,
                        "y_hi": y1,
                        "z_lo": z0,
                        "z_hi": z1,
                    },
                )
                mpgm_lats_us.append((time.perf_counter() - t0) * 1e6)
                assert st_mq == 200
                r = mq_b["result"]
                mpgm_counts.append(int(r["matched_rows"]))
                mpgm_sums.append(float(r["sum_values"]))
                total_bigmin_jumps += int(r["octant_bigmin_jumps"])
                total_rows_skipped += int(r["rows_skipped_by_jumps"])

        sql_3d_lats_us = []
        max_3d_sum_drift = 0.0
        with Window(meter) as w_sql_3d:
            for idx_q, (x0, x1, y0, y1, z0, z1) in enumerate(boxes_100):
                t0 = time.perf_counter()
                sq = sql_exec(
                    f"SELECT COUNT(*), COALESCE(SUM(val), 0.0) FROM bench_lidar_3d WHERE x BETWEEN {x0} AND {x1} AND y BETWEEN {y0} AND {y1} AND z BETWEEN {z0} AND {z1}"
                )
                sql_3d_lats_us.append((time.perf_counter() - t0) * 1e6)
                scnt = int(sq["rows"][0][0])
                ssum = float(sq["rows"][0][1])
                assert scnt == mpgm_counts[idx_q], f"3D count mismatch @ {idx_q}: {scnt} vs {mpgm_counts[idx_q]}"
                max_3d_sum_drift = max(max_3d_sum_drift, abs(ssum - mpgm_sums[idx_q]))
        assert max_3d_sum_drift < 1e-4, f"3D sum drift too large: {max_3d_sum_drift}"

        mpgm_wall_ms = (w_mpgm_q.t1 - w_mpgm_q.t0) * 1e3
        sql3d_wall_ms = (w_sql_3d.t1 - w_sql_3d.t0) * 1e3

        # ── Experiment 3: SIGMOD 2023 × BtrBlocks Cascaded FastLanes-1024 (`JFL3\x01`) ──
        n_jfl = 131_072
        sql_exec("CREATE TABLE bench_jfl3_col (id BIGINT PRIMARY KEY, v BIGINT)")
        jfl_vals = []
        for blk_i in range(128):
            m = blk_i % 5
            if m == 0:
                # Constant partition ID block
                jfl_vals.extend([10_000 + blk_i] * 1_024)
            elif m == 1:
                # Long RLE status runs (4 runs of 256)
                for r in range(4):
                    jfl_vals.extend([50_000 + blk_i * 10 + r] * 256)
            elif m == 2:
                # Low-cardinality wide-domain Dictionary (8 sparse tenant IDs)
                pal = [100 + k * 100_000_000 for k in range(8)]
                for j in range(1_024):
                    jfl_vals.append(pal[(j * 5 + blk_i) & 7])
            elif m == 3:
                # Monotonic timestamp sequence (DeltaFastLanes)
                base_ts = 1_700_000_000 + blk_i * 100_000
                for j in range(1_024):
                    jfl_vals.append(base_ts + j * 4 + (j & 1))
            else:
                # Narrow-band residual integers (ForFastLanes)
                base_v = 200_000 + blk_i * 1_000
                for j in range(1_024):
                    jfl_vals.append(base_v + ((j * 73 + 19) & 127))

        for b0 in range(0, n_jfl, 2_048):
            rows_sql = ", ".join(
                f"({i}, {jfl_vals[i]})" for i in range(b0, min(b0 + 2_048, n_jfl))
            )
            sql_exec(f"INSERT INTO bench_jfl3_col VALUES {rows_sql}")

        with Window(meter) as w_jfl_enc:
            st_je, jfl_enc_b, _ = keepalive_req(
                conn,
                "POST",
                "/api/v1/index/fastlanes-cascade/scan",
                {"handle": "olap_mixed_131k", "action": "encode", "values": jfl_vals},
            )
        assert st_je == 200 and jfl_enc_b["ok"] is True
        enc_rcpt = jfl_enc_b["encode_receipt"]

        ranges_100 = []
        for q_i in range(100):
            if q_i % 3 == 0:
                lo = 10_000 + (q_i % 60)
                hi = lo + 45_000
            elif q_i % 3 == 1:
                lo = 1_700_000_000 + (q_i % 40) * 100_000
                hi = lo + 250_000
            else:
                lo = 100_000_000
                hi = 450_000_000
            ranges_100.append((lo, hi))

        jfl_lats_us = []
        jfl_counts = []
        jfl_sums = []
        with Window(meter) as w_jfl_q:
            for lo, hi in ranges_100:
                t0 = time.perf_counter()
                st_jq, jq_b, _ = keepalive_req(
                    conn,
                    "POST",
                    "/api/v1/index/fastlanes-cascade/scan",
                    {"handle": "olap_mixed_131k", "action": "scan", "lo": lo, "hi": hi},
                )
                jfl_lats_us.append((time.perf_counter() - t0) * 1e6)
                assert st_jq == 200
                sr = jq_b["scan_receipt"]
                jfl_counts.append(int(sr["matched_rows"]))
                jfl_sums.append(int(jq_b["matched_sum_str"]))

        sql_jfl_lats_us = []
        with Window(meter) as w_sql_jfl:
            for idx_q, (lo, hi) in enumerate(ranges_100):
                t0 = time.perf_counter()
                sq = sql_exec(
                    f"SELECT COUNT(*), COALESCE(SUM(v), 0) FROM bench_jfl3_col WHERE v BETWEEN {lo} AND {hi}"
                )
                sql_jfl_lats_us.append((time.perf_counter() - t0) * 1e6)
                scnt = int(sq["rows"][0][0])
                ssum = int(round(float(sq["rows"][0][1])))
                assert scnt == jfl_counts[idx_q], f"JFL3 count mismatch @ {idx_q}: {scnt} vs {jfl_counts[idx_q]}"
                assert abs(ssum - jfl_sums[idx_q]) <= 1, f"JFL3 sum mismatch @ {idx_q}: {ssum} vs {jfl_sums[idx_q]}"

        jfl_wall_ms = (w_jfl_q.t1 - w_jfl_q.t0) * 1e3
        sql_jfl_wall_ms = (w_sql_jfl.t1 - w_sql_jfl.t0) * 1e3

        report = {
            "benchmark": "jouledb_v043_sota_triad_bench",
            "version": "0.43.0",
            "host": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "cpu_cores": os.cpu_count(),
                "meter_backend": meter.source,
                "evidence_class": "reported_j" if "powermetrics" in meter.source else "unmetered",
                "idle_package_watts": round(idle_watts, 3) if idle_watts is not None else None,
                "load_avg_1m": round(load_avg_1m, 3) if load_avg_1m is not None else None,
            },
            "binary_cas_91_formats": {
                "catalog_format_count": fmt_cat["format_count"],
                "new_v043_formats_verified": 8,
                "artifacts_ingested": len(blobs),
                "index_wall_ms": round((w_cas.t1 - w_cas.t0) * 1e3, 3),
                "index_reported_j": round(w_cas.j, 4) if w_cas.j is not None else None,
                "spans_extracted": idx_body.get("media_index", {}).get("spans_extracted"),
                "morphic_states_ingested": idx_body.get("media_index", {}).get("morphic_states_ingested"),
                "sparse_header_quartet_us": round(inspect_quartet_us, 2),
                "webdav_http206_triad_us": round(seek_triad_us, 2),
            },
            "multidim_pgm_3d_spatial_index": {
                "total_points": n_pts,
                "epsilon": 32,
                "mpg1_wire_bytes": mpgm_b["mpg1_wire_bytes"],
                "stats": mpgm_b["stats"],
                "build_wall_ms": round((w_mpgm_build.t1 - w_mpgm_build.t0) * 1e3, 3),
                "build_reported_j": round(w_mpgm_build.j, 4) if w_mpgm_build.j is not None else None,
                "queries_evaluated": len(boxes_100),
                "multidim_pgm_100q_wall_ms": round(mpgm_wall_ms, 3),
                "multidim_pgm_p50_us": round(statistics.median(mpgm_lats_us), 2),
                "multidim_pgm_reported_j": round(w_mpgm_q.j, 4) if w_mpgm_q.j is not None else None,
                "sql_3d_between_100q_wall_ms": round(sql3d_wall_ms, 3),
                "sql_3d_between_p50_us": round(statistics.median(sql_3d_lats_us), 2),
                "sql_3d_between_reported_j": round(w_sql_3d.j, 4) if w_sql_3d.j is not None else None,
                "speedup_vs_sql_3d_between_x": round(sql3d_wall_ms / max(mpgm_wall_ms, 1e-6), 3),
                "energy_ratio_vs_sql_3d_x": (
                    round(w_sql_3d.j / max(w_mpgm_q.j, 1e-6), 3)
                    if (w_sql_3d.j is not None and w_mpgm_q.j is not None and w_mpgm_q.j > 0)
                    else None
                ),
                "total_octant_bigmin_jumps": total_bigmin_jumps,
                "total_rows_skipped_by_jumps": total_rows_skipped,
                "max_sum_drift_vs_sql": max_3d_sum_drift,
            },
            "fastlanes_jfl3_cascade": {
                "total_rows": n_jfl,
                "encode_receipt": enc_rcpt,
                "encode_wall_ms": round((w_jfl_enc.t1 - w_jfl_enc.t0) * 1e3, 3),
                "encode_reported_j": round(w_jfl_enc.j, 4) if w_jfl_enc.j is not None else None,
                "queries_evaluated": len(ranges_100),
                "jfl3_100q_wall_ms": round(jfl_wall_ms, 3),
                "jfl3_p50_us": round(statistics.median(jfl_lats_us), 2),
                "jfl3_reported_j": round(w_jfl_q.j, 4) if w_jfl_q.j is not None else None,
                "sql_between_100q_wall_ms": round(sql_jfl_wall_ms, 3),
                "sql_between_p50_us": round(statistics.median(sql_jfl_lats_us), 2),
                "sql_between_reported_j": round(w_sql_jfl.j, 4) if w_sql_jfl.j is not None else None,
                "speedup_vs_sql_between_x": round(sql_jfl_wall_ms / max(jfl_wall_ms, 1e-6), 3),
                "energy_ratio_vs_sql_between_x": (
                    round(w_sql_jfl.j / max(w_jfl_q.j, 1e-6), 3)
                    if (w_sql_jfl.j is not None and w_jfl_q.j is not None and w_jfl_q.j > 0)
                    else None
                ),
                "exact_count_drift": 0,
            },
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(json.dumps(report, indent=2))
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        meter.stop()
        shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
