#!/usr/bin/env python3
"""Hardware-Metered (`reported_j`) SOTA Triad Benchmark for JouleDB v0.44.0:

  1. Milestone 100-Format Zero-Tag Binary CAS Indexing + Sparse Inspection + `WebDAV HTTP 206`:
     - Verifies `GET /api/v1/worlds/formats` (`format_count == 100`) and ingests `19` concrete
       artifacts across all `9` new `v0.44.0` native binary format families into `WorldCommit` CAS:
       `openqasm_qpy_quantum` (`.qpy`, `.stim`), `mass_spec_mzml_mgf` (`.mzml`, `.mgf`),
       `molecular_sdf_pdb_mmcif` (`.sdf`, `.pdb`, `.mmcif`), `spice_touchstone_rf` (`.rawspice`, `.s2p`),
       `parasolid_iges_brep` (`.x_t`, `.igs`), `can_blf_mdf4_automotive` (`.blf`, `.mf4`),
       `seismic_segy_miniseed` (`.sgy`, `.mseed`), `profiler_pprof_jfr` (`.jfr`, `.pprof`), and
       `forensic_evtx_journal` (`.evtx`, `.journal`).
     - Measures `POST /api/v1/worlds/main/media/index` wall latency & `reported_j`, sparse quartet
       inspection (`inspect-quantum-cad-proteomics`, verifying `.pdb` `spatial_xyz`), and 3
       zero-reassembly `WebDAV HTTP 206` byte-range seeks (`.qpy`, `.sgy`, `.jfr`).
  2. `SIGMOD 2020 FloodIndex` (`JFLD\x01` + `CRC-32`) vs `MultiDimPgmIndex` & SQL 3D `BETWEEN`:
     - Seeds `131,072` anisotropic 3D points (`bench_aniso_3d`), builds `FloodIndex`
       (`grid_bins_0 = 16`, `grid_bins_1 = 16`, `epsilon = 32`) + `MultiDimPgmIndex` (`epsilon = 32`),
       and runs `100` anisotropic 3D box queries (`0` count drift, `< 1e-4` float sum drift).
  3. Out-of-Core `.jcol` v3 `JCL3\x01` + `JFL3\x01` Cascaded Disk Store (`JcolV3CascadeStore`):
     - Seeds `262,144` rows (`16 × 16,384`-row NVMe `.jfl3` segments covering Constant, RLE, Dict,
       Delta, and FOR modes), benchmarks `100` out-of-core range scans vs SQL `BETWEEN` (`0` drift).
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


def build_v044_artifacts():
    qpy_snip = b"QPY_CIRCUIT_GATE_BELL_CX_MEASURE_PAYLOAD_V10"
    qpy = b"QISKIT\x0a" + (b"\x00" * 8) + struct.pack(">I", 3) + qpy_snip
    stim = b"# STIM v1.13\nH 0 2 4\nCNOT 0 1 2 3\nM 1 3\nDETECTOR(0, 0) rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"

    mzml_body = b'<?xml version="1.0"?><indexedmzML><mzML><run><spectrumList count="2"><spectrum index="0"/><spectrum index="1"/></spectrumList></run></mzML>'
    mzml = mzml_body + f"<indexListOffset>{len(mzml_body)}</indexListOffset></indexedmzML>".encode("ascii")
    mgf = b"BEGIN IONS\nTITLE=Peptide1\nRTINSECONDS=12.5\nPEPMASS=524.281 1000.0\n175.119 420.0\n288.203 910.0\nEND IONS\n"

    sdf = b"Aspirin\n  JouleDB\n\n  3  2  0  0  0  0  0  0  0  0999 V2000\n    1.0000    2.0000    3.0000 C   0  0\n    2.5000    3.5000    4.5000 O   0  0\n    4.0000    5.0000    6.0000 O   0  0\nM  END\n$$$$\n"
    pdb = (
        b"HEADER    INSULIN ALPHA                           05-DEC-26   1INS\n"
        b"ATOM      1  CA  ALA A   1      12.345  23.456  34.567  1.00 10.00           C\n"
        b"ATOM      2  CB  ALA A   1      14.345  25.456  36.567  1.00 10.00           C\n"
        b"END\n"
    )
    mmcif = b"data_1INS\nloop_\n_atom_site.id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\nATOM 1 10.0 20.0 30.0\nATOM 2 14.0 24.0 34.0\n"

    rawspice = b"Title: LNA RF Front-End\nNo. Variables: 4\nNo. Points: 128\nBinary:\n" + (b"\x3f" * 64)
    s2p = b"! 2-port LNA\n# GHZ S MA R 50\n1.0 0.12 -30.0 0.88 120.0 0.05 -40.0 0.15 -25.0\n2.4 0.08 -45.0 0.92 95.0 0.04 -50.0 0.11 -30.0\n"

    xt = b"**PARASOLID_TRANSMIT**\n**PART1\n**END_OF_HEADER**\n12 SOLID_BODY_BREP_TOPOLOGY_DATA\n"
    igs_line = bytearray(b" " * 80)
    igs_line[0:17] = b"JouleDB CAD B-Rep"
    igs_line[72] = ord("S")
    igs_line[79] = ord("1")
    igs = bytes(igs_line) + b"\n"

    blf = bytearray(208)
    blf[0:4] = b"LOGG"
    blf[4:8] = struct.pack("<I", 144)
    blf[32:36] = struct.pack("<I", 42)
    blf[144:148] = b"LOBJ"

    mf4 = bytearray(168)
    mf4[0:8] = b"MDF     "
    mf4[8:16] = b"4.10    "
    mf4[64:68] = b"##HD"
    mf4[72:80] = struct.pack("<Q", 104)

    sgy_snip = b"SEGY_TRACE_GATHER_SAMPLE_PAYLOAD_BYTES_206_SEEK_CHECK_64BYTES!!"
    sgy = bytearray(3664)
    sgy[0:4] = b"C 01"
    sgy[3216:3218] = struct.pack(">H", 2000)
    sgy[3220:3222] = struct.pack(">H", 1024)
    sgy[3600 : 3600 + len(sgy_snip)] = sgy_snip

    mseed = bytearray(64)
    mseed[0:3] = b"MS\x03"
    mseed[30] = 8
    mseed[36:40] = struct.pack("<I", 16)

    jfr_snip = b"JFR_CONSTANT_POOL_AND_EXECUTION_SAMPLES_FRAME_BODY!!"
    jfr = bytearray(128)
    jfr[0:4] = b"FLR\x00"
    jfr[4:6] = struct.pack(">H", 2)
    jfr[6:8] = struct.pack(">H", 1)
    jfr[8:16] = struct.pack(">Q", 128)
    jfr[68 : 68 + len(jfr_snip)] = jfr_snip

    pprof = bytes([0x1F, 0x8B, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0xFF, 0xAA, 0xBB])

    evtx = bytearray(256)
    evtx[0:8] = b"ElfFile\x00"
    evtx[42:44] = struct.pack("<H", 2)
    evtx[128:136] = b"ElfChnk\x00"

    journal = bytearray(256)
    journal[0:8] = b"LPKSHHRH"
    journal[88:96] = struct.pack("<Q", 160)
    journal[144:152] = struct.pack("<Q", 99)

    blobs = [
        ("/quantum/bell_pair.qpy", qpy),
        ("/quantum/surface_code.stim", stim),
        ("/proteomics/hela_run.mzml", mzml),
        ("/proteomics/peptides.mgf", mgf),
        ("/chem/aspirin_3d.sdf", sdf),
        ("/proteomics/insulin.pdb", pdb),
        ("/proteomics/insulin.mmcif", mmcif),
        ("/eda/lna_sim.rawspice", rawspice),
        ("/rf/lna_2port.s2p", s2p),
        ("/cad/gearbox.x_t", xt),
        ("/cad/bracket.igs", igs),
        ("/auto/can_bus.blf", bytes(blf)),
        ("/auto/dyno_run.mf4", bytes(mf4)),
        ("/seismic/gulf_survey.sgy", bytes(sgy)),
        ("/seismic/station_ak.mseed", bytes(mseed)),
        ("/prof/server_rec.jfr", bytes(jfr)),
        ("/prof/cpu_heap.pprof", pprof),
        ("/dfir/security.evtx", bytes(evtx)),
        ("/dfir/system.journal", bytes(journal)),
    ]
    seeks = (
        ("/dav/worlds/main/quantum/bell_pair.qpy", 19, qpy_snip),
        ("/dav/worlds/main/seismic/gulf_survey.sgy", 3600, sgy_snip),
        ("/dav/worlds/main/prof/server_rec.jfr", 68, jfr_snip),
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
    ap.add_argument("--out", default="bench/results/v044_sota_triad_bench.json")
    args = ap.parse_args()

    work_root = tempfile.mkdtemp(prefix="jdb_v044_triad_")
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

        # ── Experiment 1: Milestone 100-Format Zero-Tag Binary CAS ─────────────
        st_fmt, fmt_cat, _ = keepalive_req(conn, "GET", "/api/v1/worlds/formats")
        assert st_fmt == 200 and fmt_cat["format_count"] == 100, f"unexpected format_count: {fmt_cat}"

        blobs, seeks = build_v044_artifacts()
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
        st_i1, insp_qpy, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/worlds/media/inspect-quantum-cad-proteomics",
            {"world": "main", "path": "/quantum/bell_pair.qpy"},
        )
        st_i2, insp_pdb, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/worlds/media/inspect-quantum-cad-proteomics",
            {"world": "main", "path": "/proteomics/insulin.pdb"},
        )
        st_i3, insp_mf4, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/worlds/media/inspect-quantum-cad-proteomics",
            {"world": "main", "path": "/auto/dyno_run.mf4"},
        )
        st_i4, insp_evtx, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/worlds/media/inspect-quantum-cad-proteomics",
            {"world": "main", "path": "/dfir/security.evtx"},
        )
        inspect_quartet_us = (time.perf_counter() - t_insp0) * 1e6
        assert st_i1 == 200 and insp_qpy["detected_format"] == "openqasm_qpy_quantum"
        assert st_i2 == 200 and insp_pdb["detected_format"] == "molecular_sdf_pdb_mmcif"
        assert isinstance(insp_pdb["spans"][0].get("spatial_xyz"), list)
        assert st_i3 == 200 and insp_mf4["detected_format"] == "can_blf_mdf4_automotive"
        assert st_i4 == 200 and insp_evtx["detected_format"] == "forensic_evtx_journal"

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

        # ── Experiment 2: SIGMOD 2020 FloodIndex vs MultiDimPgmIndex & SQL 3D BETWEEN ──
        n_pts = 131_072
        sql_exec(
            "CREATE TABLE bench_aniso_3d (id BIGINT PRIMARY KEY, x BIGINT, y BIGINT, z BIGINT, val DOUBLE PRECISION)"
        )
        pts_payload = []
        for b0 in range(0, n_pts, 2_048):
            rows_sql = []
            for i in range(b0, min(b0 + 2_048, n_pts)):
                # Anisotropic 3D points: compact x & y clusters, wide high-cardinality z trajectory!
                x = ((i * 97) % 10_000) + ((i & 7) * 5_000)
                y = ((i * 53) % 4_000) + (((i >> 3) & 7) * 4_000)
                z = i * 40 + (i % 19)
                v = ((i % 113) * 0.75) + 1.25
                rows_sql.append(f"({i}, {x}, {y}, {z}, {v:.4f})")
                pts_payload.append([x, y, z, v])
            sql_exec(f"INSERT INTO bench_aniso_3d VALUES {', '.join(rows_sql)}")

        with Window(meter) as w_flood_build:
            st_fb, flood_b, _ = keepalive_req(
                conn,
                "POST",
                "/api/v1/index/flood/build",
                {
                    "name": "flood_131k",
                    "grid_bins_0": 16,
                    "grid_bins_1": 16,
                    "epsilon": 32,
                    "points": pts_payload,
                },
            )
        assert st_fb == 200 and flood_b["ok"] is True

        with Window(meter) as w_mpgm_build:
            st_mb, mpgm_b, _ = keepalive_req(
                conn,
                "POST",
                "/api/v1/index/multidim-pgm/build",
                {"name": "mpgm_131k", "epsilon": 32, "points": pts_payload},
            )
        assert st_mb == 200 and mpgm_b["ok"] is True

        boxes_100 = []
        for q_i in range(100):
            bx = (q_i % 8) * 5_000
            by = ((q_i // 8) % 8) * 4_000
            z_lo = (q_i % 10) * 450_000 + 25_000
            z_hi = z_lo + 420_000
            boxes_100.append((bx + 500, bx + 4_500, by + 400, by + 2_200, z_lo, z_hi))

        flood_lats_us = []
        flood_counts = []
        flood_sums = []
        flood_cells_visited = 0
        flood_cells_skipped = 0
        flood_cells_full = 0
        with Window(meter) as w_flood_q:
            for x0, x1, y0, y1, z0, z1 in boxes_100:
                t0 = time.perf_counter()
                st_fq, fq_b, _ = keepalive_req(
                    conn,
                    "POST",
                    "/api/v1/index/flood/query",
                    {
                        "name": "flood_131k",
                        "x_lo": x0,
                        "x_hi": x1,
                        "y_lo": y0,
                        "y_hi": y1,
                        "z_lo": z0,
                        "z_hi": z1,
                    },
                )
                flood_lats_us.append((time.perf_counter() - t0) * 1e6)
                assert st_fq == 200
                r = fq_b["result"]
                flood_counts.append(int(r["matched_rows"]))
                flood_sums.append(float(r["sum_values"]))
                flood_cells_visited += int(r["cells_visited"])
                flood_cells_skipped += int(r["cells_skipped"])
                flood_cells_full += int(r["cells_full_covered"])

        mpgm_lats_us = []
        with Window(meter) as w_mpgm_q:
            for idx_q, (x0, x1, y0, y1, z0, z1) in enumerate(boxes_100):
                t0 = time.perf_counter()
                st_mq, mq_b, _ = keepalive_req(
                    conn,
                    "POST",
                    "/api/v1/index/multidim-pgm/query",
                    {
                        "name": "mpgm_131k",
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
                assert int(mq_b["result"]["matched_rows"]) == flood_counts[idx_q]

        sql_3d_lats_us = []
        max_3d_sum_drift = 0.0
        with Window(meter) as w_sql_3d:
            for idx_q, (x0, x1, y0, y1, z0, z1) in enumerate(boxes_100):
                t0 = time.perf_counter()
                sq = sql_exec(
                    f"SELECT COUNT(*), COALESCE(SUM(val), 0.0) FROM bench_aniso_3d WHERE x BETWEEN {x0} AND {x1} AND y BETWEEN {y0} AND {y1} AND z BETWEEN {z0} AND {z1}"
                )
                sql_3d_lats_us.append((time.perf_counter() - t0) * 1e6)
                scnt = int(sq["rows"][0][0])
                ssum = float(sq["rows"][0][1])
                assert scnt == flood_counts[idx_q], f"Flood 3D count mismatch @ {idx_q}: {scnt} vs {flood_counts[idx_q]}"
                max_3d_sum_drift = max(max_3d_sum_drift, abs(ssum - flood_sums[idx_q]))
        assert max_3d_sum_drift < 1e-4, f"Flood 3D sum drift too large: {max_3d_sum_drift}"

        flood_wall_ms = (w_flood_q.t1 - w_flood_q.t0) * 1e3
        mpgm_wall_ms = (w_mpgm_q.t1 - w_mpgm_q.t0) * 1e3
        sql3d_wall_ms = (w_sql_3d.t1 - w_sql_3d.t0) * 1e3

        # ── Experiment 3: Out-of-Core `.jcol` v3 `JCL3\x01` + `JFL3\x01` Disk Segments ──
        n_seg = 16
        seg_rows = 16_384
        n_j3 = n_seg * seg_rows  # 262,144 rows
        sql_exec("CREATE TABLE bench_jcol_v3 (id BIGINT PRIMARY KEY, v BIGINT)")
        j3_vals = []
        for s_idx in range(n_seg):
            base = (s_idx + 1) * 1_000_000
            m = s_idx % 5
            if m == 0:
                j3_vals.extend([base + 42] * seg_rows)
            elif m == 1:
                for r in range(16):
                    j3_vals.extend([base + r * 500] * 1_024)
            elif m == 2:
                pal = [base + k * 25_000 for k in range(8)]
                for j in range(seg_rows):
                    j3_vals.append(pal[(j * 5 + s_idx) & 7])
            elif m == 3:
                for j in range(seg_rows):
                    j3_vals.append(base + j * 4 + (j & 1))
            else:
                for j in range(seg_rows):
                    j3_vals.append(base + ((j * 29 + 7) % 128))

        for b0 in range(0, n_j3, 4_096):
            rows_sql = ", ".join(
                f"({i}, {j3_vals[i]})" for i in range(b0, min(b0 + 4_096, n_j3))
            )
            sql_exec(f"INSERT INTO bench_jcol_v3 VALUES {rows_sql}")

        with Window(meter) as w_j3_enc:
            st_je, j3_enc_b, _ = keepalive_req(
                conn,
                "POST",
                "/api/v1/index/jcol-v3/scan",
                {
                    "handle": "jcol_v3_262k",
                    "action": "encode",
                    "values": j3_vals,
                    "seg_rows": seg_rows,
                },
            )
        assert st_je == 200 and j3_enc_b["ok"] is True
        enc_rcpt = j3_enc_b["encode_receipt"]

        ranges_100 = []
        for q_i in range(100):
            s_pick = q_i % n_seg
            base = (s_pick + 1) * 1_000_000
            if q_i % 4 == 0:
                # Full-segment cover + exact ZoneMap skips on 15 other segments!
                ranges_100.append((base, base + 999_999))
            elif q_i % 4 == 1:
                ranges_100.append((base + 1_000, base + 40_000))
            elif q_i % 4 == 2:
                ranges_100.append((base + 100, base + 20_000))
            else:
                # Cross 2 segments
                ranges_100.append((base + 50_000, base + 1_010_000))

        j3_lats_us = []
        j3_counts = []
        j3_sums = []
        total_zone_skipped = 0
        total_full_covered = 0
        total_pread = 0
        total_bytes_pread = 0
        with Window(meter) as w_j3_q:
            for lo, hi in ranges_100:
                t0 = time.perf_counter()
                st_jq, jq_b, _ = keepalive_req(
                    conn,
                    "POST",
                    "/api/v1/index/jcol-v3/scan",
                    {"handle": "jcol_v3_262k", "action": "scan", "lo": lo, "hi": hi},
                )
                j3_lats_us.append((time.perf_counter() - t0) * 1e6)
                assert st_jq == 200
                sr = jq_b["scan_receipt"]
                j3_counts.append(int(sr["matched_rows"]))
                j3_sums.append(int(jq_b["matched_sum_str"]))
                total_zone_skipped += int(sr["segments_zone_skipped"])
                total_full_covered += int(sr["segments_full_covered"])
                total_pread += int(sr["segments_pread"])
                total_bytes_pread += int(sr["bytes_pread"])

        sql_j3_lats_us = []
        with Window(meter) as w_sql_j3:
            for idx_q, (lo, hi) in enumerate(ranges_100):
                t0 = time.perf_counter()
                sq = sql_exec(
                    f"SELECT COUNT(*), COALESCE(SUM(v), 0) FROM bench_jcol_v3 WHERE v BETWEEN {lo} AND {hi}"
                )
                sql_j3_lats_us.append((time.perf_counter() - t0) * 1e6)
                scnt = int(sq["rows"][0][0])
                ssum = int(round(float(sq["rows"][0][1])))
                assert scnt == j3_counts[idx_q], f"JCOL3 count mismatch @ {idx_q}: {scnt} vs {j3_counts[idx_q]}"
                assert abs(ssum - j3_sums[idx_q]) <= 1, f"JCOL3 sum mismatch @ {idx_q}: {ssum} vs {j3_sums[idx_q]}"

        j3_wall_ms = (w_j3_q.t1 - w_j3_q.t0) * 1e3
        sql_j3_wall_ms = (w_sql_j3.t1 - w_sql_j3.t0) * 1e3

        report = {
            "benchmark": "jouledb_v044_sota_triad_bench",
            "version": "0.44.0",
            "host": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "cpu_cores": os.cpu_count(),
                "meter_backend": meter.source,
                "evidence_class": "reported_j" if "powermetrics" in meter.source else "unmetered",
                "idle_package_watts": round(idle_watts, 3) if idle_watts is not None else None,
                "load_avg_1m": round(load_avg_1m, 3) if load_avg_1m is not None else None,
            },
            "binary_cas_100_formats": {
                "catalog_format_count": fmt_cat["format_count"],
                "new_v044_formats_verified": 9,
                "artifacts_ingested": len(blobs),
                "index_wall_ms": round((w_cas.t1 - w_cas.t0) * 1e3, 3),
                "index_reported_j": round(w_cas.j, 4) if w_cas.j is not None else None,
                "spans_extracted": idx_body.get("media_index", {}).get("spans_extracted"),
                "morphic_states_ingested": idx_body.get("media_index", {}).get("morphic_states_ingested"),
                "sparse_header_quartet_us": round(inspect_quartet_us, 2),
                "webdav_http206_triad_us": round(seek_triad_us, 2),
            },
            "flood_3d_spatial_index": {
                "total_points": n_pts,
                "grid_bins": [16, 16],
                "epsilon": 32,
                "jfld_wire_bytes": flood_b["jfld_wire_bytes"],
                "stats": flood_b["stats"],
                "build_wall_ms": round((w_flood_build.t1 - w_flood_build.t0) * 1e3, 3),
                "build_reported_j": round(w_flood_build.j, 4) if w_flood_build.j is not None else None,
                "multidim_pgm_build_wall_ms": round((w_mpgm_build.t1 - w_mpgm_build.t0) * 1e3, 3),
                "queries_evaluated": len(boxes_100),
                "flood_100q_wall_ms": round(flood_wall_ms, 3),
                "flood_p50_us": round(statistics.median(flood_lats_us), 2),
                "flood_reported_j": round(w_flood_q.j, 4) if w_flood_q.j is not None else None,
                "multidim_pgm_100q_wall_ms": round(mpgm_wall_ms, 3),
                "multidim_pgm_p50_us": round(statistics.median(mpgm_lats_us), 2),
                "multidim_pgm_reported_j": round(w_mpgm_q.j, 4) if w_mpgm_q.j is not None else None,
                "sql_3d_between_100q_wall_ms": round(sql3d_wall_ms, 3),
                "sql_3d_between_p50_us": round(statistics.median(sql_3d_lats_us), 2),
                "sql_3d_between_reported_j": round(w_sql_3d.j, 4) if w_sql_3d.j is not None else None,
                "speedup_vs_sql_3d_between_x": round(sql3d_wall_ms / max(flood_wall_ms, 1e-6), 3),
                "speedup_vs_multidim_pgm_x": round(mpgm_wall_ms / max(flood_wall_ms, 1e-6), 3),
                "energy_ratio_vs_sql_3d_x": (
                    round(w_sql_3d.j / max(w_flood_q.j, 1e-6), 3)
                    if (w_sql_3d.j is not None and w_flood_q.j is not None and w_flood_q.j > 0)
                    else None
                ),
                "total_cells_visited": flood_cells_visited,
                "total_cells_skipped": flood_cells_skipped,
                "total_cells_full_covered_o1": flood_cells_full,
                "max_sum_drift_vs_sql": max_3d_sum_drift,
            },
            "jcol_v3_out_of_core_cascade": {
                "total_rows": n_j3,
                "segments": n_seg,
                "segment_rows": seg_rows,
                "encode_receipt": enc_rcpt,
                "encode_wall_ms": round((w_j3_enc.t1 - w_j3_enc.t0) * 1e3, 3),
                "encode_reported_j": round(w_j3_enc.j, 4) if w_j3_enc.j is not None else None,
                "queries_evaluated": len(ranges_100),
                "jcol_v3_100q_wall_ms": round(j3_wall_ms, 3),
                "jcol_v3_p50_us": round(statistics.median(j3_lats_us), 2),
                "jcol_v3_reported_j": round(w_j3_q.j, 4) if w_j3_q.j is not None else None,
                "sql_between_100q_wall_ms": round(sql_j3_wall_ms, 3),
                "sql_between_p50_us": round(statistics.median(sql_j3_lats_us), 2),
                "sql_between_reported_j": round(w_sql_j3.j, 4) if w_sql_j3.j is not None else None,
                "speedup_vs_sql_between_x": round(sql_j3_wall_ms / max(j3_wall_ms, 1e-6), 3),
                "energy_ratio_vs_sql_between_x": (
                    round(w_sql_j3.j / max(w_j3_q.j, 1e-6), 3)
                    if (w_sql_j3.j is not None and w_j3_q.j is not None and w_j3_q.j > 0)
                    else None
                ),
                "total_segments_zone_skipped": total_zone_skipped,
                "total_segments_full_covered_o1": total_full_covered,
                "total_segments_pread": total_pread,
                "total_bytes_pread": total_bytes_pread,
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
