#!/usr/bin/env python3
"""Bare-Metal Linux RAPL (`reported_j`) Triad Benchmark for JouleDB v0.34.0:

  1. Universal 20-Format Zero-Tag Binary CAS Indexing + Sparse Package/Footer Inspection + `WebDAV HTTP 206`:
     - Verifies `GET /api/v1/worlds/formats` (`format_count == 20`) and ingests all 7 new `v0.34.0`
       binary formats into `WorldCommit` CAS: `.parquet` (`PAR1` footer), `.arrow` (`ARROW1` IPC),
       `.usdz` (`PK\\x05\\x06` stored spatial archive), `.flac` (`fLaC` 48kHz/24-bit `STREAMINFO`),
       `.tiff` (`GeoTIFF` IFD0 + `ModelPixelScaleTag`), `.wasm` (`\\0asm` LEB128 sections), and
       `.elf` (`\\x7fELF` 64-bit `x86_64` executable).
     - Measures `POST /api/v1/worlds/main/media/index` wall latency & `reported_j`, sparse header/footer
       inspection (`GET /media/inspect` on `.parquet`, `.usdz`, `.wasm`), and `WebDAV HTTP 206`
       byte-range seeks on `.parquet` footer, `.wasm` code section, and `.usdz` zero-copy USDC payload.
  2. `SIGMOD 2025 Extended RaBitQ` (`1`-bit vs `2`-bit vs `4`-bit FWHT Lattice Quantization):
     - Evaluates `4,000 × 64-D` embeddings across `bits = 1`, `bits = 2`, and `bits = 4`
       (`CREATE INDEX ... USING extended_rabitq WITH (bits = B)`), measuring exact ground-truth
       `Recall@10`, `p50_ms` / `p99_ms`, compression ratio (`32×`, `16×`, `8×`), and `reported_j`.
  3. `VLDB 2025 LOTUS` Calibrated Confidence Cascade (`SELECT * FROM SEM_CASCADE(...)`):
     - Evaluates `5,000` multi-domain documents via `SEM_CASCADE('lotus_corpus', 'body', q, 0.18, 0.68, 10)`,
       recording `oracle_calls_saved_pct`, `recall_at_10_vs_target_set`, `p50_ms` / `p99_ms`, and `reported_j`.
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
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
    raw_body: bytes | None = None,
    extra_headers: dict[str, str] | None = None,
    expect_json: bool = True,
):
    hdrs = {"Connection": "keep-alive"}
    if extra_headers:
        hdrs.update(extra_headers)
    if raw_body is not None:
        body = raw_body
        hdrs.setdefault("Content-Type", "application/octet-stream")
    elif payload is not None:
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


def build_parquet() -> tuple[bytes, int, bytes]:
    buf = bytearray(b"PAR1")
    buf.extend(b"\xAB" * 8192)
    footer_off = len(buf)
    footer = b"\x15\x02\x19\x2c\x18\x0blineitem_extendedprice\x18\x0borderdate\x00"
    buf.extend(footer)
    buf.extend(struct.pack("<I", len(footer)))
    buf.extend(b"PAR1")
    return bytes(buf), footer_off, footer


def build_arrow_ipc() -> bytes:
    buf = bytearray(b"ARROW1\x00\x00")
    buf.extend(struct.pack("<I", 0xFFFFFFFF))
    schema = b"arrow_schema_voltage_current_joules_____"
    buf.extend(struct.pack("<I", len(schema)))
    buf.extend(schema)
    buf.extend(b"\x33" * 4096)
    footer = b"arrow_footer_flatbuf____"
    buf.extend(footer)
    buf.extend(struct.pack("<i", len(footer)))
    buf.extend(b"ARROW1")
    return bytes(buf)


def build_usdz_zip() -> tuple[bytes, int, bytes]:
    name = b"headset_stage.usdc"
    payload = b"PXR-USDC-VISIONOS-QUEST-SPATIAL-PRIM-MESH"
    buf = bytearray()
    buf.extend(b"PK\x03\x04")
    buf.extend(struct.pack("<HHHHHIIIHH", 20, 0, 0, 0, 0, 0x12345678, len(payload), len(payload), len(name), 0))
    buf.extend(name)
    data_off = len(buf)
    buf.extend(payload)
    cd_off = len(buf)
    buf.extend(b"PK\x01\x02")
    buf.extend(
        struct.pack(
            "<HHHHHHIIIHHHHHII",
            20,
            20,
            0,
            0,
            0,
            0,
            0x12345678,
            len(payload),
            len(payload),
            len(name),
            0,
            0,
            0,
            0,
            0,
            0,
        )
    )
    buf.extend(name)
    cd_sz = len(buf) - cd_off
    buf.extend(b"PK\x05\x06")
    buf.extend(struct.pack("<HHHHIIH", 0, 0, 1, 1, cd_sz, cd_off, 0))
    return bytes(buf), data_off, payload


def build_flac() -> bytes:
    buf = bytearray(b"fLaC")
    buf.extend(bytes([0x80, 0x00, 0x00, 34]))
    si = bytearray(34)
    sr, ch_m1, bps_m1, samples = 48_000, 1, 23, 96_000
    si[10] = (sr >> 12) & 0xFF
    si[11] = (sr >> 4) & 0xFF
    si[12] = ((sr & 0x0F) << 4) | ((ch_m1 & 0x07) << 1) | ((bps_m1 >> 4) & 0x01)
    si[13] = ((bps_m1 & 0x0F) << 4) | ((samples >> 32) & 0x0F)
    si[14] = (samples >> 24) & 0xFF
    si[15] = (samples >> 16) & 0xFF
    si[16] = (samples >> 8) & 0xFF
    si[17] = samples & 0xFF
    buf.extend(si)
    buf.extend(b"\xFF\xF8\x69\x18" + b"\x55" * 1024)
    return bytes(buf)


def build_geotiff() -> bytes:
    buf = bytearray(b"II*\x00")
    buf.extend(struct.pack("<I", 8))
    entries = [
        (256, 4, 1, 2048),
        (257, 4, 1, 1024),
        (258, 3, 1, 16),
        (273, 4, 1, 128),
        (279, 4, 1, 512),
        (33550, 12, 3, 96),
    ]
    buf.extend(struct.pack("<H", len(entries)))
    for tag, ftype, cnt, val in entries:
        buf.extend(struct.pack("<HHI", tag, ftype, cnt))
        if ftype == 3:
            buf.extend(struct.pack("<HH", val, 0))
        else:
            buf.extend(struct.pack("<I", val))
    buf.extend(struct.pack("<I", 0))
    if len(buf) < 640:
        buf.extend(b"\x7E" * (640 - len(buf)))
    return bytes(buf)


def build_wasm() -> tuple[bytes, int, bytes]:
    buf = bytearray(b"\0asm\x01\x00\x00\x00")
    buf.extend(bytes([1, 4, 0x01, 0x60, 0x00, 0x00]))
    buf.extend(bytes([3, 2, 0x01, 0x00]))
    code = bytes([0x01, 0x04, 0x00, 0x41, 0x2A, 0x0B])
    buf.extend(bytes([10, len(code)]))
    code_off = len(buf)
    buf.extend(code)
    return bytes(buf), code_off, code


def build_elf64() -> bytes:
    buf = bytearray(512)
    buf[0:4] = b"\x7fELF"
    buf[4] = 2
    buf[5] = 1
    buf[6] = 1
    buf[16:18] = struct.pack("<H", 2)
    buf[18:20] = struct.pack("<H", 0x3E)
    buf[32:40] = struct.pack("<Q", 64)
    buf[40:48] = struct.pack("<Q", 128)
    buf[54:56] = struct.pack("<H", 56)
    buf[56:58] = struct.pack("<H", 1)
    buf[58:60] = struct.pack("<H", 64)
    buf[60:62] = struct.pack("<H", 2)
    return bytes(buf)


def l2_sq(a: list[float], b: list[float]) -> float:
    return sum((x - y) * (x - y) for x, y in zip(a, b))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="target/release/jouledb")
    ap.add_argument("--out", default="bench/results/v034_sota_triad_bench.json")
    args = ap.parse_args()

    work_root = tempfile.mkdtemp(
        prefix="jouledb_v034_triad_",
        dir="/var/tmp" if os.path.isdir("/var/tmp") else None,
    )
    http_port = pick_free_port()
    meter = make_meter()
    meter.start()

    env = os.environ.copy()
    env["JOULEDB_DISABLE_RATE_LIMIT"] = "1"
    env["JOULEDB_DATA_DIR"] = os.path.join(work_root, "db")
    os.makedirs(env["JOULEDB_DATA_DIR"], exist_ok=True)

    proc = subprocess.Popen(
        [
            args.bin,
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
        assert wait_tcp("127.0.0.1", http_port), "jouledb HTTP port failed to start"
        conn = http.client.HTTPConnection("127.0.0.1", http_port, timeout=60)

        # ── Experiment 1: Universal 20-Format Binary CAS (7 new formats in v0.34.0) ──
        st_fmt, fmt_cat, _ = keepalive_req(conn, "GET", "/api/v1/worlds/formats")
        assert st_fmt == 200 and fmt_cat["format_count"] == 20

        pq_b, pq_off, pq_exp = build_parquet()
        ar_b = build_arrow_ipc()
        uz_b, uz_off, uz_exp = build_usdz_zip()
        fl_b = build_flac()
        gt_b = build_geotiff()
        wa_b, wa_off, wa_exp = build_wasm()
        el_b = build_elf64()

        for rel_path, payload_b in [
            ("/univ20/lineitem.parquet", pq_b),
            ("/univ20/sensors.arrow", ar_b),
            ("/univ20/headset_stage.usdz", uz_b),
            ("/univ20/master_take.flac", fl_b),
            ("/univ20/dem_tile.tiff", gt_b),
            ("/univ20/filter_mod.wasm", wa_b),
            ("/univ20/runtime_x64.elf", el_b),
        ]:
            st, _, _ = keepalive_req(
                conn,
                "PUT",
                f"/api/v1/worlds/main/blobs/raw?path={rel_path}&strategy=fastcdc",
                raw_body=payload_b,
            )
            assert st == 200

        with Window(meter) as w_idx:
            st, idx_body, _ = keepalive_req(
                conn,
                "POST",
                "/api/v1/worlds/main/media/index",
                {"path_prefix": "/univ20", "audio_window_ms": 1000, "ingest_morphic": True},
            )
        assert st == 200 and idx_body["media_index"]["files_indexed"] == 7
        assert idx_body["media_index"]["spans_extracted"] >= 12

        t_insp0 = time.perf_counter()
        st_p, insp_pq, _ = keepalive_req(
            conn, "GET", "/api/v1/worlds/main/media/inspect?path=/univ20/lineitem.parquet"
        )
        st_u, insp_uz, _ = keepalive_req(
            conn, "GET", "/api/v1/worlds/main/media/inspect?path=/univ20/headset_stage.usdz"
        )
        st_w, insp_wa, _ = keepalive_req(
            conn, "GET", "/api/v1/worlds/main/media/inspect?path=/univ20/filter_mod.wasm"
        )
        inspect_trio_us = (time.perf_counter() - t_insp0) * 1_000_000.0
        assert st_p == 200 and insp_pq["detected_format"] == "parquet"
        assert st_u == 200 and insp_uz["detected_format"] == "zip_archive"
        assert st_w == 200 and insp_wa["detected_format"] == "wasm"

        t_seek0 = time.perf_counter()
        st_206_p, raw_pq, _ = keepalive_req(
            conn,
            "GET",
            "/dav/worlds/main/univ20/lineitem.parquet",
            extra_headers={"Range": f"bytes={pq_off}-{pq_off + len(pq_exp) - 1}"},
            expect_json=False,
        )
        st_206_u, raw_uz, _ = keepalive_req(
            conn,
            "GET",
            "/dav/worlds/main/univ20/headset_stage.usdz",
            extra_headers={"Range": f"bytes={uz_off}-{uz_off + len(uz_exp) - 1}"},
            expect_json=False,
        )
        st_206_w, raw_wa, _ = keepalive_req(
            conn,
            "GET",
            "/dav/worlds/main/univ20/filter_mod.wasm",
            extra_headers={"Range": f"bytes={wa_off}-{wa_off + len(wa_exp) - 1}"},
            expect_json=False,
        )
        seek_trio_us = (time.perf_counter() - t_seek0) * 1_000_000.0
        assert st_206_p == 206 and raw_pq == pq_exp
        assert st_206_u == 206 and raw_uz == uz_exp
        assert st_206_w == 206 and raw_wa == wa_exp

        # ── Experiment 2: SIGMOD 2025 Extended RaBitQ (1-bit vs 2-bit vs 4-bit, 4,000 × 64-D) ──
        dim = 64
        n_vecs = 4_000
        corpus_vecs: list[list[float]] = []
        for i in range(n_vecs):
            # Smooth multi-frequency embeddings where amplitude/fine angle matters across clusters
            c_idx = i % 32
            sub = i // 32
            vec = [0.0] * dim
            for d in range(dim):
                angle = 0.19 * ((d + c_idx * 3) % dim) + 0.013 * (sub % 17)
                vec[d] = math.sin(angle) * (1.0 + 0.35 * math.cos(0.07 * sub + d * 0.11))
            vec[c_idx] += 1.65 + 0.008 * (sub % 25)
            vec[(c_idx + 17) % dim] -= 0.85 - 0.005 * (sub % 19)
            corpus_vecs.append(vec)

        queries_exrq: list[tuple[list[float], set[int]]] = []
        for qi in range(50):
            target_id = (qi * 79 + 13) % n_vecs
            base = corpus_vecs[target_id]
            qv = [base[d] + 0.04 * math.sin(qi * 0.7 + d * 0.3) for d in range(dim)]
            dists = sorted((l2_sq(qv, corpus_vecs[ idx ]), idx) for idx in range(n_vecs))
            gt_top10 = {idx for _, idx in dists[:10]}
            queries_exrq.append((qv, gt_top10))

        exrq_results = {}
        for bits in (1, 2, 4):
            tbl = f"exrq_b{bits}"
            keepalive_req(
                conn,
                "POST",
                "/api/v1/query",
                {"sql": f"CREATE TABLE {tbl} (id INT PRIMARY KEY, embedding VECTOR({dim}))"},
            )
            for off in range(0, n_vecs, 200):
                vals = []
                for idx in range(off, min(off + 200, n_vecs)):
                    v_str = ",".join(f"{x:.5f}" for x in corpus_vecs[idx])
                    vals.append(f"({idx}, '[{v_str}]')")
                st_ins, _, _ = keepalive_req(
                    conn,
                    "POST",
                    "/api/v1/query",
                    {"sql": f"INSERT INTO {tbl} VALUES " + ", ".join(vals)},
                )
                assert st_ins == 200
            st_ci, _, _ = keepalive_req(
                conn,
                "POST",
                "/api/v1/query",
                {
                    "sql": f"CREATE INDEX idx_{tbl} ON {tbl} USING extended_rabitq (embedding) WITH (bits = {bits})"
                },
            )
            assert st_ci == 200

            lat_ms = []
            recall_sum = 0.0
            with Window(meter) as w_rq:
                for qv, gt10 in queries_exrq:
                    qlit = ",".join(f"{x:.5f}" for x in qv)
                    t0 = time.perf_counter()
                    st_q, qbody, _ = keepalive_req(
                        conn,
                        "POST",
                        "/api/v1/query",
                        {"sql": f"SELECT id FROM {tbl} ORDER BY embedding <=> '[{qlit}]' LIMIT 10"},
                    )
                    lat_ms.append((time.perf_counter() - t0) * 1000.0)
                    assert st_q == 200
                    got_ids = {int(r[0]) for r in qbody["rows"]}
                    recall_sum += len(got_ids & gt10) / 10.0
            lat_ms.sort()
            exrq_results[f"{bits}_bit"] = {
                "bits_per_dim": bits,
                "nominal_compression_vs_fp32": round(32.0 / bits, 1),
                "recall_at_10": round(recall_sum / len(queries_exrq), 4),
                "p50_ms": round(lat_ms[len(lat_ms) // 2], 3),
                "p99_ms": round(lat_ms[int(len(lat_ms) * 0.98)], 3),
                "mean_mj_per_query": (
                    round((w_rq.j * 1000.0) / len(queries_exrq), 4) if w_rq.j is not None else None
                ),
            }

        # ── Experiment 3: VLDB 2025 LOTUS Confidence Cascade over 5,000 Documents ──
        keepalive_req(
            conn,
            "POST",
            "/api/v1/query",
            {"sql": "CREATE TABLE lotus_corpus (id INT PRIMARY KEY, body TEXT)"},
        )
        topics = [
            ("superconducting flux pinning vortex lattice critical current", "cryo_physics"),
            ("zero copy nvme wal group commit lock free btree shard", "database_systems"),
            ("spatial audio head related transfer function binaural headset", "spatial_computing"),
            ("autonomous robotic gripper inverse kinematics force torque", "robotics"),
            ("protein ligand binding pocket hydrogen bond free energy", "structural_biology"),
        ]
        n_docs = 5_000
        target_ids_by_topic: dict[int, set[str]] = {ti: set() for ti in range(len(topics))}
        for off in range(0, n_docs, 250):
            vals = []
            for idx in range(off, min(off + 250, n_docs)):
                if idx < 50:
                    ti = idx % len(topics)
                    phrase, dom = topics[ti]
                    txt = f"{phrase} verified benchmark report {idx} in {dom}"
                    target_ids_by_topic[ti].add(str(idx))
                elif idx < 450:
                    ti = idx % len(topics)
                    words = topics[ti][0].split()
                    # Ambiguous partial-overlap documents (`tau_low < score < tau_high` -> escalated to Tier 2!)
                    txt = f"preliminary note on {words[0]} and {words[2]} observations sample {idx}"
                else:
                    txt = f"routine warehouse pallet logistics invoice manifest {idx} dock {idx % 37}"
                vals.append(f"({idx}, '{txt}')")
            st_ld, _, _ = keepalive_req(
                conn,
                "POST",
                "/api/v1/query",
                {"sql": "INSERT INTO lotus_corpus VALUES " + ", ".join(vals)},
            )
            assert st_ld == 200

        lotus_lat_ms = []
        saved_pcts = []
        lotus_recalls = []
        n_lotus_q = 50
        with Window(meter) as w_lotus:
            for qi in range(n_lotus_q):
                ti = qi % len(topics)
                q_phrase = topics[ti][0]
                t0 = time.perf_counter()
                st_lc, lc_body, _ = keepalive_req(
                    conn,
                    "POST",
                    "/api/v1/query",
                    {
                        "sql": f"SELECT * FROM SEM_CASCADE('lotus_corpus', 'body', '{q_phrase}', 0.18, 0.68, 10)"
                    },
                )
                lotus_lat_ms.append((time.perf_counter() - t0) * 1000.0)
                assert st_lc == 200 and len(lc_body["rows"]) == 10
                saved_pcts.append(float(lc_body["rows"][0][5]))
                got_doc_ids = {str(r[1]) for r in lc_body["rows"]}
                lotus_recalls.append(len(got_doc_ids & target_ids_by_topic[ti]) / 10.0)

        lotus_lat_ms.sort()

        report = {
            "benchmark": "jouledb_v034_20format_cas_extended_rabitq_lotus_cascade",
            "version": "0.34.0",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "provenance_posture": "Signed Provenance · Self-Checked",
            "non_arbiter": True,
            "host": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "cpu_threads": os.cpu_count(),
                "energy_source": meter.source,
                "energy_evidence": "reported_j" if meter.source != "none" else "unmetered",
            },
            "experiment_1_universal_20_format_binary_cas": {
                "new_v034_formats_verified": [
                    "parquet",
                    "arrow_ipc",
                    "zip_archive",
                    "flac",
                    "tiff_geotiff",
                    "wasm",
                    "elf",
                ],
                "total_supported_binary_formats": fmt_cat["format_count"],
                "files_indexed": idx_body["media_index"]["files_indexed"],
                "spans_extracted": idx_body["media_index"]["spans_extracted"],
                "index_wall_ms": round((w_idx.t1 - w_idx.t0) * 1000.0, 3),
                "index_reported_j": round(w_idx.j, 5) if w_idx.j is not None else None,
                "sparse_header_inspect_trio_us": round(inspect_trio_us, 2),
                "webdav_http206_parquet_usdz_wasm_seek_trio_us": round(seek_trio_us, 2),
            },
            "experiment_2_sigmod2025_extended_rabitq": {
                "corpus_vectors": n_vecs,
                "dimension": dim,
                "queries": len(queries_exrq),
                "tiers": exrq_results,
            },
            "experiment_3_vldb2025_lotus_confidence_cascade": {
                "corpus_documents": n_docs,
                "queries": n_lotus_q,
                "tau_low": 0.18,
                "tau_high": 0.68,
                "mean_oracle_calls_saved_pct": round(sum(saved_pcts) / len(saved_pcts), 2),
                "recall_at_10_on_target_claims": round(sum(lotus_recalls) / len(lotus_recalls), 4),
                "p50_ms": round(lotus_lat_ms[len(lotus_lat_ms) // 2], 3),
                "p99_ms": round(lotus_lat_ms[int(len(lotus_lat_ms) * 0.98)], 3),
                "mean_mj_per_query": (
                    round((w_lotus.j * 1000.0) / n_lotus_q, 4) if w_lotus.j is not None else None
                ),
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
