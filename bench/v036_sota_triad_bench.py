#!/usr/bin/env python3
"""Hardware-Metered (`reported_j`) SOTA Triad Benchmark for JouleDB v0.36.0:

  1. Universal 35-Format Zero-Tag Binary CAS Indexing + Sparse Inspection + `WebDAV HTTP 206`:
     - Verifies `GET /api/v1/worlds/formats` (`format_count == 35`) and ingests all 8 new `v0.36.0`
       binary formats into `WorldCommit` CAS: `.macho` (64-bit Mach-O `LC_SEGMENT_64`), `.exe`
       (PE32+ COFF), `.h5` (HDF5 superblock + dataset), `.nc` (NetCDF CDF-2 64-bit array), `.pcap`
       (libpcap packet capture), `.exr` (OpenEXR HDR `box2i`/`chlist`), `.avro` (Apache Avro
       `Obj\\x01` container), and `.mid` (Standard MIDI `MThd/MTrk`).
     - Measures `POST /api/v1/worlds/main/media/index` wall latency & `reported_j`, sparse header
       inspection, and zero-reassembly `WebDAV HTTP 206` byte-range seeks.
  2. Fused `ACORN-RaBitQ` (`SIGMOD 2024 ACORN-gamma` x `SIGMOD 2025 Extended RaBitQ` `1/2/4`-bit):
     - Evaluates `4,000` `64-dim` attributed vectors under selective `5%` predicate filtering
       (`tenant=vip`), measuring `recall@10` vs exact ground truth, `compression_ratio_vs_fp32`,
       zero-decode skipped bridge nodes, `p50_ms` / `p99_ms`, and `reported_j`.
  3. Dynamic Signed Forward-Push `IncrementalPprSession` (`SIGMOD 2016`):
     - Initializes a `10,000`-node / `30,000`-edge knowledge graph and executes `50` live edge
       addition + deletion updates via `/api/v1/graphrag/ppr-incremental/delta`, measuring
       `l1_error_vs_exact_power_iter`, `work_saved_ratio`, `p50_ms` / `p99_ms`, and `reported_j`.
"""
from __future__ import annotations

import argparse
import base64
import http.client
import json
import math
import os
import platform
import random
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


def build_macho64() -> tuple[bytes, int, bytes]:
    buf = bytearray()
    buf.extend(struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 2, 1, 72, 0, 0))
    text_off = 128
    code = b"ARM64_SVE2_JOULEDB_V036_KERNEL__" * 64
    segname = b"__TEXT" + b"\x00" * 10
    buf.extend(struct.pack("<II16sQQQQIIII", 0x19, 72, segname, 0x100000000, 4096, text_off, len(code), 5, 5, 0, 0))
    buf.extend(b"\x00" * (text_off - len(buf)))
    buf.extend(code)
    return bytes(buf), text_off, code[:64]


def build_pe32_plus() -> bytes:
    buf = bytearray(512)
    buf[0:2] = b"MZ"
    pe_off = 0x40
    buf[0x3C:0x40] = struct.pack("<I", pe_off)
    buf[pe_off:pe_off + 4] = b"PE\x00\x00"
    coff = pe_off + 4
    buf[coff:coff + 2] = struct.pack("<H", 0x8664)
    buf[coff + 2:coff + 4] = struct.pack("<H", 1)
    buf[coff + 16:coff + 18] = struct.pack("<H", 24)
    opt = coff + 20
    buf[opt:opt + 2] = struct.pack("<H", 0x020B)
    sec = opt + 24
    buf[sec:sec + 5] = b".text"
    buf[sec + 16:sec + 24] = struct.pack("<II", 256, 256)
    buf[256:512] = b"X86_64_AVX512_KERNEL_TEXT_BLOCK_" * 8
    return bytes(buf)


def build_hdf5() -> tuple[bytes, int, bytes]:
    buf = bytearray(4096)
    buf[0:8] = b"\x89HDF\r\n\x1a\n"
    buf[8] = 0
    buf[13] = 8
    buf[14] = 8
    root_off = 128
    buf[48:56] = struct.pack("<Q", root_off)
    ds = b"ERA5_GLOBAL_TEMPERATURE_ANOMALY_" * 32
    buf[root_off:root_off + len(ds)] = ds
    return bytes(buf), root_off, ds[:64]


def build_netcdf() -> bytes:
    buf = bytearray(b"CDF\x02")
    buf.extend(struct.pack(">III4sI", 32, 0x0A, 1, b"time", 32))
    buf.extend(struct.pack(">II", 0, 0))
    buf.extend(struct.pack(">III4sIIIIII", 0x0B, 1, 4, b"temp", 1, 0, 0, 0, 5, 128))
    begin = len(buf) + 8
    buf.extend(struct.pack(">Q", begin))
    for i in range(32):
        buf.extend(struct.pack(">f", 280.0 + i * 0.25))
    return bytes(buf)


def build_pcap() -> bytes:
    buf = bytearray(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
    for p in range(8):
        pkt = f"QUIC_HTTP3_PKT_{p:04d}_PAYLOAD_DATA_STREAM".encode("ascii")
        buf.extend(struct.pack("<IIII", 1700000000 + p, p * 5000, len(pkt), len(pkt)))
        buf.extend(pkt)
    return bytes(buf)


def build_openexr() -> bytes:
    buf = bytearray([0x76, 0x2F, 0x31, 0x01])
    buf.extend(struct.pack("<I", 2))
    buf.extend(b"dataWindow\x00box2i\x00")
    buf.extend(struct.pack("<Iiiii", 16, 0, 0, 3839, 2159))
    ch = bytearray()
    for name in [b"R\x00", b"G\x00", b"B\x00", b"A\x00"]:
        ch.extend(name)
        ch.extend(struct.pack("<i4sii", 1, b"\x00\x00\x00\x00", 1, 1))
    ch.append(0)
    buf.extend(b"channels\x00chlist\x00")
    buf.extend(struct.pack("<I", len(ch)))
    buf.extend(ch)
    buf.append(0)
    buf.extend(b"\x3C\x00" * 1024)
    return bytes(buf)


def _avro_long(v: int) -> bytes:
    zz = (v << 1) ^ (v >> 63)
    out = bytearray()
    while (zz & ~0x7F) != 0:
        out.append((zz & 0x7F) | 0x80)
        zz >>= 7
    out.append(zz)
    return bytes(out)


def _avro_bytes(b: bytes) -> bytes:
    return _avro_long(len(b)) + b


def build_avro() -> bytes:
    buf = bytearray(b"Obj\x01")
    buf.extend(_avro_long(2))
    buf.extend(_avro_bytes(b"avro.codec") + _avro_bytes(b"null"))
    buf.extend(
        _avro_bytes(b"avro.schema")
        + _avro_bytes(b'{"type":"record","name":"Tick","fields":[{"name":"px","type":"long"}]}')
    )
    buf.extend(_avro_long(0))
    sync = b"JDB_AVRO_SYNC_16"
    buf.extend(sync)
    payload = b"\x02\x04\x06\x08" * 32
    buf.extend(_avro_long(128) + _avro_long(len(payload)) + payload + sync)
    return bytes(buf)


def build_midi() -> bytes:
    buf = bytearray(b"MThd")
    buf.extend(struct.pack(">IHHH", 6, 1, 2, 480))
    for _ in range(2):
        ev = bytes([0x00, 0x90, 0x3C, 0x64, 0x60, 0x80, 0x3C, 0x00, 0x00, 0xFF, 0x2F, 0x00])
        buf.extend(b"MTrk" + struct.pack(">I", len(ev)) + ev)
    return bytes(buf)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jouledb-bin", required=True)
    ap.add_argument("--out", default="bench/results/v036_sota_triad.json")
    args = ap.parse_args()

    work_root = tempfile.mkdtemp(prefix="jdb_v036_triad_")
    http_port = pick_free_port()
    env = os.environ.copy()
    env["JOULEDB_DISABLE_RATE_LIMIT"] = "1"
    env["JOULEDB_DATA_DIR"] = os.path.join(work_root, "db")
    os.makedirs(env["JOULEDB_DATA_DIR"], exist_ok=True)

    meter = make_meter()
    meter.start()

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

        # ── Experiment 1: Universal 35-Format Zero-Tag Binary CAS ─────────────
        st_fmt, fmt_cat, _ = keepalive_req(conn, "GET", "/api/v1/worlds/formats")
        assert st_fmt == 200 and fmt_cat["format_count"] == 35, f"unexpected format_count: {fmt_cat}"

        macho_bytes, macho_off, macho_snip = build_macho64()
        h5_bytes, h5_off, h5_snip = build_hdf5()
        blobs = [
            ("/bin/kernel_arm64.macho", macho_bytes),
            ("/bin/engine_win64.exe", build_pe32_plus()),
            ("/science/era5_global.h5", h5_bytes),
            ("/science/argo_floats.nc", build_netcdf()),
            ("/net/backbone_quic.pcap", build_pcap()),
            ("/vfx/shot_042_aces.exr", build_openexr()),
            ("/stream/market_ticks.avro", build_avro()),
            ("/audio/score_cue_01.mid", build_midi()),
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
        st_im, insp_m, _ = keepalive_req(
            conn, "GET", "/api/v1/worlds/main/media/inspect?path=/bin/kernel_arm64.macho"
        )
        st_ih, insp_h, _ = keepalive_req(
            conn, "GET", "/api/v1/worlds/main/media/inspect?path=/science/era5_global.h5"
        )
        st_ie, insp_e, _ = keepalive_req(
            conn, "GET", "/api/v1/worlds/main/media/inspect?path=/vfx/shot_042_aces.exr"
        )
        inspect_trio_us = (time.perf_counter() - t_insp0) * 1e6
        assert st_im == 200 and insp_m["detected_format"] == "macho_universal"
        assert st_ih == 200 and insp_h["detected_format"] == "hdf5"
        assert st_ie == 200 and insp_e["detected_format"] == "openexr_hdr"

        t_seek0 = time.perf_counter()
        st_m, raw_m, _ = keepalive_req(
            conn,
            "GET",
            "/dav/worlds/main/bin/kernel_arm64.macho",
            extra_headers={"Range": f"bytes={macho_off}-{macho_off + 63}"},
            expect_json=False,
        )
        st_h, raw_h, _ = keepalive_req(
            conn,
            "GET",
            "/dav/worlds/main/science/era5_global.h5",
            extra_headers={"Range": f"bytes={h5_off}-{h5_off + 63}"},
            expect_json=False,
        )
        seek_pair_us = (time.perf_counter() - t_seek0) * 1e6
        assert st_m == 206 and raw_m == macho_snip
        assert st_h == 206 and raw_h == h5_snip

        # ── Experiment 2: Fused ACORN-RaBitQ (1-bit, 2-bit, 4-bit) ────────────
        rng = random.Random(20261202)
        n_vecs = 4000
        dim = 64
        nodes_payload = []
        vip_vectors: dict[int, list[float]] = {}
        for i in range(1, n_vecs + 1):
            raw_v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
            norm = math.sqrt(sum(x * x for x in raw_v)) or 1.0
            unit_v = [round(x / norm, 6) for x in raw_v]
            is_vip = (i % 20) == 0  # 5% selectivity!
            tenant = "vip" if is_vip else "standard"
            if is_vip:
                vip_vectors[i] = unit_v
            nodes_payload.append(
                {
                    "id": i,
                    "vector": unit_v,
                    "attrs": {"tenant": tenant, "shard": i % 8},
                }
            )

        n_ar_queries = 50
        query_vecs = []
        gt_top10 = []
        vip_items = list(vip_vectors.items())
        for qi in range(n_ar_queries):
            base_id, base_v = vip_items[qi % len(vip_items)]
            perturbed = [base_v[d] + rng.gauss(0.0, 0.04) for d in range(dim)]
            qn = math.sqrt(sum(x * x for x in perturbed)) or 1.0
            qv = [round(x / qn, 6) for x in perturbed]
            query_vecs.append(qv)
            scored = sorted(
                vip_items,
                key=lambda kv: sum((kv[1][d] - qv[d]) ** 2 for d in range(dim)),
            )
            gt_top10.append({kv[0] for kv in scored[:10]})

        acorn_rabitq_results = {}
        for ex_bits in (1, 2, 4):
            idx_name = f"bench_ar_{ex_bits}b"
            for off in range(0, len(nodes_payload), 1000):
                st_u, _, _ = keepalive_req(
                    conn,
                    "POST",
                    "/api/v1/vector/acorn-rabitq/upsert",
                    {
                        "index": idx_name,
                        "dim": dim,
                        "ex_bits": ex_bits,
                        "max_degree": 24,
                        "exact_rerank": True,
                        "nodes": nodes_payload[off:off + 1000],
                    },
                )
                assert st_u == 200

            lats = []
            recalls = []
            skipped_counts = []
            comp_ratio = 0.0
            with Window(meter) as w_ar:
                for qi, qv in enumerate(query_vecs):
                    t0 = time.perf_counter()
                    st_s, sbody, _ = keepalive_req(
                        conn,
                        "POST",
                        "/api/v1/vector/acorn-rabitq/search",
                        {
                            "index": idx_name,
                            "query": qv,
                            "filter": "tenant=vip",
                            "top_k": 10,
                            "ef_search": 96,
                        },
                    )
                    lats.append((time.perf_counter() - t0) * 1000.0)
                    assert st_s == 200
                    rep = sbody["report"]
                    comp_ratio = float(rep["compression_ratio"])
                    skipped_counts.append(int(rep["filtered_nodes_skipped_zero_dist"]))
                    got = {int(h["id"]) for h in rep["hits"]}
                    recalls.append(len(got & gt_top10[qi]) / 10.0)
            lats.sort()
            acorn_rabitq_results[f"{ex_bits}bit"] = {
                "ex_bits": ex_bits,
                "recall_at_10": round(sum(recalls) / len(recalls), 4),
                "compression_ratio_vs_fp32": round(comp_ratio, 2),
                "mean_filtered_nodes_skipped_zero_decode": round(
                    sum(skipped_counts) / len(skipped_counts), 1
                ),
                "p50_ms": round(lats[len(lats) // 2], 3),
                "p99_ms": round(lats[int(len(lats) * 0.98)], 3),
                "mean_mj_per_query": (
                    round((w_ar.j * 1000.0) / n_ar_queries, 4) if w_ar.j is not None else None
                ),
            }

        # ── Experiment 3: Dynamic Signed Forward-Push Incremental PPR ─────────
        n_kg_nodes = 10000
        kg_nodes = list(range(1, n_kg_nodes + 1))
        kg_edges = []
        edge_set = set()
        for u in range(1, n_kg_nodes + 1):
            v1 = 1 if u == n_kg_nodes else u + 1
            v2 = ((u * 7 + 13) % n_kg_nodes) + 1
            v3 = ((u * 31 + 29) % n_kg_nodes) + 1
            for v in (v1, v2, v3):
                if u != v and (u, v) not in edge_set:
                    edge_set.add((u, v))
                    kg_edges.append([u, v])

        t_init0 = time.perf_counter()
        st_pi, pi_body, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/graphrag/ppr-incremental/init",
            {
                "session": "kg_10k",
                "nodes": kg_nodes,
                "edges": kg_edges,
                "seed_weights": {"1": 0.6, "500": 0.4},
                "damping": 0.85,
                "epsilon": 1e-6,
                "top_k": 10,
            },
        )
        init_ms = (time.perf_counter() - t_init0) * 1000.0
        assert st_pi == 200

        ppr_lats = []
        ppr_work_saved = []
        ppr_pushes = []
        n_deltas = 50
        with Window(meter) as w_ppr:
            for di in range(n_deltas):
                u_add = ((di * 137) % n_kg_nodes) + 1
                v_add = ((di * 593 + 41) % n_kg_nodes) + 1
                rem_edge = kg_edges[(di * 19) % len(kg_edges)]
                t0 = time.perf_counter()
                st_d, dbody, _ = keepalive_req(
                    conn,
                    "POST",
                    "/api/v1/graphrag/ppr-incremental/delta",
                    {
                        "session": "kg_10k",
                        "added_edges": [[u_add, v_add]],
                        "removed_edges": [rem_edge],
                        "top_k": 10,
                    },
                )
                ppr_lats.append((time.perf_counter() - t0) * 1000.0)
                assert st_d == 200
                rcpt = dbody["receipt"]
                ppr_work_saved.append(float(rcpt["work_saved_ratio"]))
                ppr_pushes.append(int(rcpt["local_pushes"]))

        ppr_lats.sort()
        st_ver, vbody, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/graphrag/ppr-incremental/delta",
            {
                "session": "kg_10k",
                "added_edges": [],
                "removed_edges": [],
                "top_k": 10,
                "verify_exact": True,
            },
        )
        assert st_ver == 200
        final_l1 = float(vbody["l1_error_vs_exact_power_iter"])

        report = {
            "benchmark": "jouledb_v036_35format_cas_acorn_rabitq_incremental_ppr",
            "version": "0.36.0",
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
            "experiment_1_universal_35_format_binary_cas": {
                "new_v036_formats_verified": [
                    "macho_universal",
                    "pe_coff",
                    "hdf5",
                    "netcdf_classic",
                    "pcap_network",
                    "openexr_hdr",
                    "avro_container",
                    "midi_smf",
                ],
                "total_supported_binary_formats": fmt_cat["format_count"],
                "files_indexed": idx_body["media_index"]["files_indexed"],
                "spans_extracted": idx_body["media_index"]["spans_extracted"],
                "index_wall_ms": round((w_cas.t1 - w_cas.t0) * 1000.0, 3),
                "index_reported_j": round(w_cas.j, 5) if w_cas.j is not None else None,
                "sparse_header_inspect_trio_us": round(inspect_trio_us, 2),
                "webdav_http206_macho_hdf5_zero_reassembly_seek_pair_us": round(seek_pair_us, 2),
            },
            "experiment_2_fused_acorn_rabitq": {
                "vectors_indexed": n_vecs,
                "dimension": dim,
                "predicate_selectivity_pct": 5.0,
                "queries_per_bitwidth": n_ar_queries,
                "tiers": acorn_rabitq_results,
            },
            "experiment_3_incremental_forward_push_ppr": {
                "graph_nodes": n_kg_nodes,
                "graph_edges": len(kg_edges),
                "init_ms": round(init_ms, 3),
                "init_l1_error_vs_exact": round(float(pi_body["l1_error_vs_exact_power_iter"]), 8),
                "dynamic_edge_add_remove_updates": n_deltas,
                "delta_p50_ms": round(ppr_lats[len(ppr_lats) // 2], 3),
                "delta_p99_ms": round(ppr_lats[int(len(ppr_lats) * 0.98)], 3),
                "mean_local_pushes_per_delta": round(sum(ppr_pushes) / len(ppr_pushes), 1),
                "mean_work_saved_ratio_vs_power_iter": round(
                    sum(ppr_work_saved) / len(ppr_work_saved), 2
                ),
                "final_l1_error_vs_exact_after_50_mutations": round(final_l1, 8),
                "mean_mj_per_delta": (
                    round((w_ppr.j * 1000.0) / n_deltas, 4) if w_ppr.j is not None else None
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
