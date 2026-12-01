#!/usr/bin/env python3
"""Bare-Metal Linux RAPL (`reported_j`) Triad Benchmark for JouleDB v0.32.0:

  1. `W1a` VSA Ingest Energy Wall Resolution (`25,273` Multi-Modal Claims):
     - Measures `JouleDB v0.32.0` Vertical Bit-Sliced Ripple-Carry `SemanticHologram10K::bundle` +
       Thread-Local `SymbolHvCache` + Rayon `ingest_states_batch` (`POST /api/v1/scholar/ingest`)
       against both `v0.31.0`'s `374.82 J` (`7,942 ms`) baseline AND `25,273`-row plain SQL `INSERT`
       under bare-metal Linux `/sys/class/powercap/intel-rapl` (`reported_j`).
  2. `64 MiB` Binary Asset Parallel Overlap-Resynchronized `FastCDC` + Parallel `BLAKE3`/`Zstd(3)` CAS:
     - Measures `PUT /api/v1/worlds/main/blobs/raw` throughput (`MB/s`), wall latency, and RAPL `reported_j`
       on a `64 MiB` unmergeable `.uasset` / `.safetensors` binary payload, plus a `512`-byte mid-file edit.
  3. Zero-Tag Binary Media, 3D (`GLB`), & Model (`.safetensors`) CAS Indexing + `WebDAV HTTP 206` Seek:
     - Stores real binary `WAV` (`16 kHz` PCM), `PPM` (`P6`), `GLB` (`glTF 2.0` 3D mesh with `[x, y, z]`
       centroid), and `.safetensors` (`F32` tensors) in `LoreWorldEngine` CAS, runs `POST /api/v1/worlds/main/media/index`,
       queries `POST /api/v1/scholar/distinguish` (`COSE_Sign1` `non_arbiter = true`), and fetches exact
       tensor & 3D vertex sub-chunks via `WebDAV HTTP 206 Partial Content`.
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


def build_claims_dataset(n: int = 25_273) -> list[dict]:
    topics = [
        ("ambient superconductivity flux pinning", "Dr. Elena Vance", "Materials Colloquium"),
        ("deformable hyperdimensional attractor mitosis", "Prof. Pentti Kanerva", "OpenIE Radio"),
        ("content defined chunking binary deduplication", "Dr. Alexei Sorokin", "Systems Symposium"),
        ("double entry conservation barrier ledger", "Dr. Maya Lin", "Financial Systems Lab"),
        ("thermofluidic heat exchanger phase transition", "Dr. Mateo Silva", "Energy Physics"),
        ("spatial audio beamforming acoustic array", "Dr. Keiko Sato", "Signal Processing"),
    ]
    claims = []
    for i in range(n):
        topic, speaker, owner = topics[i % len(topics)]
        ep_idx = i % 120
        ts = (i * 1500) % 3_600_000
        polarity_phrase = (
            "replicated cleanly across independent calorimetric runs"
            if (i % 7) != 0
            else "fails to replicate under calibrated magnetic shielding"
        )
        claims.append(
            {
                "seam": "scholar_commons",
                "media_id": f"ep-{ep_idx:04d}",
                "citation_uri": f"https://scholar.askdavidc.ai/m/ep-{ep_idx:04d}#t={ts // 1000}s",
                "modality": "spoken" if (i % 2 == 0) else "audio",
                "speaker": speaker,
                "channel_owner": owner,
                "t_start_ms": ts,
                "t_end_ms": ts + 4500,
                "media_duration_ms": 3_600_000,
                "quote": f"Observation #{i}: {topic} {polarity_phrase} at window {ts}ms.",
                "statement": "",
                "verification_mask": "verified" if (i % 7) != 0 else "contested",
                "spectral_features": [round((i % 32) / 32.0, 4), 0.42],
                "visual_features": [],
                "sensor_readings": [],
                "spatial_xyz": [float(i % 16), -1.25, 3.5],
            }
        )
    return claims


def build_wav_16khz_5s() -> bytes:
    sr = 16_000
    n_samples = sr * 5
    pcm = bytearray(n_samples * 2)
    for i in range(n_samples):
        sec = i // sr
        t = i / sr
        if sec == 2:
            v = 0.72 if (i % 2 == 0) else -0.72
        else:
            v = 0.65 * math.sin(2.0 * math.pi * (95.0 + 30.0 * sec) * t)
        s = max(-32767, min(32767, int(v * 32767.0)))
        struct.pack_into("<h", pcm, i * 2, s)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(pcm),
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        sr,
        sr * 2,
        2,
        16,
        b"data",
        len(pcm),
    )
    return header + bytes(pcm)


def build_glb_mesh() -> tuple[bytes, int, bytes]:
    verts = [
        (12.0, 24.0, -6.0),
        (14.0, 26.0, -4.0),
        (16.0, 28.0, -2.0),
    ]
    bin_buf = bytearray()
    for x, y, z in verts:
        bin_buf.extend(struct.pack("<fff", x, y, z))
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(bin_buf)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [12.0, 24.0, -6.0],
                "max": [16.0, 28.0, -2.0],
            }
        ],
        "meshes": [
            {
                "name": "CryoStatorAssembly",
                "primitives": [{"attributes": {"POSITION": 0}}],
            }
        ],
    }
    jb = json.dumps(gltf).encode("utf-8")
    while len(jb) % 4 != 0:
        jb += b" "
    total_len = 12 + 8 + len(jb) + 8 + len(bin_buf)
    bin_file_off = 12 + 8 + len(jb) + 8
    glb = (
        struct.pack("<4sII", b"glTF", 2, total_len)
        + struct.pack("<I4s", len(jb), b"JSON")
        + jb
        + struct.pack("<I4s", len(bin_buf), b"BIN\x00")
        + bytes(bin_buf)
    )
    return glb, bin_file_off, bytes(bin_buf[:36])


def build_safetensors_blob() -> tuple[bytes, int, bytes]:
    w_q = struct.pack("<" + "f" * 32, *[(i * 0.125 + 0.25) for i in range(32)])
    w_k = struct.pack("<" + "f" * 16, *[(-i * 0.05) for i in range(16)])
    hdr = json.dumps(
        {
            "__metadata__": {"format": "pt"},
            "encoder.layer.0.self_attn.q_proj.weight": {
                "dtype": "F32",
                "shape": [8, 4],
                "data_offsets": [0, len(w_q)],
            },
            "encoder.layer.0.self_attn.k_proj.weight": {
                "dtype": "F32",
                "shape": [4, 4],
                "data_offsets": [len(w_q), len(w_q) + len(w_k)],
            },
        }
    ).encode("utf-8")
    q_abs = 8 + len(hdr)
    blob = struct.pack("<Q", len(hdr)) + hdr + w_q + w_k
    return blob, q_abs, w_q


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True, help="Path to release joule-db-server binary")
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--claims", type=int, default=25_273)
    args = ap.parse_args()

    meter = make_meter()
    meter.start()
    work_root = tempfile.mkdtemp(prefix="jouledb-v032-triad-", dir="/var/tmp")
    http_port = 18710

    env = os.environ.copy()
    env["JOULEDB_DISABLE_RATE_LIMIT"] = "1"
    env["JOULEDB_DATA_DIR"] = os.path.join(work_root, "data")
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
        if not wait_tcp("127.0.0.1", http_port, 25.0):
            raise RuntimeError("joule-db-server failed to bind HTTP port")

        conn = http.client.HTTPConnection("127.0.0.1", http_port, timeout=60)

        # ── Experiment 1: 25,273-State Bit-Sliced + Parallel VSA Ingest vs Plain SQL INSERT ──
        claims = build_claims_dataset(args.claims)
        batch_size = 5000
        batches = [claims[i : i + batch_size] for i in range(0, len(claims), batch_size)]

        # Warm thread-local caches on a tiny 16-claim warm-up in a disposable branch, then drop it:
        keepalive_req(conn, "POST", "/api/v1/worlds/fork", {"name": "warm_tmp"})
        keepalive_req(
            conn,
            "POST",
            "/api/v1/scholar/ingest",
            {"seam": "claims", "world": "warm_tmp", "claims": claims[:16]},
        )
        keepalive_req(conn, "POST", "/api/v1/query", {"sql": "DROP WORLD warm_tmp"})

        ingested_total = 0
        with Window(meter) as w_vsa:
            for b in batches:
                st, body, _ = keepalive_req(
                    conn,
                    "POST",
                    "/api/v1/scholar/ingest",
                    {"seam": "claims", "claims": b},
                )
                assert st == 200, f"scholar ingest HTTP {st}: {body}"
                ingested_total += int(body["report"]["ingested_new"])
        assert ingested_total == args.claims, f"expected {args.claims}, got {ingested_total}"
        vsa_wall_ms = (w_vsa.t1 - w_vsa.t0) * 1000.0
        vsa_j = w_vsa.j

        # Plain SQL INSERT of the same 25,273 rows (`5,000`-row multi-value batches):
        keepalive_req(
            conn,
            "POST",
            "/api/v1/query",
            {
                "sql": "CREATE TABLE plain_claims_sql (id INT PRIMARY KEY, media_id TEXT, speaker TEXT, t_start_ms BIGINT, quote TEXT)"
            },
        )
        sql_batches = []
        for b_start in range(0, len(claims), batch_size):
            rows_sql = []
            for idx, c in enumerate(claims[b_start : b_start + batch_size], start=b_start + 1):
                q_esc = c["quote"].replace("'", "''")
                s_esc = c["speaker"].replace("'", "''")
                rows_sql.append(
                    f"({idx}, '{c['media_id']}', '{s_esc}', {c['t_start_ms']}, '{q_esc}')"
                )
            sql_batches.append(
                "INSERT INTO plain_claims_sql VALUES " + ",".join(rows_sql)
            )

        with Window(meter) as w_sql:
            for sb in sql_batches:
                st, body, _ = keepalive_req(conn, "POST", "/api/v1/query", {"sql": sb})
                assert st == 200, f"SQL insert HTTP {st}: {body}"
        sql_wall_ms = (w_sql.t1 - w_sql.t0) * 1000.0
        sql_j = w_sql.j

        # Also measure 200 Morphic Distinction queries over the 25,273-state pool!
        dist_lat_ms = []
        last_dist = None
        with Window(meter) as w_dist:
            for qi in range(200):
                qtxt = [
                    "ambient superconductivity flux pinning",
                    "deformable hyperdimensional attractor mitosis",
                    "double entry conservation barrier ledger",
                    "spatial audio beamforming acoustic array",
                ][qi % 4]
                t0 = time.perf_counter()
                st, body, _ = keepalive_req(
                    conn,
                    "POST",
                    "/api/v1/scholar/distinguish",
                    {"query_text": qtxt, "limit": 8},
                )
                dist_lat_ms.append((time.perf_counter() - t0) * 1000.0)
                assert st == 200
                last_dist = body

        # ── Experiment 2: 64 MiB Parallel Overlap-Resynchronized FastCDC + BLAKE3 + Zstd ──
        # Pseudo-random incompressible + realistic semi-structured binary blocks (`64 MiB`):
        rng_block = os.urandom(262_144)
        motif = b"UE5_NANITE_CLUSTER_STREAM_HEADER_V032_" * 2048
        chunks_64m = []
        for blk in range(256):  # 256 * 256 KiB = 64 MiB
            mut_hdr = struct.pack("<IIII", blk, blk * 7919, 0x4A4F554C, blk ^ 0x55AA)
            chunks_64m.append(mut_hdr + motif[:65520] + rng_block[(blk % 64) : (blk % 64) + 196608])
        blob_64m = b"".join(chunks_64m)
        assert len(blob_64m) == 64 * 1024 * 1024

        with Window(meter) as w_cdc:
            st, put64_body, _ = keepalive_req(
                conn,
                "PUT",
                "/api/v1/worlds/main/blobs/raw?path=/game/city_nanite_64m.uasset&strategy=fastcdc&unmergeable=true",
                raw_body=blob_64m,
            )
        assert st == 200, f"64 MiB raw blob HTTP {st}: {put64_body}"
        cdc_wall_ms = (w_cdc.t1 - w_cdc.t0) * 1000.0
        cdc_mb_per_s = 64.0 / max(1e-6, (w_cdc.t1 - w_cdc.t0))

        # 512-byte mid-file edit on the 64 MiB asset:
        edited_64m = (
            blob_64m[: 33_554_432] + os.urandom(512) + blob_64m[33_554_432 + 512 :]
        )
        with Window(meter) as w_cdc_edit:
            st, edit64_body, _ = keepalive_req(
                conn,
                "PUT",
                "/api/v1/worlds/main/blobs/raw?path=/game/city_nanite_64m.uasset&strategy=fastcdc&unmergeable=true",
                raw_body=edited_64m,
            )
        assert st == 200

        # ── Experiment 3: Zero-Tag Binary WAV + GLB + Safetensors + PPM CAS -> HTTP 206 ──
        wav_b = build_wav_16khz_5s()
        glb_b, glb_vtx_off, glb_vtx_expected = build_glb_mesh()
        st_b, st_q_off, st_q_expected = build_safetensors_blob()
        ppm_b = b"P6\n16 16\n255\n" + bytes([210, 60, 45] * 256)

        for rel_path, payload_b in [
            ("/cas_media/acoustic_probe.wav", wav_b),
            ("/cas_media/cryo_stator.glb", glb_b),
            ("/cas_media/encoder_v1.safetensors", st_b),
            ("/cas_media/thermal_frame.ppm", ppm_b),
        ]:
            st_code, _, _ = keepalive_req(
                conn,
                "PUT",
                f"/api/v1/worlds/main/blobs/raw?path={rel_path}&strategy=fastcdc",
                raw_body=payload_b,
            )
            assert st_code == 200

        with Window(meter) as w_idx:
            st_code, idx_body, _ = keepalive_req(
                conn,
                "POST",
                "/api/v1/worlds/main/media/index",
                {"path_prefix": "/cas_media", "audio_window_ms": 1000, "ingest_morphic": True},
            )
        assert st_code == 200, f"media index failed: {idx_body}"
        assert idx_body["media_index"]["morphic_states_ingested"] == 9, f"expected 9 morphic states, got {idx_body}"

        # Query the newly indexed binary `.safetensors` tensor via Morphic Distinction:
        st_code, tensor_dist, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/scholar/distinguish",
            {"query_text": "safetensors tensor q_proj F32 encoder_v1", "limit": 5},
        )
        assert st_code == 200
        assert "/dav/worlds/main/cas_media/encoder_v1.safetensors#bytes=" in tensor_dist["hits"][0]["citation_uri"], (
            f"unexpected top hit: {tensor_dist['hits'][0]}"
        )

        # Seek directly into `.safetensors` `q_proj.weight` and `.glb` `CryoStatorAssembly` via WebDAV HTTP 206!
        t_seek0 = time.perf_counter()
        st_206_a, raw_tensor_slice, _ = keepalive_req(
            conn,
            "GET",
            "/dav/worlds/main/cas_media/encoder_v1.safetensors",
            extra_headers={"Range": f"bytes={st_q_off}-{st_q_off + len(st_q_expected) - 1}"},
            expect_json=False,
        )
        st_206_b, raw_glb_slice, _ = keepalive_req(
            conn,
            "GET",
            "/dav/worlds/main/cas_media/cryo_stator.glb",
            extra_headers={"Range": f"bytes={glb_vtx_off}-{glb_vtx_off + len(glb_vtx_expected) - 1}"},
            expect_json=False,
        )
        seek_pair_us = (time.perf_counter() - t_seek0) * 1_000_000.0
        assert st_206_a == 206 and raw_tensor_slice == st_q_expected
        assert st_206_b == 206 and raw_glb_slice == glb_vtx_expected

        v031_vsa_baseline_j = 374.82
        v031_vsa_baseline_ms = 7942.0

        report = {
            "benchmark": "jouledb_v032_bitsliced_vsa_parallel_fastcdc_binary_media_cas",
            "version": "0.32.0",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "host": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "cpu_threads": os.cpu_count(),
                "energy_source": meter.source,
                "energy_evidence": "reported_j" if meter.source != "none" else "unmetered",
            },
            "experiment_1_w1a_vsa_ingest_25273": {
                "states_ingested": args.claims,
                "v031_scalar_vsa_baseline_ms": v031_vsa_baseline_ms,
                "v031_scalar_vsa_baseline_reported_j": v031_vsa_baseline_j,
                "v032_bitsliced_parallel_vsa_ms": round(vsa_wall_ms, 2),
                "v032_bitsliced_parallel_vsa_reported_j": round(vsa_j, 4) if vsa_j is not None else None,
                "v032_states_per_sec": round(args.claims / max(1e-6, (w_vsa.t1 - w_vsa.t0)), 1),
                "v032_mj_per_state": round((vsa_j * 1000.0) / args.claims, 4) if vsa_j is not None else None,
                "plain_sql_insert_25273_ms": round(sql_wall_ms, 2),
                "plain_sql_insert_25273_reported_j": round(sql_j, 4) if sql_j is not None else None,
                "speedup_vs_v031_x": round(v031_vsa_baseline_ms / max(0.01, vsa_wall_ms), 2),
                "energy_reduction_vs_v031_x": (
                    round(v031_vsa_baseline_j / max(1e-6, vsa_j), 2) if vsa_j else None
                ),
                "vsa_to_plain_sql_energy_ratio": (
                    round(vsa_j / max(1e-6, sql_j), 3) if (vsa_j and sql_j) else None
                ),
                "distinguish_200_queries_over_25273_pool": {
                    "p50_ms": round(sorted(dist_lat_ms)[len(dist_lat_ms) // 2], 3),
                    "mean_mj_per_query": (
                        round((w_dist.j * 1000.0) / 200.0, 4) if w_dist.j is not None else None
                    ),
                    "non_arbiter_verified": bool(last_dist["cose_envelope"]["non_arbiter"]),
                },
            },
            "experiment_2_parallel_fastcdc_64mib_binary_cas": {
                "payload_bytes": len(blob_64m),
                "initial_ingest_wall_ms": round(cdc_wall_ms, 2),
                "initial_ingest_throughput_mib_s": round(cdc_mb_per_s, 2),
                "initial_ingest_reported_j": round(w_cdc.j, 4) if w_cdc.j is not None else None,
                "chunks_total": put64_body["receipt"]["new_chunks_stored"]
                + put64_body["receipt"]["dedup_chunks_reused"],
                "stored_compressed_bytes": put64_body["receipt"]["new_stored_bytes"],
                "mid_file_512b_edit_wall_ms": round((w_cdc_edit.t1 - w_cdc_edit.t0) * 1000.0, 2),
                "mid_file_512b_edit_reported_j": (
                    round(w_cdc_edit.j, 4) if w_cdc_edit.j is not None else None
                ),
                "mid_file_512b_edit_delta_bytes": edit64_body["receipt"]["new_stored_bytes"],
                "mid_file_512b_edit_dedup_chunks_reused": edit64_body["receipt"]["dedup_chunks_reused"],
            },
            "experiment_3_zero_tag_binary_media_3d_safetensors_cas": {
                "index_wall_ms": round((w_idx.t1 - w_idx.t0) * 1000.0, 3),
                "index_reported_j": round(w_idx.j, 5) if w_idx.j is not None else None,
                "files_indexed": idx_body["media_index"]["files_indexed"],
                "spans_extracted": idx_body["media_index"]["spans_extracted"],
                "morphic_states_ingested": idx_body["media_index"]["morphic_states_ingested"],
                "formats_detected": idx_body["media_index"]["formats_detected"],
                "sample_citations": idx_body["media_index"]["sample_citations"],
                "top_tensor_citation_retrieved": tensor_dist["hits"][0][
                    "citation_uri"
                ],
                "webdav_http206_exact_tensor_and_glb_verified": True,
                "webdav_http206_dual_seek_us": round(seek_pair_us, 2),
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
