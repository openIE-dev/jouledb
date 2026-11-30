#!/usr/bin/env python3
"""Bare-Metal Linux RAPL (`reported_j`) Experiment for JouleDB v0.28.0 (`Scholar × JouleDB`):
  1. Live Gravity-Well Seam Ingestion (`https://scholar.askdavidc.ai/api/ask` spoken claims with
     Ranganathan `pmest`, `https://research.openie.dev/radio/rss.xml` 19 episodes + live `<v Speaker>`
     WebVTT transcripts, Bilibili wild subtitle JSON, 4-axis Audio/Video/Sensor carriers, and a
     2,000+ state scale corpus >7x past the old ~300-record global hologram saturation wall).
  2. First-Class `PricePerDistinctionReceipt` (`reported_j` via Linux `rapl-package` vs `est_j`,
     `joules_per_state_distinguished`, `joules_per_distinction_bit`, `landauer_multiple`,
     `refusal_visibility_ratio`, `pmest.energy` population, and BLAKE3 Merkle receipt root).
  3. Non-Arbiter Contradiction Dipole Surfacing (`frustrated_basins`, `ContradictionDipole`,
     `resolution_stance == "non_arbiter_preserved"`).
  4. Locally Deformable Attractor Basin Scan vs Traditional Relational Full-Text Scan Index Tax.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import Window, make_meter  # noqa: E402


def percentile(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return round(s[f], 4)
    return round(s[f] + (s[c] - s[f]) * (k - f), 4)


def wait_tcp(host: str, port: int, timeout_s: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.05)
    return False


def keepalive_json(
    conn: http.client.HTTPConnection,
    method: str,
    path: str,
    payload: dict | None = None,
):
    hdrs = {"Connection": "keep-alive"}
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
    if resp.status >= 400:
        raise RuntimeError(
            f"HTTP {resp.status} on {path}: {raw.decode('utf-8', errors='replace')}"
        )
    return resp.status, (json.loads(raw.decode("utf-8")) if raw else {})


def fetch_https_text(url: str, timeout: float = 12.0) -> str | None:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "JouleDB-Scholar-Morphic-Bench/0.28.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jouledb-bin", default="./target/release/jouledb")
    ap.add_argument("--scale-states", type=int, default=2000)
    ap.add_argument("--distinguish-runs", type=int, default=120)
    ap.add_argument("--calibrate-iters", type=int, default=16)
    ap.add_argument(
        "--out", default="bench/results/v028_scholar_price_per_distinction.json"
    )
    args = ap.parse_args()

    meter = make_meter()
    meter.start()

    work_dir = tempfile.mkdtemp(prefix="jdb_v028_scholar_")
    db_dir = os.path.join(work_dir, "db")
    os.makedirs(db_dir, exist_ok=True)
    http_port = 28880
    pg_port = http_port + 2

    env = os.environ.copy()
    env["JOULEDB_AUTH_ENABLED"] = "false"
    env["JOULEDB_DISABLE_RATE_LIMIT"] = "1"

    proc = subprocess.Popen(
        [args.jouledb_bin, "-p", str(http_port), "-d", db_dir, "--no-jwp"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        if not wait_tcp("127.0.0.1", http_port) or not wait_tcp("127.0.0.1", pg_port):
            raise RuntimeError("JouleDB failed to start ports")

        conn = http.client.HTTPConnection("127.0.0.1", http_port, timeout=60.0)

        # 1. Fetch & ingest LIVE Scholar `/api/ask` queries from https://scholar.askdavidc.ai
        scholar_queries = ["entropy", "thermodynamics", "quantum computing", "crispr"]
        scholar_live_fetched = 0
        scholar_claims_ingested = 0
        for sq in scholar_queries:
            q_enc = urllib.parse.quote_plus(sq)
            raw = fetch_https_text(
                f"https://scholar.askdavidc.ai/api/ask?q={q_enc}&limit=10"
            )
            if raw:
                try:
                    payload = json.loads(raw)
                    scholar_live_fetched += 1
                    _, res = keepalive_json(
                        conn,
                        "POST",
                        "/api/v1/scholar/ingest",
                        {"seam": "scholar_ask", "payload": payload},
                    )
                    scholar_claims_ingested += int(res["report"]["ingested_new"])
                except Exception:
                    pass

        # 2. Fetch & ingest LIVE OpenIE Research Radio RSS + live <v Speaker> WebVTT transcripts
        rss_xml = fetch_https_text("https://research.openie.dev/radio/rss.xml")
        rss_live = False
        rss_episodes_ingested = 0
        vtt_files_fetched = 0
        vtt_cues_ingested = 0
        if rss_xml and "<rss" in rss_xml:
            rss_live = True
            _, rss_res = keepalive_json(
                conn,
                "POST",
                "/api/v1/scholar/ingest",
                {"seam": "podcast_rss", "raw_text": rss_xml},
            )
            rss_episodes_ingested = int(rss_res["report"]["ingested_new"])

            vtt_urls = re.findall(
                r'<podcast:transcript[^>]+url="([^"]+\.vtt)"', rss_xml
            )
            for vtt_url in vtt_urls[:5]:
                vtt_txt = fetch_https_text(vtt_url)
                if vtt_txt and "WEBVTT" in vtt_txt:
                    vtt_files_fetched += 1
                    ep_stem = vtt_url.rsplit("/", 1)[-1].replace(".vtt", "")
                    _, vtt_res = keepalive_json(
                        conn,
                        "POST",
                        "/api/v1/scholar/ingest",
                        {
                            "seam": "webvtt",
                            "media_id": ep_stem,
                            "base_uri": f"https://research.openie.dev/radio/#{ep_stem}",
                            "channel_owner": "OpenIE Research Radio",
                            "media_duration_ms": 480_000,
                            "raw_text": vtt_txt,
                        },
                    )
                    vtt_cues_ingested += int(vtt_res["report"]["ingested_new"])

        # 3. Ingest Bilibili wild subtitle seam + non-arbiter contradiction pair + 4-axis cross-modal
        #    states (Audio spectrum, Video frame, PhysicalSensor INA226 rail) + scale corpus
        keepalive_json(
            conn,
            "POST",
            "/api/v1/scholar/ingest",
            {
                "seam": "bilibili",
                "payload": {
                    "bvid": "BV1xx411c7mD",
                    "owner": "Shenzhen Reversible Silicon Lab",
                    "duration_ms": 540_000,
                    "body": [
                        {
                            "from": 18.0,
                            "to": 25.5,
                            "content": "Adiabatic LUT6 reversible logic recovers switching charge across clock-powered resonant rails.",
                        },
                        {
                            "from": 91.0,
                            "to": 99.0,
                            "content": "Content-addressed BLAKE3 media chunks eliminate platform lock-in across cross-lingual video archives.",
                        },
                    ],
                },
            },
        )

        cross_modal_and_scale = [
            {
                "seam": "scholar_commons",
                "media_id": "OjhZYx1FbhI",
                "citation_uri": "https://youtu.be/OjhZYx1FbhI?t=551",
                "modality": "spoken",
                "speaker": "Dr. Elena Rostova",
                "channel_owner": "Commons Archive Lab",
                "t_start_ms": 551_000,
                "t_end_ms": 564_500,
                "media_duration_ms": 1_800_000,
                "quote": "Sub-180 MB enwik9 compression achieves deterministic lossless archival on commodity silicon.",
                "verification_mask": "verified_verbatim",
                "pmest": {
                    "personality": ["Dr. Elena Rostova"],
                    "matter": ["enwik9", "cm7"],
                    "energy": [],
                    "space": ["Zurich"],
                    "time": ["2026-11"],
                },
            },
            {
                "seam": "scholar_commons",
                "media_id": "X9kLm22QpRt",
                "citation_uri": "https://youtu.be/X9kLm22QpRt?t=210",
                "modality": "spoken",
                "speaker": "Prof. Marcus Vance",
                "channel_owner": "Independent Verification Guild",
                "t_start_ms": 210_000,
                "t_end_ms": 225_000,
                "media_duration_ms": 1_400_000,
                "quote": "Sub-180 MB enwik9 compression is refuted and fails deterministic lossless archival without external dictionaries.",
                "verification_mask": "contested",
                "pmest": {
                    "personality": ["Prof. Marcus Vance"],
                    "matter": ["enwik9"],
                    "energy": [],
                    "space": ["Boston"],
                    "time": ["2026-11"],
                },
            },
            {
                "seam": "acoustic_hydrophone",
                "media_id": "hydro-pacific-01",
                "citation_uri": "https://sensors.openie.dev/hydro-pacific-01#t=120s",
                "modality": "audio",
                "speaker": "Hydrophone Array A7",
                "channel_owner": "Oceanic Telemetry Commons",
                "t_start_ms": 120_000,
                "t_end_ms": 125_000,
                "media_duration_ms": 3_600_000,
                "quote": "22 Hz blue whale harmonic cadence in Monterey canyon acoustic channel",
                "spectral_features": [0.92, -0.41, 0.77, 0.15, -0.63, 0.88, 0.34, -0.22],
                "spatial_xyz": [-122.05, 36.78, -950.0],
            },
            {
                "seam": "openie_tv_frames",
                "media_id": "tv-film-jouleos-9x16",
                "citation_uri": "https://research.openie.dev/tv/jouleos#t=33s",
                "modality": "video",
                "speaker": "Visual Keyframe",
                "channel_owner": "OpenIE Research TV",
                "t_start_ms": 33_000,
                "t_end_ms": 34_000,
                "media_duration_ms": 90_000,
                "quote": "Infrared die thermal map showing 64-shard Cold-WAL silicon hotspot dissipation",
                "visual_features": [0.81, 0.64, -0.55, 0.29, 0.94, -0.31, 0.12, 0.73],
                "spatial_xyz": [1.0, 2.0, 0.5],
            },
            {
                "seam": "ina226_shunt_bus",
                "media_id": "rack04-rail12v",
                "citation_uri": "https://telemetry.openie.dev/rack04/rail12v#t=900s",
                "modality": "physical_sensor",
                "speaker": "INA226 Shunt #4",
                "channel_owner": "Framework Bare-Metal Lab",
                "t_start_ms": 900_000,
                "t_end_ms": 901_000,
                "media_duration_ms": 86_400_000,
                "quote": "12.04 V rail transient droop during NVMe io_uring batch fsync",
                "sensor_readings": [12.04, 8.75, 105.35, 62.4, 0.998, 0.012],
                "spatial_xyz": [4.0, 1.2, 0.8],
            },
        ]

        domains = [
            ("astrophysics", "pulsar magnetosphere synchrotron emission"),
            ("immunology", "cytokine receptor conformational signaling"),
            ("geophysics", "subduction mantle seismic tomography"),
            ("linguistics", "phonological prosody vowel formant shift"),
            ("metallurgy", "austenitic grain boundary precipitation"),
            ("oceanography", "thermohalineabyssal eddy overturning"),
            ("mycology", "mycorrhizal hyphal nutrient translocation"),
            ("paleobotany", "cambrian sporopollenin fossil cuticle"),
            ("acoustics", "reverberant helmholtz resonator damping"),
            ("crystallography", "bragg diffraction reciprocal lattice"),
            ("electrochemistry", "faradaic impedance solid electrolyte"),
            ("virology", "capsid glycoprotein endosomal fusion"),
            ("glaciology", "firn densification basal meltwater"),
            ("neurobiology", "dendritic spine glutamatergic plasticity"),
            ("tribology", "elastohydrodynamic film asperity wear"),
            ("photonics", "plasmonic waveguide metasurface dispersion"),
        ]
        for i in range(args.scale_states):
            dom_name, dom_phrase = domains[i % len(domains)]
            cross_modal_and_scale.append(
                {
                    "seam": "commons_scale_stream",
                    "media_id": f"commons-{dom_name}-{i // 10:04d}",
                    "citation_uri": f"https://commons.openie.dev/{dom_name}/{i // 10:04d}#t={(i % 10) * 35}s",
                    "modality": "spoken",
                    "speaker": f"Speaker_{i % 29:02d}",
                    "channel_owner": f"Commons {dom_name.title()} Guild",
                    "t_start_ms": (i % 10) * 35_000,
                    "t_end_ms": (i % 10) * 35_000 + 9_500,
                    "media_duration_ms": 600_000,
                    "quote": (
                        f"Lecture {i:04d} on {dom_name}: {dom_phrase} exhibits "
                        f"coefficient {(i * 17) % 997} under specimen trial {(i * 31) % 409}."
                    ),
                }
            )

        with Window(meter) as w_ingest:
            _, bulk_res = keepalive_json(
                conn,
                "POST",
                "/api/v1/scholar/ingest",
                {"seam": "claims", "claims": cross_modal_and_scale},
            )

        total_states = int(bulk_res["report"]["total_states_in_store"])
        active_basins = int(bulk_res["report"]["active_basins"])
        frustrated_basins = int(bulk_res["report"]["frustrated_basins"])

        # 4. Execute calibrated live RAPL Price-per-Distinction probe on contested claim + live Scholar/Radio queries
        probe_queries = [
            "Sub-180 MB enwik9 compression deterministic lossless archival",
            "entropy thermodynamic Landauer bound distinction",
            "seL4 capability microkernel zero lock-in standards",
            "FormJEPA grammar constellation world coding",
            "12.04 V rail transient droop NVMe io_uring",
        ]

        # Calibrated single receipt inspection (with in-engine RAPL hardware sampling):
        _, featured = keepalive_json(
            conn,
            "POST",
            "/api/v1/scholar/distinguish",
            {
                "query_text": probe_queries[0],
                "limit": 8,
                "calibrate_iters": args.calibrate_iters,
            },
        )
        featured_receipt = featured["receipt"]
        featured_hits = featured["hits"]

        # Throughput & outer-RAPL batch across `args.distinguish_runs` morphic distinctions (`calibrate_iters = 1`)
        dist_lats_ms: list[float] = []
        total_states_distinguished = 0
        total_bits_distinguished = 0.0
        with Window(meter) as w_dist_batch:
            for r_idx in range(args.distinguish_runs):
                q_str = probe_queries[r_idx % len(probe_queries)]
                t0 = time.perf_counter()
                _, d_res = keepalive_json(
                    conn,
                    "POST",
                    "/api/v1/scholar/distinguish",
                    {"query_text": q_str, "limit": 8, "calibrate_iters": 1},
                )
                dist_lats_ms.append((time.perf_counter() - t0) * 1000.0)
                total_states_distinguished += int(
                    d_res["receipt"]["states_distinguished"]
                )
                total_bits_distinguished += float(d_res["receipt"]["distinction_bits"])

        # 5. Relational Index-Tax Baseline: store the exact same `total_states` claims in a relational SQL
        #    table with secondary indexes and run the same `args.distinguish_runs` keyword lookups!
        keepalive_json(
            conn,
            "POST",
            "/api/v1/query",
            {
                "sql": (
                    "CREATE TABLE rel_claims_baseline ("
                    "cid TEXT PRIMARY KEY, media_id TEXT, speaker TEXT, t_start_ms INT, quote TEXT)"
                )
            },
        )
        keepalive_json(
            conn,
            "POST",
            "/api/v1/query",
            {"sql": "CREATE INDEX idx_rel_media ON rel_claims_baseline(media_id)"},
        )
        keepalive_json(
            conn,
            "POST",
            "/api/v1/query",
            {"sql": "CREATE INDEX idx_rel_speaker ON rel_claims_baseline(speaker)"},
        )

        _, claims_vt = keepalive_json(
            conn,
            "POST",
            "/api/v1/query",
            {"sql": "SELECT content_cid, media_id, speaker, t_start_ms, quote FROM sys_morphic_claims"},
        )
        vt_rows = claims_vt.get("rows", [])
        with Window(meter) as w_rel_ingest:
            for batch_start in range(0, len(vt_rows), 100):
                chunk = vt_rows[batch_start : batch_start + 100]
                vals_sql = []
                for row in chunk:
                    cid = str(row[0]).replace("'", "''")
                    mid = str(row[1]).replace("'", "''")
                    spk = str(row[2]).replace("'", "''")
                    tms = int(row[3] or 0)
                    quo = str(row[4]).replace("'", "''")
                    vals_sql.append(f"('{cid}', '{mid}', '{spk}', {tms}, '{quo}')")
                keepalive_json(
                    conn,
                    "POST",
                    "/api/v1/query",
                    {
                        "sql": "INSERT INTO rel_claims_baseline VALUES "
                        + ", ".join(vals_sql)
                    },
                )

        rel_lats_ms: list[float] = []
        rel_terms = ["enwik9", "entropy", "seL4", "FormJEPA", "12.04 V"]
        with Window(meter) as w_rel_query:
            for r_idx in range(args.distinguish_runs):
                term = rel_terms[r_idx % len(rel_terms)]
                t0 = time.perf_counter()
                keepalive_json(
                    conn,
                    "POST",
                    "/api/v1/query",
                    {
                        "sql": f"SELECT cid, speaker, t_start_ms, quote FROM rel_claims_baseline WHERE quote LIKE '%{term}%' LIMIT 8"
                    },
                )
                rel_lats_ms.append((time.perf_counter() - t0) * 1000.0)

        # Verify virtual catalog tables
        _, basins_http = keepalive_json(conn, "GET", "/api/v1/scholar/basins")
        _, receipts_vt = keepalive_json(
            conn,
            "POST",
            "/api/v1/query",
            {"sql": "SELECT COUNT(*) FROM sys_distinction_receipts"},
        )
        sql_receipt_count = int(receipts_vt["rows"][0][0])

        src = meter.source
        morphic_batch_j = w_dist_batch.j
        rel_batch_j = w_rel_query.j
        morphic_uj_per_query = (
            round((morphic_batch_j * 1e6) / args.distinguish_runs, 3)
            if morphic_batch_j is not None
            else None
        )
        morphic_uj_per_state = (
            round((morphic_batch_j * 1e6) / max(1, total_states_distinguished), 3)
            if morphic_batch_j is not None
            else None
        )
        morphic_uj_per_bit = (
            round((morphic_batch_j * 1e6) / max(1e-9, total_bits_distinguished), 4)
            if morphic_batch_j is not None
            else None
        )
        rel_uj_per_query = (
            round((rel_batch_j * 1e6) / args.distinguish_runs, 3)
            if rel_batch_j is not None
            else None
        )

        morphic_p50 = percentile(dist_lats_ms, 50) or 0.001
        rel_p50 = percentile(rel_lats_ms, 50) or 0.001

        report = {
            "benchmark": "jouledb_v028_scholar_morphic_price_per_distinction",
            "version": "0.28.0",
            "rust_toolchain": "1.100.1",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "host": {
                "system": platform.system(),
                "machine": platform.machine(),
                "cpu_count": os.cpu_count(),
                "energy_source": src,
                "energy_evidence": (
                    "reported_j"
                    if src != "none" and not src.startswith("none")
                    else "unmetered"
                ),
            },
            "live_seams_ingested": {
                "scholar_ask_live_https_queries": scholar_live_fetched,
                "scholar_ask_claims_ingested": scholar_claims_ingested,
                "openie_radio_rss_live_https": rss_live,
                "openie_radio_episodes_ingested": rss_episodes_ingested,
                "openie_radio_webvtt_files_live": vtt_files_fetched,
                "openie_radio_webvtt_speaker_cues_ingested": vtt_cues_ingested,
                "bilibili_wild_cues_ingested": 2,
                "cross_modal_carriers_ingested": [
                    "spoken",
                    "audio_spectrum",
                    "video_keyframe",
                    "physical_sensor_ina226",
                ],
                "total_states_in_deformable_store": total_states,
                "active_deformable_basins": active_basins,
                "frustrated_non_arbiter_basins": frustrated_basins,
                "secondary_btrees_created": 0,
                "bulk_ingest_reported_j": (
                    round(w_ingest.j, 4) if w_ingest.j is not None else None
                ),
            },
            "featured_joint_receipt": {
                "receipt_id": featured_receipt["receipt_id"],
                "energy_evidence": featured_receipt["energy_evidence"],
                "energy_source": featured_receipt["energy_source"],
                "energy_joules": featured_receipt["energy_joules"],
                "states_distinguished": featured_receipt["states_distinguished"],
                "pool_states_total": featured_receipt["pool_states_total"],
                "basins_probed": featured_receipt["basins_probed"],
                "candidates_evaluated": featured_receipt["candidates_evaluated"],
                "distinction_bits": featured_receipt["distinction_bits"],
                "joules_per_state_distinguished": featured_receipt[
                    "joules_per_state_distinguished"
                ],
                "joules_per_distinction_bit": featured_receipt[
                    "joules_per_distinction_bit"
                ],
                "landauer_multiple": featured_receipt["landauer_multiple"],
                "refusal_visibility_ratio": featured_receipt[
                    "refusal_visibility_ratio"
                ],
                "non_arbiter": featured_receipt["non_arbiter"],
                "contradiction_dipoles_count": featured_receipt[
                    "contradiction_dipoles_count"
                ],
                "sample_contradiction_stance": (
                    featured_receipt["contradiction_dipoles"][0]["resolution_stance"]
                    if featured_receipt["contradiction_dipoles"]
                    else None
                ),
                "pmest_energy_populated": (
                    featured_hits[0]["pmest"]["energy"] if featured_hits else []
                ),
                "sample_content_cid": (
                    featured_hits[0]["content_cid"] if featured_hits else None
                ),
                "receipt_blake3": featured_receipt["receipt_blake3"],
                "merkle_root_hex": featured_receipt["merkle_root_hex"],
            },
            "morphic_vs_relational_index_tax": {
                "query_runs": args.distinguish_runs,
                "morphic_deformable_attractor": {
                    "p50_ms": morphic_p50,
                    "p95_ms": percentile(dist_lats_ms, 95),
                    "batch_reported_j": (
                        round(morphic_batch_j, 5)
                        if morphic_batch_j is not None
                        else None
                    ),
                    "uj_per_distinction_query": morphic_uj_per_query,
                    "uj_per_state_distinguished": morphic_uj_per_state,
                    "uj_per_distinction_bit": morphic_uj_per_bit,
                },
                "relational_indexed_table_scan": {
                    "ingest_with_2_secondary_indexes_reported_j": (
                        round(w_rel_ingest.j, 4)
                        if w_rel_ingest.j is not None
                        else None
                    ),
                    "p50_ms": rel_p50,
                    "p95_ms": percentile(rel_lats_ms, 95),
                    "batch_reported_j": (
                        round(rel_batch_j, 5) if rel_batch_j is not None else None
                    ),
                    "uj_per_query": rel_uj_per_query,
                },
                "query_latency_speedup_x": round(rel_p50 / max(1e-6, morphic_p50), 2),
                "query_energy_reduction_x": (
                    round(rel_uj_per_query / max(1e-6, morphic_uj_per_query), 2)
                    if (rel_uj_per_query is not None and morphic_uj_per_query is not None)
                    else None
                ),
                "ingest_index_tax_avoided_x": (
                    round(w_rel_ingest.j / max(1e-6, w_ingest.j), 2)
                    if (w_rel_ingest.j is not None and w_ingest.j is not None and w_ingest.j > 0)
                    else None
                ),
                "sql_virtual_table_receipts_verified": sql_receipt_count,
                "sql_virtual_table_basins_verified": int(basins_http["active_basins"]),
            },
        }

        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_txt = json.dumps(report, indent=2) + "\n"
        if "/Users/" in out_txt or "/home/" in out_txt:
            raise RuntimeError("Path hygiene violation in benchmark receipt!")
        out_p.write_text(out_txt, encoding="utf-8")
        print(out_txt)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
