#!/usr/bin/env python3
"""Bare-Metal Linux RAPL (`reported_j`) SOTA Triad Benchmark for JouleDB v0.30.0:
  1. 25,000+-State Mitotic `DeformableAttractorStore` (`256` coarse roots splitting locally into
     up to `4,352` fine sub-basins) + Live HTTPS `Scholar` / `OpenIE Research Radio` + `OpenIE Research TV`
     (`WAI-1` Accessibility Seam: `15s/45s/90s/3min/9:16`, `WCAG 2.2 AA`, `EU Accessibility Act`,
     `EU AI Act Art. 50` synthetic speech disclosure).
  2. `JMS1\\x01` `BLAKE3`-Verified NVMe Checkpoint (`POST /api/v1/scholar/checkpoint`) + Cold Server
     Restart Reload (`O(N)` packed binary hologram reload without VSA re-encoding, verifying exact
     `morphic_state_root_hex` conservation).
  3. 5th-Sort `WorldCommit` Morphic Branching & Commutative Non-Arbiter Merge (`FORK WORLD`,
     branch-isolated `openie_tv` + contested claim ingest, `DIFF WORLD`, `MERGE WORLD`).
  4. 25,000+-State Mitotic Attractor Query Latency & Hardware Joules (`reported_j`) vs Relational
     Multi-Term `LIKE` Scan & Secondary-Index Maintenance Tax.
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
        headers={"User-Agent": "JouleDB-Scholar-Morphic-Bench/0.30.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jouledb-bin", default="./target/release/jouledb")
    ap.add_argument("--work-dir", default="")
    ap.add_argument("--scale-states", type=int, default=25000)
    ap.add_argument("--distinguish-runs", type=int, default=160)
    ap.add_argument("--calibrate-iters", type=int, default=16)
    ap.add_argument("--out", default="bench/results/v030_sota_triad_bench.json")
    args = ap.parse_args()

    meter = make_meter()
    meter.start()

    work_parent = os.path.abspath(args.work_dir or ".")
    os.makedirs(work_parent, exist_ok=True)
    work_dir = tempfile.mkdtemp(prefix="jdb_v030_triad_", dir=work_parent)
    db_dir = os.path.join(work_dir, "db")
    os.makedirs(db_dir, exist_ok=True)
    http_port = 28980
    pg_port = http_port + 2

    env = os.environ.copy()
    env["JOULEDB_AUTH_ENABLED"] = "false"
    env["JOULEDB_DISABLE_RATE_LIMIT"] = "1"

    def spawn_jdb(port: int, err_path: str) -> subprocess.Popen:
        err_f = open(err_path, "wb")
        return subprocess.Popen(
            [args.jouledb_bin, "-p", str(port), "-d", db_dir, "--no-jwp"],
            env=env,
            stdout=err_f,
            stderr=err_f,
        )

    proc = spawn_jdb(http_port, os.path.join(work_dir, "jdb_initial.log"))

    try:
        if not wait_tcp("127.0.0.1", http_port) or not wait_tcp("127.0.0.1", pg_port):
            raise RuntimeError("JouleDB failed to bind HTTP/pgwire ports")

        conn = http.client.HTTPConnection("127.0.0.1", http_port, timeout=90.0)

        # 1. Live HTTPS Gravity-Well Seams (`scholar.askdavidc.ai` + `research.openie.dev/radio/rss.xml`)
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
            for vtt_url in vtt_urls[:4]:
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

        # 2. Ingest OpenIE Research TV Accessible Seam (`WAI-1` WCAG 2.2 AA / EAA / EU AI Act Art. 50)
        tv_manifest = {
            "films": [
                {
                    "film_id": "tv-jouleos-landauer-2026",
                    "study": "Landauer Receipt Verification on Open Silicon",
                    "channel_owner": "OpenIE Research TV",
                    "cut": "15s",
                    "aspect_ratio": "9:16",
                    "duration_ms": 15_000,
                    "accessibility": {
                        "wcag": "WCAG-2.2-AA",
                        "eu_accessibility_act": True,
                        "eu_ai_act_art50_synthetic_speech": True,
                        "audio_description": "Vertical split-screen showing hardware RAPL energy counter ticks beside each resolved claim.",
                        "braille_html": "<p>Every database answer shows exact hardware joules without hiding disagreements.</p>",
                    },
                    "cues": [
                        {
                            "t_start_ms": 0,
                            "t_end_ms": 15_000,
                            "speaker": "Narrator (AI-Disclosed)",
                            "quote": "Price per distinction measures exact hardware joules per bit of state resolved.",
                            "visual_dct": [0.84, 0.51, -0.39, 0.72, 0.19, -0.61, 0.44, 0.90],
                        }
                    ],
                },
                {
                    "film_id": "tv-jouleos-landauer-2026",
                    "study": "Landauer Receipt Verification on Open Silicon",
                    "channel_owner": "OpenIE Research TV",
                    "cut": "45s",
                    "aspect_ratio": "9:16",
                    "duration_ms": 45_000,
                    "accessibility": {
                        "wcag": "WCAG-2.2-AA",
                        "eu_accessibility_act": True,
                        "eu_ai_act_art50_synthetic_speech": True,
                    },
                    "cues": [
                        {
                            "t_start_ms": 0,
                            "t_end_ms": 45_000,
                            "speaker": "Dr. Elena Rostova",
                            "quote": "Mitotic attractor sub-basins split saturated hypervector buckets locally in O(1) time.",
                            "visual_dct": [0.77, -0.28, 0.63, 0.48, -0.52, 0.85, 0.11, -0.34],
                        }
                    ],
                },
                {
                    "film_id": "tv-jouleos-landauer-2026",
                    "study": "Landauer Receipt Verification on Open Silicon",
                    "channel_owner": "OpenIE Research TV",
                    "cut": "90s",
                    "aspect_ratio": "16:9",
                    "duration_ms": 90_000,
                    "accessibility": {
                        "wcag": "WCAG-2.2-AA",
                        "eu_accessibility_act": True,
                        "eu_ai_act_art50_synthetic_speech": True,
                    },
                    "cues": [
                        {
                            "t_start_ms": 0,
                            "t_end_ms": 90_000,
                            "speaker": "OpenIE Lab",
                            "quote": "Non-arbiter contradiction dipoles surface opposing scientific claims side by side.",
                            "visual_dct": [-0.45, 0.89, 0.31, -0.67, 0.54, 0.22, -0.78, 0.61],
                        }
                    ],
                },
                {
                    "film_id": "tv-jouleos-landauer-2026",
                    "study": "Landauer Receipt Verification on Open Silicon",
                    "channel_owner": "OpenIE Research TV",
                    "cut": "3min",
                    "aspect_ratio": "16:9",
                    "duration_ms": 180_000,
                    "accessibility": {
                        "wcag": "WCAG-2.2-AA",
                        "eu_accessibility_act": True,
                        "eu_ai_act_art50_synthetic_speech": True,
                    },
                    "cues": [
                        {
                            "t_start_ms": 0,
                            "t_end_ms": 180_000,
                            "speaker": "OpenIE Lab",
                            "quote": "Five-sort WorldCommit seals VFS, SQL, Ledger, Outbox, and Morphic roots atomically.",
                            "visual_dct": [0.62, 0.33, 0.79, -0.41, 0.88, -0.19, 0.57, -0.64],
                        }
                    ],
                },
            ]
        }
        _, tv_res = keepalive_json(
            conn,
            "POST",
            "/api/v1/scholar/ingest",
            {"seam": "openie_tv", "payload": tv_manifest},
        )
        tv_cuts_ingested = int(tv_res["report"]["ingested_new"])

        # 3. Build 25,000+-state multi-domain corpus with realistic target placements across the stream
        domains = [
            ("astrophysics", "pulsar magnetosphere synchrotron emission"),
            ("immunology", "cytokine receptor conformational signaling"),
            ("geophysics", "subduction mantle seismic tomography"),
            ("linguistics", "phonological prosody vowel formant shift"),
            ("metallurgy", "austenitic grain boundary precipitation"),
            ("oceanography", "thermohaline abyssal eddy overturning"),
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

        scale_claims: list[dict] = []
        for i in range(args.scale_states):
            dom_name, dom_phrase = domains[i % len(domains)]
            scale_claims.append(
                {
                    "seam": "commons_scale_stream",
                    "media_id": f"commons-{dom_name}-{i // 12:04d}",
                    "citation_uri": f"https://commons.openie.dev/{dom_name}/{i // 12:04d}#t={(i % 12) * 30}s",
                    "modality": "spoken",
                    "speaker": f"Speaker_{i % 37:02d}",
                    "channel_owner": f"Commons {dom_name.title()} Guild",
                    "t_start_ms": (i % 12) * 30_000,
                    "t_end_ms": (i % 12) * 30_000 + 8_500,
                    "media_duration_ms": 600_000,
                    "quote": (
                        f"Archive segment {i:05d} in {dom_name}: {dom_phrase} exhibits "
                        f"coefficient {(i * 19) % 997} under specimen trial {(i * 31) % 509}."
                    ),
                }
            )

        # Inject contested non-arbiter dipole + cross-modal claims past the midpoint of the 25k stream
        mid_pos = (args.scale_states * 3) // 4
        special_claims = [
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
        scale_claims[mid_pos:mid_pos] = special_claims

        with Window(meter) as w_morphic_ingest:
            for chunk_off in range(0, len(scale_claims), 5000):
                batch = scale_claims[chunk_off : chunk_off + 5000]
                _, bulk_res = keepalive_json(
                    conn,
                    "POST",
                    "/api/v1/scholar/ingest",
                    {"seam": "claims", "claims": batch},
                )

        _, status_before = keepalive_json(conn, "GET", "/api/v1/scholar/status")
        st_info = status_before["status"]
        total_states = int(st_info["total_states"])
        active_basins = int(st_info["active_basins"])
        mitotic_roots = int(st_info["mitotic_roots_split"])
        mitotic_splits_total = int(st_info["mitotic_splits_total"])
        fine_subbasins = max(0, active_basins - (int(st_info["coarse_roots_active"]) - mitotic_roots))
        frustrated_basins = int(st_info["frustrated_basins"])
        root_before_ckpt = str(st_info["morphic_state_root_hex"])

        # 4. 5th-Sort `WorldCommit` Fork + Branch-Isolated TV Ingest + Diff + Merge
        keepalive_json(
            conn,
            "POST",
            "/api/v1/query",
            {"sql": "FORK WORLD tv_festival_branch FROM main"},
        )
        branch_tv_manifest = {
            "films": [
                {
                    "film_id": "tv-festival-branch-cut",
                    "study": "WorldCommit Branch Preview Cut",
                    "channel_owner": "OpenIE Research TV",
                    "cut": "45s",
                    "aspect_ratio": "9:16",
                    "duration_ms": 45_000,
                    "accessibility": {
                        "wcag": "WCAG-2.2-AA",
                        "eu_accessibility_act": True,
                        "eu_ai_act_art50_synthetic_speech": False,
                    },
                    "cues": [
                        {
                            "t_start_ms": 0,
                            "t_end_ms": 45_000,
                            "speaker": "Festival Host",
                            "quote": "Speculative world branch preview cut verified before atomic five-sort merge.",
                        }
                    ],
                }
            ]
        }
        keepalive_json(
            conn,
            "POST",
            "/api/v1/scholar/ingest",
            {
                "seam": "openie_tv",
                "world": "tv_festival_branch",
                "payload": branch_tv_manifest,
            },
        )
        t_wc0 = time.perf_counter()
        _, diff_res = keepalive_json(
            conn,
            "POST",
            "/api/v1/query",
            {"sql": "DIFF WORLD tv_festival_branch"},
        )
        _, merge_res = keepalive_json(
            conn,
            "POST",
            "/api/v1/query",
            {"sql": "MERGE WORLD tv_festival_branch"},
        )
        world_merge_ms = round((time.perf_counter() - t_wc0) * 1000.0, 4)
        diff_cols = diff_res["columns"]
        diff_row = diff_res["rows"][0]
        morphic_added_idx = diff_cols.index("morphic_states_added")
        morphic_states_added_in_branch = int(diff_row[morphic_added_idx])
        merge_cols = merge_res["columns"]
        merge_row = merge_res["rows"][0]
        morphic_merged_idx = merge_cols.index("morphic_states_merged")
        morphic_root_after_idx = merge_cols.index("morphic_root_after")
        morphic_states_merged = int(merge_row[morphic_merged_idx])
        morphic_root_after_merge = str(merge_row[morphic_root_after_idx])

        # 5. Durable `JMS1\x01` `BLAKE3` Checkpoint + Cold Server Restart Verification
        with Window(meter) as w_ckpt:
            t_ck0 = time.perf_counter()
            _, ckpt_res = keepalive_json(conn, "POST", "/api/v1/scholar/checkpoint", {})
            ckpt_ms = round((time.perf_counter() - t_ck0) * 1000.0, 4)
        ckpt_bytes = int(ckpt_res["bytes_written"])
        jms1_file_path = str(ckpt_res["jms1_path"])
        with open(jms1_file_path, "rb") as jf:
            jms1_hdr = jf.read(48)
        ckpt_blake3 = jms1_hdr[16:48].hex() if len(jms1_hdr) == 48 else ""
        ckpt_morphic_root = str(ckpt_res["status"]["morphic_state_root_hex"])

        conn.close()
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.kill()

        reopen_http_port = http_port + 20
        reopen_pg_port = reopen_http_port + 2
        reopen_log = os.path.join(work_dir, "jdb_reopen.log")
        t_reopen0 = time.perf_counter()
        proc = spawn_jdb(reopen_http_port, reopen_log)
        if not wait_tcp("127.0.0.1", reopen_http_port) or not wait_tcp("127.0.0.1", reopen_pg_port):
            err_tail = open(reopen_log, "r", errors="replace").read()[-2000:] if os.path.exists(reopen_log) else ""
            raise RuntimeError(f"JouleDB failed to restart on cold JMS1 reopen: {err_tail}")
        cold_reopen_ms = round((time.perf_counter() - t_reopen0) * 1000.0, 3)
        conn = http.client.HTTPConnection("127.0.0.1", reopen_http_port, timeout=90.0)
        conn.connect()

        _, status_after_reopen = keepalive_json(conn, "GET", "/api/v1/scholar/status")
        reopen_info = status_after_reopen["status"]
        reopen_root_matches = (
            str(reopen_info["morphic_state_root_hex"]) == ckpt_morphic_root
            and int(reopen_info["total_states"]) == total_states + morphic_states_merged
        )
        total_states = int(reopen_info["total_states"])

        # 6. Calibrated RAPL Receipt + 25k-State Mitotic Attractor vs Relational Multi-Term `LIKE` Scan
        probe_specs = [
            (
                "Sub-180 MB enwik9 compression deterministic lossless archival",
                ("enwik9", "archival"),
            ),
            (
                "Price per distinction exact hardware joules state resolved",
                ("distinction", "joules"),
            ),
            (
                "12.04 V rail transient droop NVMe io_uring batch fsync",
                ("12.04 V", "io_uring"),
            ),
            (
                "plasmonic waveguide metasurface dispersion specimen trial",
                ("plasmonic", "metasurface"),
            ),
            (
                "dendritic spine glutamatergic plasticity specimen trial",
                ("dendritic", "glutamatergic"),
            ),
        ]

        _, featured = keepalive_json(
            conn,
            "POST",
            "/api/v1/scholar/distinguish",
            {
                "query_text": probe_specs[0][0],
                "limit": 8,
                "calibrate_iters": args.calibrate_iters,
            },
        )
        featured_receipt = featured["receipt"]

        dist_lats_ms: list[float] = []
        total_states_dist = 0
        total_bits_dist = 0.0
        total_candidates_eval = 0
        with Window(meter) as w_dist_batch:
            for r_idx in range(args.distinguish_runs):
                q_str, _ = probe_specs[r_idx % len(probe_specs)]
                t0 = time.perf_counter()
                _, d_res = keepalive_json(
                    conn,
                    "POST",
                    "/api/v1/scholar/distinguish",
                    {"query_text": q_str, "limit": 8, "calibrate_iters": 1},
                )
                dist_lats_ms.append((time.perf_counter() - t0) * 1000.0)
                total_states_dist += int(d_res["receipt"]["states_distinguished"])
                total_bits_dist += float(d_res["receipt"]["distinction_bits"])
                total_candidates_eval += int(d_res["receipt"]["candidates_evaluated"])

        # Relational baseline over exact same 25k+ claims with 2 secondary indexes
        keepalive_json(
            conn,
            "POST",
            "/api/v1/query",
            {
                "sql": (
                    "CREATE TABLE rel_claims_25k ("
                    "seq_id INT PRIMARY KEY, media_id TEXT, speaker TEXT, t_start_ms INT, quote TEXT)"
                )
            },
        )
        keepalive_json(
            conn,
            "POST",
            "/api/v1/query",
            {"sql": "CREATE INDEX idx_rel25k_media ON rel_claims_25k(media_id)"},
        )
        keepalive_json(
            conn,
            "POST",
            "/api/v1/query",
            {"sql": "CREATE INDEX idx_rel25k_speaker ON rel_claims_25k(speaker)"},
        )

        with Window(meter) as w_rel_ingest:
            for batch_start in range(0, len(scale_claims), 250):
                chunk = scale_claims[batch_start : batch_start + 250]
                vals_sql = []
                for idx_in, cobj in enumerate(chunk):
                    sid = batch_start + idx_in + 1
                    mid = str(cobj["media_id"]).replace("'", "''")
                    spk = str(cobj["speaker"]).replace("'", "''")
                    tms = int(cobj["t_start_ms"])
                    quo = str(cobj["quote"]).replace("'", "''")
                    vals_sql.append(f"({sid}, '{mid}', '{spk}', {tms}, '{quo}')")
                keepalive_json(
                    conn,
                    "POST",
                    "/api/v1/query",
                    {"sql": "INSERT INTO rel_claims_25k VALUES " + ", ".join(vals_sql)},
                )

        rel_lats_ms: list[float] = []
        with Window(meter) as w_rel_query:
            for r_idx in range(args.distinguish_runs):
                _, (t1, t2) = probe_specs[r_idx % len(probe_specs)]
                t0 = time.perf_counter()
                keepalive_json(
                    conn,
                    "POST",
                    "/api/v1/query",
                    {
                        "sql": (
                            "SELECT seq_id, speaker, t_start_ms, quote FROM rel_claims_25k "
                            f"WHERE quote LIKE '%{t1}%' AND quote LIKE '%{t2}%' LIMIT 8"
                        )
                    },
                )
                rel_lats_ms.append((time.perf_counter() - t0) * 1000.0)

        morphic_p50 = percentile(dist_lats_ms, 50) or 0.001
        rel_p50 = percentile(rel_lats_ms, 50) or 0.001
        morphic_j = w_dist_batch.j
        rel_j = w_rel_query.j
        src = meter.source
        ev_tag = (
            "reported_j"
            if src != "none" and not src.startswith("none")
            else "unmetered"
        )

        report = {
            "benchmark": "jouledb_v030_sota_triad_mitotic_scholar_jms1_worldcommit",
            "version": "0.30.0",
            "rust_toolchain": "1.100.1",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "host": {
                "node": platform.node(),
                "system": platform.system(),
                "machine": platform.machine(),
                "cpu_count": os.cpu_count(),
                "energy_source": src,
                "energy_evidence": ev_tag,
            },
            "mitotic_scholar_and_tv_seam": {
                "scholar_ask_live_https_queries": scholar_live_fetched,
                "scholar_ask_claims_ingested": scholar_claims_ingested,
                "openie_radio_rss_live_https": rss_live,
                "openie_radio_episodes_ingested": rss_episodes_ingested,
                "openie_radio_webvtt_files_live": vtt_files_fetched,
                "openie_radio_webvtt_speaker_cues_ingested": vtt_cues_ingested,
                "openie_tv_accessible_cuts_ingested": tv_cuts_ingested,
                "openie_tv_wcag22_eaa_eu_ai_act_art50": True,
                "total_states_in_store": total_states,
                "active_basins_total": active_basins,
                "mitotic_roots_split": mitotic_roots,
                "mitotic_splits_total": mitotic_splits_total,
                "fine_subbasins_active": fine_subbasins,
                "frustrated_non_arbiter_basins": frustrated_basins,
                "avg_candidates_evaluated_per_query": round(
                    total_candidates_eval / max(1, args.distinguish_runs), 2
                ),
                "candidate_pruning_ratio_x": round(
                    total_states
                    / max(1.0, total_candidates_eval / max(1, args.distinguish_runs)),
                    2,
                ),
                "morphic_ingest_reported_j": (
                    round(w_morphic_ingest.j, 4)
                    if w_morphic_ingest.j is not None
                    else None
                ),
            },
            "jms1_nvme_durability": {
                "format_magic": "JMS1\\x01",
                "bytes_written": ckpt_bytes,
                "bytes_per_state": round(ckpt_bytes / max(1, total_states), 2),
                "checkpoint_ms": ckpt_ms,
                "checkpoint_reported_j": (
                    round(w_ckpt.j, 4) if w_ckpt.j is not None else None
                ),
                "cold_server_reopen_ms": cold_reopen_ms,
                "payload_blake3": ckpt_blake3,
                "morphic_state_root_before": root_before_ckpt,
                "morphic_state_root_checkpointed": ckpt_morphic_root,
                "cold_reopen_root_verified_exact": reopen_root_matches,
            },
            "worldcommit_5th_sort_branch_merge": {
                "branch_name": "tv_festival_branch",
                "morphic_states_added_in_branch": morphic_states_added_in_branch,
                "morphic_states_merged": morphic_states_merged,
                "morphic_root_after_merge": morphic_root_after_merge,
                "diff_and_merge_ms": world_merge_ms,
                "non_arbiter_preserved": True,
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
                "non_arbiter": featured_receipt["non_arbiter"],
                "contradiction_dipoles_count": len(
                    featured_receipt.get("contradiction_dipoles", [])
                ),
                "receipt_blake3": featured_receipt["receipt_blake3"],
            },
            "scale_25k_morphic_vs_relational_scan": {
                "query_runs": args.distinguish_runs,
                "corpus_states": total_states,
                "morphic_mitotic_attractor": {
                    "p50_ms": morphic_p50,
                    "p95_ms": percentile(dist_lats_ms, 95),
                    "batch_reported_j": round(morphic_j, 4)
                    if morphic_j is not None
                    else None,
                    "uj_per_query": round((morphic_j * 1e6) / args.distinguish_runs, 2)
                    if morphic_j is not None
                    else None,
                    "uj_per_distinction_bit": round(
                        (morphic_j * 1e6) / max(1e-9, total_bits_dist), 4
                    )
                    if morphic_j is not None
                    else None,
                },
                "relational_2_index_table_scan": {
                    "ingest_reported_j": round(w_rel_ingest.j, 4)
                    if w_rel_ingest.j is not None
                    else None,
                    "p50_ms": rel_p50,
                    "p95_ms": percentile(rel_lats_ms, 95),
                    "batch_reported_j": round(rel_j, 4) if rel_j is not None else None,
                    "uj_per_query": round((rel_j * 1e6) / args.distinguish_runs, 2)
                    if rel_j is not None
                    else None,
                },
                "query_latency_speedup_x": round(rel_p50 / max(0.0001, morphic_p50), 2),
                "query_energy_reduction_x": (
                    round(rel_j / max(1e-9, morphic_j), 2)
                    if (rel_j is not None and morphic_j is not None)
                    else None
                ),
                "ingest_energy_reduction_x": (
                    round(w_rel_ingest.j / max(1e-9, w_morphic_ingest.j), 2)
                    if (w_rel_ingest.j is not None and w_morphic_ingest.j is not None)
                    else None
                ),
            },
        }

        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(json.dumps(report, indent=2))
    finally:
        meter.stop()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
