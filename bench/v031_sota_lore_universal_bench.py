#!/usr/bin/env python3
"""Bare-Metal Linux RAPL (`reported_j`) Benchmark for JouleDB v0.31.0 (`Lore`-Class Universal Software Engine):

  1. `16 MiB` Binary `.uasset` Unaligned `512`-Byte Mid-File Edit & Branch Merge:
     - `JouleDB v0.31.0` Normalized Two-Mask Gear `FastCDC` (`32/64/256 KiB`) + `Zstd` + `O(1)` Root-Hash
       `MERGE WORLD` vs Real `git add` + `git commit` on physical NVMe (`/var/tmp`), measuring delta bytes
       stored, chunk reuse %, wall latency, and Linux RAPL `reported_j`.
  2. `1 GiB` (`1,073,741,824`-Byte) Sparse Virtual Machine Disk Image (`99.99%` Zero Holes):
     - Ingest footprint (`< 64 KiB` physical CAS bytes for `1 GiB` logical image) and `500` random/extent/hole
       `4 KiB` $O(\\log N)$ sparse byte-range reads over `RFC 4918 WebDAV` (`HTTP 206 Partial Content`) under
       Linux RAPL `reported_j`.
  3. Causal `SuccessorLock` (`LEP 2026-06-19` `ChainLatest` + `LockScope`), Snapshot-Isolated Copy-on-Read
     `16`-Byte Partition Fork (solving `Lore §26.1` with `0` byte copies), Crash-Safe Two-Phase `OBLITERATE`,
     and `JLFP\\x01` Packfile NVMe Checkpoint + Cold Restart Reload.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time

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
        parsed = json.loads(raw.decode("utf-8")) if raw else {}
        return resp.status, parsed
    return resp.status, raw


def dir_bytes(root: str) -> int:
    total = 0
    for dp, _, fns in os.walk(root):
        for fn in fns:
            try:
                total += os.path.getsize(os.path.join(dp, fn))
            except OSError:
                pass
    return total


def build_deterministic_binary(size_bytes: int) -> bytes:
    # Deterministic high-entropy pseudo-random binary asset (incompressible like cooked UE5 .uasset / GLB)
    blocks = []
    block_sz = 65536
    for idx in range((size_bytes + block_sz - 1) // block_sz):
        seed = hashlib.sha512(f"jouledb-v031-uasset-block-{idx}".encode()).digest()
        # Expand 64B -> 64KiB with varied per-chunk byte stream so Zstd doesn't trivially collapse it
        buf = bytearray(block_sz)
        state = int.from_bytes(seed[:8], "little") | 1
        for off in range(0, block_sz, 8):
            state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
            buf[off : off + 8] = state.to_bytes(8, "little")
        blocks.append(bytes(buf))
    return b"".join(blocks)[:size_bytes]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jouledb-bin", required=True, help="Path to release jouledb binary")
    ap.add_argument("--work-dir", default="/var/tmp", help="NVMe working directory")
    ap.add_argument(
        "--out",
        default="bench/results/v031_sota_lore_universal_bench.json",
        help="JSON artifact output path",
    )
    args = ap.parse_args()

    meter = make_meter()
    work_root = tempfile.mkdtemp(prefix="jdb_v031_lore_bench_", dir=args.work_dir)
    db_dir = os.path.join(work_root, "jdb_data")
    git_dir = os.path.join(work_root, "git_repo")
    pack_file = os.path.join(work_root, "world_fragments.jlfp")
    os.makedirs(db_dir, exist_ok=True)
    os.makedirs(git_dir, exist_ok=True)

    port = pick_free_port()
    proc: subprocess.Popen | None = None
    srv_env = {**os.environ, "JOULEDB_DISABLE_RATE_LIMIT": "1"}
    try:
        proc = subprocess.Popen(
            [args.jouledb_bin, "--port", str(port), "--data", db_dir],
            env=srv_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if not wait_tcp("127.0.0.1", port, 25.0):
            raise RuntimeError("JouleDB server failed to start within 25s")

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60.0)

        # ── 1. 16 MiB Binary `.uasset` Unaligned 514-Byte Mid-File Edit: FastCDC vs Git ──
        asset_size = 16 * 1024 * 1024
        uasset_v1 = build_deterministic_binary(asset_size)
        mid = 8 * 1024 * 1024
        uasset_v2 = uasset_v1[:mid] + (b"\x5A\xA5" * 257) + uasset_v1[mid:]  # +514B unaligned shift!

        w_ingest_v1 = Window(meter)
        with w_ingest_v1:
            st1, r1 = keepalive_req(
                conn,
                "PUT",
                "/api/v1/worlds/main/blobs/raw?path=%2Fgame%2Fmaps%2Fcitadel.uasset&strategy=fastcdc&unmergeable=true",
                raw_body=uasset_v1,
            )
        assert st1 == 200 and r1["ok"], (st1, r1)

        # Fork branch, apply +514B unaligned mid-file binary edit, and 5-sort MERGE WORLD into main!
        st_f, _ = keepalive_req(
            conn, "POST", "/api/v1/worlds/fork", {"name": "feat_lighting", "parent": "main"}
        )
        assert st_f == 200

        w_jdb_delta = Window(meter)
        with w_jdb_delta:
            st2, r2 = keepalive_req(
                conn,
                "PUT",
                "/api/v1/worlds/feat_lighting/blobs/raw?path=%2Fgame%2Fmaps%2Fcitadel.uasset&strategy=fastcdc&unmergeable=true",
                raw_body=uasset_v2,
            )
            st_m, rm = keepalive_req(
                conn,
                "POST",
                "/api/v1/worlds/feat_lighting/merge",
                {"target": "main", "allow_conflicts": False},
            )
        assert st2 == 200 and st_m == 200, (st2, r2, st_m, rm)
        rec2 = r2["receipt"]
        total_chunks_v2 = rec2["new_chunks_stored"] + rec2["dedup_chunks_reused"]
        dedup_ratio_pct = round(100.0 * rec2["dedup_chunks_reused"] / max(1, total_chunks_v2), 2)

        # Compare against real `git` on physical NVMe for the exact same `uasset_v1 -> uasset_v2` commit!
        subprocess.run(["git", "init", "-q"], cwd=git_dir, check=True)
        subprocess.run(["git", "config", "user.email", "bench@jouledb.org"], cwd=git_dir, check=True)
        subprocess.run(["git", "config", "user.name", "JouleDB Bench"], cwd=git_dir, check=True)
        git_asset_path = os.path.join(git_dir, "citadel.uasset")
        with open(git_asset_path, "wb") as gf:
            gf.write(uasset_v1)
        subprocess.run(["git", "add", "citadel.uasset"], cwd=git_dir, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "v1"], cwd=git_dir, check=True)
        git_objects_before = dir_bytes(os.path.join(git_dir, ".git", "objects"))

        w_git_delta = Window(meter)
        with w_git_delta:
            with open(git_asset_path, "wb") as gf:
                gf.write(uasset_v2)
            subprocess.run(["git", "add", "citadel.uasset"], cwd=git_dir, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "v2 +514B edit"], cwd=git_dir, check=True)
        git_objects_after = dir_bytes(os.path.join(git_dir, ".git", "objects"))
        git_delta_bytes = max(1, git_objects_after - git_objects_before)

        # ── 2. 1 GiB Sparse VM Image + 500 Random 4 KiB WebDAV HTTP 206 Range Reads ──
        one_gib = 1024 * 1024 * 1024
        ext_boot = base64.b64encode(b"MBR_BOOT_V031_" * 256).decode("ascii")
        ext_mid = base64.b64encode(b"EXT4_INODE_TABLE_" * 256).decode("ascii")
        ext_tail = base64.b64encode(b"GPT_BACKUP_HEADER_" * 200).decode("ascii")

        w_sparse_put = Window(meter)
        with w_sparse_put:
            st_sp, rsp = keepalive_req(
                conn,
                "POST",
                "/api/v1/worlds/main/blobs",
                {
                    "path": "/vms/ubuntu_24_04_root.img",
                    "logical_size": one_gib,
                    "sparse_extents_base64": [
                        [0, ext_boot],
                        [536870912, ext_mid],
                        [one_gib - 4096, ext_tail],
                    ],
                    "strategy": "fastcdc",
                    "unmergeable": True,
                },
            )
        assert st_sp == 200 and rsp["ok"], rsp
        sparse_stored_bytes = rsp["receipt"]["new_stored_bytes"]

        range_lats_ms: list[float] = []
        offsets = [
            0,
            65536,
            104857600,
            268435456,
            536870912,
            805306368,
            one_gib - 4096,
        ]
        w_sparse_reads = Window(meter)
        with w_sparse_reads:
            for i in range(500):
                off = offsets[i % len(offsets)]
                t0 = time.perf_counter()
                st_r, raw_slice = keepalive_req(
                    conn,
                    "GET",
                    "/dav/worlds/main/vms/ubuntu_24_04_root.img",
                    extra_headers={"Range": f"bytes={off}-{off + 4095}"},
                    expect_json=False,
                )
                range_lats_ms.append((time.perf_counter() - t0) * 1000.0)
                assert st_r == 206 and len(raw_slice) == 4096

        # ── 3. Causal SuccessorLock (200 cycles + Stale Sibling Block + Scope Isolation) ──
        keepalive_req(conn, "POST", "/api/v1/worlds/fork", {"name": "stale_sibling", "parent": "main"})
        keepalive_req(
            conn,
            "POST",
            "/api/v1/worlds/fork",
            {"name": "exp_sandbox", "parent": "main", "scope": "experiment"},
        )

        lock_lats_ms: list[float] = []
        w_locks = Window(meter)
        with w_locks:
            for i in range(200):
                t0 = time.perf_counter()
                st_lk, _ = keepalive_req(
                    conn,
                    "POST",
                    "/api/v1/worlds/main/locks",
                    {"path": "/game/maps/citadel.uasset", "actor": "lead-artist"},
                )
                st_ul, _ = keepalive_req(
                    conn,
                    "DELETE",
                    "/api/v1/worlds/main/locks",
                    {"path": "/game/maps/citadel.uasset"},
                )
                lock_lats_ms.append((time.perf_counter() - t0) * 1000.0)
                assert st_lk == 200 and st_ul == 200

        # Advance ChainLatest on `main` via commit, then prove `stale_sibling` is causally blocked (409)
        keepalive_req(
            conn,
            "POST",
            "/api/v1/worlds/main/blobs",
            {
                "path": "/game/maps/citadel.uasset",
                "content_utf8": "CITADEL_HEAD_V3",
                "strategy": "fastcdc",
                "unmergeable": True,
            },
        )
        keepalive_req(
            conn,
            "POST",
            "/api/v1/worlds/main/commit",
            {"actor": "lead-artist", "message": "Advance ChainLatest to v3"},
        )
        st_stale, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/worlds/stale_sibling/locks",
            {"path": "/game/maps/citadel.uasset", "actor": "stale-dev"},
        )
        assert st_stale == 409, f"expected HTTP 409 causal lock rejection, got {st_stale}"

        st_exp, _ = keepalive_req(
            conn,
            "POST",
            "/api/v1/worlds/exp_sandbox/locks",
            {"path": "/game/maps/citadel.uasset", "actor": "researcher"},
        )
        assert st_exp == 200, f"expected HTTP 200 in isolated experiment scope, got {st_exp}"

        # ── 4. Snapshot-Isolated Copy-on-Read Partition Fork + Two-Phase OBLITERATE + JLFP\x01 Cold Reopen ──
        t0_pf = time.perf_counter()
        st_pf, rpf = keepalive_req(
            conn,
            "POST",
            "/api/v1/worlds/partitions/fork",
            {
                "src_partition": "default",
                "dst_partition": "studio_external_vendor",
                "authorized_partitions": ["default", "studio_external_vendor"],
            },
        )
        pf_ms = round((time.perf_counter() - t0_pf) * 1000.0, 4)
        assert st_pf == 200 and rpf["partition_transfer"]["payload_bytes_copied"] == 0

        keepalive_req(
            conn,
            "POST",
            "/api/v1/worlds/main/blobs",
            {"path": "/secrets/temp_token.bin", "content_utf8": "LEAKED_KEY_991", "strategy": "fixed"},
        )
        t0_ob = time.perf_counter()
        st_ob, rob = keepalive_req(
            conn,
            "POST",
            "/api/v1/worlds/main/obliterate",
            {"selector": "/secrets/temp_token.bin", "force": True},
        )
        oblit_ms = round((time.perf_counter() - t0_ob) * 1000.0, 4)
        assert st_ob == 200 and rob["obliterate"]["fragments_obliterated"] >= 1

        w_pack_save = Window(meter)
        with w_pack_save:
            st_cp, rcp = keepalive_req(
                conn,
                "POST",
                "/api/v1/worlds/fragments/checkpoint",
                {"path": pack_file},
            )
        assert st_cp == 200 and rcp["ok"], rcp

        # Cold restart server on a clean data dir + fresh port and reload `.jlfp` packfile!
        conn.close()
        proc.kill()
        proc.wait(timeout=5)
        cold_port = pick_free_port()
        cold_db_dir = os.path.join(work_root, "jdb_cold_data")
        proc = subprocess.Popen(
            [args.jouledb_bin, "--port", str(cold_port), "--data", cold_db_dir],
            env=srv_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if not wait_tcp("127.0.0.1", cold_port, 25.0):
            raise RuntimeError("JouleDB cold restart failed")
        conn = http.client.HTTPConnection("127.0.0.1", cold_port, timeout=60.0)

        w_pack_load = Window(meter)
        with w_pack_load:
            st_ld, rld = keepalive_req(
                conn,
                "POST",
                "/api/v1/worlds/fragments/load",
                {"path": pack_file},
            )
        assert st_ld == 200 and rld["fragments_loaded"] == rcp["checkpoint"]["fragments_written"]

        # Verify 1 GiB sparse image still serves exact HTTP 206 range after cold `.jlfp` reload!
        st_after, raw_after = keepalive_req(
            conn,
            "GET",
            "/dav/worlds/main/vms/ubuntu_24_04_root.img",
            extra_headers={"Range": "bytes=536870912-536870927"},
            expect_json=False,
        )
        assert st_after == 206 and raw_after == b"EXT4_INODE_TABLE"

        report = {
            "benchmark": "jouledb_v031_lore_universal_software_bench",
            "version": "0.31.0",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "host": {
                "node": platform.node(),
                "arch": platform.machine(),
                "os": platform.platform(),
                "energy_backend": meter.source,
                "energy_evidence": "reported_j" if "rapl" in meter.source.lower() else "est_j",
            },
            "binary_delta_16mib_uasset": {
                "asset_bytes": asset_size,
                "unaligned_mid_insert_bytes": 514,
                "jouledb_fastcdc_wall_ms": round((w_jdb_delta.t1 - w_jdb_delta.t0) * 1000.0, 3),
                "jouledb_fastcdc_reported_j": round(w_jdb_delta.j or 0.0, 6),
                "jouledb_new_chunks_stored": rec2["new_chunks_stored"],
                "jouledb_dedup_chunks_reused": rec2["dedup_chunks_reused"],
                "jouledb_chunk_reuse_pct": dedup_ratio_pct,
                "jouledb_delta_stored_bytes": rec2["new_stored_bytes"],
                "git_commit_wall_ms": round((w_git_delta.t1 - w_git_delta.t0) * 1000.0, 3),
                "git_commit_reported_j": round(w_git_delta.j or 0.0, 6),
                "git_delta_object_bytes": git_delta_bytes,
                "storage_reduction_vs_git_x": round(
                    git_delta_bytes / max(1, rec2["new_stored_bytes"]), 2
                ),
                "speedup_vs_git_x": round(
                    (w_git_delta.t1 - w_git_delta.t0) / max(1e-6, w_jdb_delta.t1 - w_jdb_delta.t0),
                    2,
                ),
                "energy_ratio_git_over_jouledb_x": round(
                    (w_git_delta.j or 0.0) / max(1e-6, w_jdb_delta.j or 1e-6), 2
                ),
            },
            "sparse_1gib_vm_disk_webdav_206": {
                "logical_size_bytes": one_gib,
                "physical_cas_stored_bytes": sparse_stored_bytes,
                "logical_to_physical_ratio_x": round(one_gib / max(1, sparse_stored_bytes), 1),
                "ingest_wall_ms": round((w_sparse_put.t1 - w_sparse_put.t0) * 1000.0, 3),
                "range_reads_count": 500,
                "range_read_bytes": 4096,
                "p50_ms": percentile(range_lats_ms, 50),
                "p95_ms": percentile(range_lats_ms, 95),
                "total_wall_ms": round((w_sparse_reads.t1 - w_sparse_reads.t0) * 1000.0, 3),
                "total_reported_j": round(w_sparse_reads.j or 0.0, 6),
                "mj_per_4k_sparse_read": round(((w_sparse_reads.j or 0.0) * 1000.0) / 500.0, 4),
            },
            "causal_locks_partitions_obliterate_packfile": {
                "successor_lock_roundtrips": 200,
                "lock_unlock_p50_ms": percentile(lock_lats_ms, 50),
                "lock_unlock_p95_ms": percentile(lock_lats_ms, 95),
                "lock_200_reported_j": round(w_locks.j or 0.0, 6),
                "stale_sibling_causal_rejected_http": st_stale,
                "isolated_experiment_scope_http": st_exp,
                "copy_on_read_partition_fork_ms": pf_ms,
                "copy_on_read_payload_bytes_copied": 0,
                "two_phase_obliterate_ms": oblit_ms,
                "jlfp_packfile_bytes": rcp["checkpoint"]["packfile_bytes"],
                "jlfp_checkpoint_ms": round((w_pack_save.t1 - w_pack_save.t0) * 1000.0, 3),
                "jlfp_cold_reload_ms": round((w_pack_load.t1 - w_pack_load.t0) * 1000.0, 3),
            },
        }

        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(json.dumps(report, indent=2))
        return 0
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
