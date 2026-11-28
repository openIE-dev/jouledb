#!/usr/bin/env python3
"""
JouleDB v0.21.0 SOTA Triad Benchmark Suite
==========================================
Measures live end-to-end metrics against a release `jouledb` binary (with hardware
Linux RAPL / macOS SMC `reported_j` when available via `bench/harness.py`):
  1. Zero-Daemon Loopback `NFSv3` (`RFC 1813`) + `MOUNTv3` (`100005`) over TCP ONC-RPC/XDR:
     - Single-port `MOUNT /w_nfs`, `LOOKUP`, `READ` (`64 KB`), `CREATE + WRITE` (`64 KB`),
       `READDIR`, and capability-enforced `NFS3ERR_ACCES (13)` rejection latency & throughput.
  2. `RFC 4918 WebDAV` Mount (`/dav/worlds/{world}/*`):
     - Persistent HTTP keep-alive `PROPFIND (207 Multi-Status)`, `PUT (64 KB)`, `GET (64 KB)`,
       and `403 Forbidden` capability block latency.
  3. Capability-Scoped `WORLD EXEC` POSIX CoW Overlay vs. `git worktree` + Subprocess Baseline:
     - Full agentic code-edit lifecycle over a 40-file repository (`FORK WORLD` + isolated
       `env_clear()` `python3` execution mutating VFS files + `MERGE WORLD`) compared head-to-head
       against `git worktree add` + `python3` + `git commit` + `git merge` + `git worktree remove`
       in wall-clock latency (`ms`) and hardware-metered RAPL energy (`reported_j`).
"""

from __future__ import annotations

import http.client
import json
import os
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import Window, make_meter  # noqa: E402

MOUNT_PROG = 100005
MOUNT_VERS3 = 3
NFS_PROG = 100003
NFS_VERS3 = 3


def free_port() -> int:
    for base in range(27100, 48000, 10):
        ok = True
        for offset in range(6):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex(("127.0.0.1", base + offset)) == 0:
                    ok = False
                    break
        if ok:
            return base
    raise RuntimeError("could not find 6 consecutive free localhost ports")


def xdr_opaque(b: bytes) -> bytes:
    pad = (4 - (len(b) % 4)) % 4
    return struct.pack(">I", len(b)) + b + (b"\x00" * pad)


def xdr_str(s: str) -> bytes:
    return xdr_opaque(s.encode("utf-8"))


class MiniNfs3Client:
    def __init__(self, host: str, port: int) -> None:
        self.sock = socket.create_connection((host, port), timeout=15.0)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.xid = 1

    def close(self) -> None:
        self.sock.close()

    def _recv_exact(self, n: int) -> bytes:
        chunks = []
        rem = n
        while rem > 0:
            part = self.sock.recv(rem)
            if not part:
                raise EOFError("unexpected EOF on NFSv3 TCP stream")
            chunks.append(part)
            rem -= len(part)
        return b"".join(chunks)

    def rpc(self, prog: int, vers: int, proc: int, args: bytes) -> bytes:
        xid = self.xid
        self.xid += 1
        hdr = struct.pack(
            ">IIIIIIIIII",
            xid,
            0,  # CALL
            2,  # rpcvers
            prog,
            vers,
            proc,
            0,  # cred AUTH_NONE
            0,  # cred len
            0,  # verf AUTH_NONE
            0,  # verf len
        )
        msg = hdr + args
        rec = struct.pack(">I", 0x80000000 | len(msg)) + msg
        self.sock.sendall(rec)

        reply = bytearray()
        while True:
            rm = struct.unpack(">I", self._recv_exact(4))[0]
            last = (rm & 0x80000000) != 0
            frag_len = rm & 0x7FFFFFFF
            reply.extend(self._recv_exact(frag_len))
            if last:
                break

        rxid, mtype, rstat, verf_flav, verf_len = struct.unpack(">IIIII", reply[:20])
        if rxid != xid or mtype != 1 or rstat != 0:
            raise RuntimeError(f"ONC-RPC error rxid={rxid} mtype={mtype} rstat={rstat}")
        pos = 20 + verf_len + ((4 - (verf_len % 4)) % 4)
        astat = struct.unpack(">I", reply[pos : pos + 4])[0]
        if astat != 0:
            raise RuntimeError(f"ONC-RPC accept_stat={astat}")
        return bytes(reply[pos + 4 :])

    def mount(self, export_path: str) -> Tuple[int, bytes]:
        body = self.rpc(MOUNT_PROG, MOUNT_VERS3, 1, xdr_str(export_path))
        status = struct.unpack(">I", body[:4])[0]
        if status != 0:
            return status, b""
        fh_len = struct.unpack(">I", body[4:8])[0]
        return 0, body[8 : 8 + fh_len]

    def lookup(self, dir_fh: bytes, name: str) -> Tuple[int, bytes]:
        body = self.rpc(NFS_PROG, NFS_VERS3, 3, xdr_opaque(dir_fh) + xdr_str(name))
        status = struct.unpack(">I", body[:4])[0]
        if status != 0:
            return status, b""
        fh_len = struct.unpack(">I", body[4:8])[0]
        return 0, body[8 : 8 + fh_len]

    def read(self, fh: bytes, offset: int, count: int) -> Tuple[int, bytes]:
        args = xdr_opaque(fh) + struct.pack(">QI", offset, count)
        body = self.rpc(NFS_PROG, NFS_VERS3, 6, args)
        status = struct.unpack(">I", body[:4])[0]
        if status != 0:
            return status, b""
        has_attr = struct.unpack(">I", body[4:8])[0]
        pos = 8 + (84 if has_attr else 0)
        _cnt, _eof, dlen = struct.unpack(">III", body[pos : pos + 12])
        return 0, body[pos + 12 : pos + 12 + dlen]

    def create_and_write(self, dir_fh: bytes, name: str, data: bytes) -> Tuple[int, bytes]:
        cargs = xdr_opaque(dir_fh) + xdr_str(name) + struct.pack(">IIIIIII", 0, 0, 0, 0, 0, 0, 0)
        cbody = self.rpc(NFS_PROG, NFS_VERS3, 8, cargs)
        cstat = struct.unpack(">I", cbody[:4])[0]
        if cstat != 0:
            return cstat, b""
        has_fh = struct.unpack(">I", cbody[4:8])[0]
        if not has_fh:
            raise RuntimeError("NFSv3 CREATE missing post_op_fh3")
        fh_len = struct.unpack(">I", cbody[8:12])[0]
        fh = cbody[12 : 12 + fh_len]
        wargs = xdr_opaque(fh) + struct.pack(">QII", 0, len(data), 2) + xdr_opaque(data)
        wbody = self.rpc(NFS_PROG, NFS_VERS3, 7, wargs)
        wstat = struct.unpack(">I", wbody[:4])[0]
        return wstat, fh


def keepalive_req(
    conn: http.client.HTTPConnection,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: Dict[str, str] | None = None,
) -> Tuple[int, bytes]:
    hdrs = {"Connection": "keep-alive"}
    if headers:
        hdrs.update(headers)
    conn.request(method, path, body=body, headers=hdrs)
    resp = conn.getresponse()
    raw = resp.read()
    return resp.status, raw


def keepalive_json(conn: http.client.HTTPConnection, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    st, raw = keepalive_req(
        conn,
        "POST",
        path,
        body=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    if st >= 400:
        raise RuntimeError(f"HTTP {st} on {path}: {raw.decode('utf-8', errors='replace')}")
    return json.loads(raw.decode("utf-8"))


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    bin_path = repo_root / "target" / "release" / "jouledb"
    if not bin_path.exists():
        raise SystemExit(f"Release binary not found at {bin_path}; build `cargo build --release --bin jouledb` first.")

    meter = make_meter()
    meter.start()
    meter_source = getattr(meter, "source", "none")
    energy_tag = "reported_j" if not str(meter_source).startswith("none") else "unmetered"

    tmp_dir = Path(tempfile.mkdtemp(prefix="jouledb_v021_triad_"))
    http_port = free_port()
    env = os.environ.copy()
    env["JOULEDB_AUTH_ENABLED"] = "false"
    env["JOULEDB_DISABLE_RATE_LIMIT"] = "1"
    proc = subprocess.Popen(
        [str(bin_path), "--port", str(http_port), "--data", str(tmp_dir / "data"), "--no-jwp"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        # Wait for HTTP readiness
        ready = False
        for _ in range(80):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{http_port}/health", timeout=1.0) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.05)
        if not ready:
            raise RuntimeError("jouledb server did not become healthy in time")

        conn = http.client.HTTPConnection("127.0.0.1", http_port, timeout=30)

        # Seed 200 VFS source files + 1 secret vault file into `main`
        for idx in range(200):
            keepalive_json(
                conn,
                "/api/v1/query",
                {
                    "sql": f"WORLD WRITE FILE '/repo/mod_{idx:03d}.py' CONTENT 'VALUE = {idx}\\n' IN main"
                },
            )
        keepalive_json(
            conn,
            "/api/v1/query",
            {"sql": "WORLD WRITE FILE '/secrets/prod.pem' CONTENT 'DO_NOT_LEAK' IN main"},
        )
        keepalive_json(conn, "/api/v1/query", {"sql": "FORK WORLD w_mount FROM main"})
        keepalive_json(
            conn,
            "/api/v1/worlds/w_mount/capabilities",
            {
                "allowed_vfs_prefixes": ["/repo"],
                "allowed_sql_tables": [],
                "allowed_egress_hosts": [],
                "sealed_secret_handles": ["bench_token"],
                "max_energy_uj": None,
            },
        )

        # ------------------------------------------------------------------
        # 1. Zero-Daemon Loopback NFSv3 (`RFC 1813`) + MOUNTv3 Benchmark
        # ------------------------------------------------------------------
        nfs_start = keepalive_json(conn, "/api/v1/worlds/nfs/start", {"port": 0})
        nfs_port = int(nfs_start["nfs"]["port"])
        nfs = MiniNfs3Client("127.0.0.1", nfs_port)

        t_m0 = time.perf_counter()
        m_st, root_fh = nfs.mount("/w_mount")
        mount_ms = (time.perf_counter() - t_m0) * 1000.0
        assert m_st == 0, f"MOUNT failed: {m_st}"

        lk_st, repo_fh = nfs.lookup(root_fh, "repo")
        assert lk_st == 0
        payload_64k = (b"0123456789abcdef" * 4096)  # 65,536 bytes

        # Warmup + measure 200x 64KB NFSv3 WRITEs & 500x 64KB NFSv3 READs
        cw_st, blob_fh = nfs.create_and_write(repo_fh, "blob_64k.bin", payload_64k)
        assert cw_st == 0

        write_lats_ms = []
        with Window(meter) as w_nfs_wr:
            for i in range(100):
                t0 = time.perf_counter()
                st_w, _ = nfs.create_and_write(repo_fh, f"w_{i:03d}.bin", payload_64k)
                write_lats_ms.append((time.perf_counter() - t0) * 1000.0)
                assert st_w == 0

        read_lats_ms = []
        with Window(meter) as w_nfs_rd:
            for _ in range(400):
                t0 = time.perf_counter()
                st_r, data_r = nfs.read(blob_fh, 0, 65536)
                read_lats_ms.append((time.perf_counter() - t0) * 1000.0)
                assert st_r == 0 and len(data_r) == 65536

        # Verify NFS3ERR_ACCES (13) on denied `/secrets`
        sec_lk_st, sec_fh = nfs.lookup(root_fh, "secrets")
        if sec_lk_st == 0:
            pem_lk_st, pem_fh = nfs.lookup(sec_fh, "prod.pem")
            cap_nfs_status = nfs.read(pem_fh, 0, 128)[0] if pem_lk_st == 0 else pem_lk_st
        else:
            cap_nfs_status = sec_lk_st
        assert cap_nfs_status == 13, f"expected NFS3ERR_ACCES (13), got {cap_nfs_status}"
        nfs.close()

        read_total_mb = (400 * 65536) / (1024.0 * 1024.0)
        read_wall_s = max(sum(read_lats_ms) / 1000.0, 1e-6)

        # ------------------------------------------------------------------
        # 2. RFC 4918 WebDAV Mount Benchmark
        # ------------------------------------------------------------------
        pf_lats = []
        put_lats = []
        get_lats = []
        for _ in range(100):
            t0 = time.perf_counter()
            st_pf, _ = keepalive_req(conn, "PROPFIND", "/dav/worlds/w_mount/repo", headers={"Depth": "1"})
            pf_lats.append((time.perf_counter() - t0) * 1000.0)
            assert st_pf == 207

            t1 = time.perf_counter()
            st_put, _ = keepalive_req(conn, "PUT", "/dav/worlds/w_mount/repo/dav_64k.bin", body=payload_64k)
            put_lats.append((time.perf_counter() - t1) * 1000.0)
            assert st_put in (200, 201, 204)

            t2 = time.perf_counter()
            st_get, body_get = keepalive_req(conn, "GET", "/dav/worlds/w_mount/repo/dav_64k.bin")
            get_lats.append((time.perf_counter() - t2) * 1000.0)
            assert st_get == 200 and len(body_get) == 65536

        st_403, _ = keepalive_req(conn, "GET", "/dav/worlds/w_mount/secrets/prod.pem")
        assert st_403 == 403

        # ------------------------------------------------------------------
        # 3. `WORLD EXEC` CoW POSIX Lifecycle vs. `git worktree` (200-File Repo)
        # ------------------------------------------------------------------
        n_cycles = 20
        world_exec_py_lats = []
        world_exec_sh_lats = []
        py_patch = (
            "from pathlib import Path\n"
            "p = Path('repo/mod_005.py')\n"
            "p.write_text(p.read_text() + '# patched\\n')\n"
        )
        sh_patch = "printf '# sh_patched\\n' >> repo/mod_006.py"

        with Window(meter) as w_world_exec:
            for c in range(n_cycles):
                wname = f"w_exec_py_{c}"
                t0 = time.perf_counter()
                keepalive_json(conn, "/api/v1/query", {"sql": f"FORK WORLD {wname} FROM main"})
                rcpt = keepalive_json(
                    conn,
                    f"/api/v1/worlds/{wname}/exec",
                    {"program": "python3", "args": ["-c", py_patch]},
                )
                assert rcpt["receipt"]["exit_code"] == 0
                keepalive_json(conn, "/api/v1/query", {"sql": f"MERGE WORLD {wname} INTO main"})
                world_exec_py_lats.append((time.perf_counter() - t0) * 1000.0)

        with Window(meter) as w_world_sh:
            for c in range(n_cycles):
                wname = f"w_exec_sh_{c}"
                t0 = time.perf_counter()
                keepalive_json(conn, "/api/v1/query", {"sql": f"FORK WORLD {wname} FROM main"})
                rcpt = keepalive_json(
                    conn,
                    f"/api/v1/worlds/{wname}/exec",
                    {"program": "/bin/sh", "args": ["-c", sh_patch]},
                )
                assert rcpt["receipt"]["exit_code"] == 0
                keepalive_json(conn, "/api/v1/query", {"sql": f"MERGE WORLD {wname} INTO main"})
                world_exec_sh_lats.append((time.perf_counter() - t0) * 1000.0)

        # Baseline: real `git` repo with 200 files -> `git worktree add` + tool + `git commit` + `git merge` + `git worktree remove`
        git_root = tmp_dir / "git_base"
        git_root.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", "-b", "main"], cwd=git_root, check=True)
        subprocess.run(["git", "config", "user.email", "bench@jouledb.org"], cwd=git_root, check=True)
        subprocess.run(["git", "config", "user.name", "Bench"], cwd=git_root, check=True)
        (git_root / "repo").mkdir()
        for idx in range(200):
            (git_root / "repo" / f"mod_{idx:03d}.py").write_text(f"VALUE = {idx}\n")
        subprocess.run(["git", "add", "."], cwd=git_root, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=git_root, check=True)

        git_wt_py_lats = []
        with Window(meter) as w_git_wt:
            for c in range(n_cycles):
                wt_dir = tmp_dir / f"wt_{c}"
                bname = f"wt_branch_{c}"
                t0 = time.perf_counter()
                subprocess.run(
                    ["git", "worktree", "add", "-q", "-b", bname, str(wt_dir), "main"],
                    cwd=git_root,
                    check=True,
                )
                subprocess.run(["python3", "-c", py_patch], cwd=wt_dir, check=True)
                subprocess.run(["git", "add", "repo/mod_005.py"], cwd=wt_dir, check=True)
                subprocess.run(["git", "commit", "-q", "-m", f"patch {c}"], cwd=wt_dir, check=True)
                subprocess.run(["git", "worktree", "remove", "--force", str(wt_dir)], cwd=git_root, check=True)
                subprocess.run(["git", "merge", "-q", "--no-edit", bname], cwd=git_root, check=True)
                git_wt_py_lats.append((time.perf_counter() - t0) * 1000.0)

        git_wt_sh_lats = []
        with Window(meter) as w_git_sh:
            for c in range(n_cycles):
                wt_dir = tmp_dir / f"wt_sh_{c}"
                bname = f"wt_sh_branch_{c}"
                t0 = time.perf_counter()
                subprocess.run(
                    ["git", "worktree", "add", "-q", "-b", bname, str(wt_dir), "main"],
                    cwd=git_root,
                    check=True,
                )
                subprocess.run(["/bin/sh", "-c", sh_patch], cwd=wt_dir, check=True)
                subprocess.run(["git", "add", "repo/mod_006.py"], cwd=wt_dir, check=True)
                subprocess.run(["git", "commit", "-q", "-m", f"sh patch {c}"], cwd=wt_dir, check=True)
                subprocess.run(["git", "worktree", "remove", "--force", str(wt_dir)], cwd=git_root, check=True)
                subprocess.run(["git", "merge", "-q", "--no-edit", bname], cwd=git_root, check=True)
                git_wt_sh_lats.append((time.perf_counter() - t0) * 1000.0)

        w_exec_med = statistics.median(world_exec_py_lats)
        g_wt_med = statistics.median(git_wt_py_lats)
        w_sh_med = statistics.median(world_exec_sh_lats)
        g_sh_med = statistics.median(git_wt_sh_lats)
        w_exec_j = getattr(w_world_exec, "j", None)
        g_wt_j = getattr(w_git_wt, "j", None)
        w_sh_j = getattr(w_world_sh, "j", None)
        g_sh_j = getattr(w_git_sh, "j", None)
        nfs_rd_j = getattr(w_nfs_rd, "j", None)
        nfs_wr_j = getattr(w_nfs_wr, "j", None)

        summary = {
            "benchmark": "jouledb_v021_sota_triad",
            "version": "0.21.0",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "meter_source": str(meter_source),
            "energy_accounting": energy_tag,
            "nfsv3_loopback": {
                "rfc": "RFC 1813 (NFSv3) + RFC 5531 (ONC-RPC v2) single-port mountport==port",
                "mount_ms": round(mount_ms, 4),
                "read_64kb_median_ms": round(statistics.median(read_lats_ms), 4),
                "read_64kb_p95_ms": round(sorted(read_lats_ms)[int(0.95 * len(read_lats_ms))], 4),
                "read_throughput_mib_s": round(read_total_mb / read_wall_s, 2),
                "create_write_64kb_median_ms": round(statistics.median(write_lats_ms), 4),
                "read_400x_64kb_reported_j": round(nfs_rd_j, 4) if nfs_rd_j is not None else None,
                "write_100x_64kb_reported_j": round(nfs_wr_j, 4) if nfs_wr_j is not None else None,
                "capability_denied_nfs_status": cap_nfs_status,
            },
            "webdav_rfc4918": {
                "propfind_depth1_median_ms": round(statistics.median(pf_lats), 4),
                "put_64kb_median_ms": round(statistics.median(put_lats), 4),
                "get_64kb_median_ms": round(statistics.median(get_lats), 4),
                "capability_denied_http_status": st_403,
            },
            "world_exec_vs_git_worktree_200_files": {
                "cycles": n_cycles,
                "python3_world_fork_exec_merge_median_ms": round(w_exec_med, 3),
                "python3_git_worktree_exec_commit_merge_median_ms": round(g_wt_med, 3),
                "python3_latency_speedup_x": round(g_wt_med / max(w_exec_med, 1e-6), 2),
                "python3_world_reported_j": round(w_exec_j, 4) if w_exec_j is not None else None,
                "python3_git_worktree_reported_j": round(g_wt_j, 4) if g_wt_j is not None else None,
                "python3_energy_ratio_x": round(g_wt_j / w_exec_j, 2) if (w_exec_j and g_wt_j and w_exec_j > 0) else None,
                "posix_sh_world_fork_exec_merge_median_ms": round(w_sh_med, 3),
                "posix_sh_git_worktree_exec_commit_merge_median_ms": round(g_sh_med, 3),
                "posix_sh_latency_speedup_x": round(g_sh_med / max(w_sh_med, 1e-6), 2),
                "posix_sh_world_reported_j": round(w_sh_j, 4) if w_sh_j is not None else None,
                "posix_sh_git_worktree_reported_j": round(g_sh_j, 4) if g_sh_j is not None else None,
                "posix_sh_energy_ratio_x": round(g_sh_j / w_sh_j, 2) if (w_sh_j and g_sh_j and w_sh_j > 0) else None,
            },
        }

        out_path = repo_root / "bench" / "results" / "v021_sota_triad_bench.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))

    finally:
        meter.stop()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
