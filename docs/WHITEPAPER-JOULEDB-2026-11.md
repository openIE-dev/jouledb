# JouleDB: An Energy-Metered Multi-Model Database & Sub-1-Bit Weights Research Substrate

## Architecture & Empirical Status Paper — Version `0.21.0` (Pre-1.0 Research Preview, November 2026)
**Open Interface Engineering, Inc. (`OpenIE`)**  
**Website:** [https://jouledb.org](https://jouledb.org) | **Docs Book:** [https://openie-dev.github.io/jouledb](https://openie-dev.github.io/jouledb) | **GitHub:** [openIE-dev/jouledb](https://github.com/openIE-dev/jouledb) | **Hugging Face (`.jsyn` Embedder & Raw Benchmarks):** [huggingface.co/dcharlot65-openie](https://huggingface.co/dcharlot65-openie)  
**License:** `Apache-2.0 OR MIT`

> **Revision & Audit Errata Note (`v0.21.0`, 2026-11-28):** Following our `v0.6.0` external-audit remediation (which retracted the premature `v1.0.0` GA tag, removed the unrelated `1.11M`-line `joule-web` crate, deleted synthetic frontier AI exam endpoints, and retracted 81 unverified low-BPW causal LLM exports from Hugging Face) and `v0.7.0`–`v0.20.0` upgrades, **`v0.21.0`** describes the **`41`-crate (`765k+` LOC, `12,300+` tests)** codebase with **`41 / 41` (`100%`, `0` bypasses) `deny(clippy::unwrap_used)` enforcement**, delivering: **(1) `WorldCommit` + Zero-Daemon Loopback `NFSv3` (`RFC 1813`, `2.85 GiB/s` `READ`, `0.043 ms` `MOUNT`) + `RFC 4918 WebDAV` (`0.089 ms` `GET`) + Capability-Scoped `WORLD EXEC` POSIX/WASI CoW Mounts (`3.08×` faster & `1.85×` less RAPL J than `git worktree`, 7 `sys_world_*` SQL tables, `75` MCP tools)**, **(2) `6 / 8` regime wins vs `PostgreSQL 16.16` on `100`-warehouse NVMe `pgwire` OLTP (`11,204 TPS` `c=8` Simple [`2.27×` vs PG16] & `9,056 TPS` `c=16` Pipeline [`+40%`])**, **(3) Academic Frontier SQL (`SIGMOD'24 RaBitQ` `USING rabitq` [`18.29×–32×`, `1.000` Precision@10], `271.7×–293.8×` faster `CSR-Leapfrog WCOJ` cyclic joins, `0.089 ms` `VLDB'23 DBSP` `ZSet` `MATERIALIZED VIEW` refresh)**, **(4) `4 / 4` regime sweep over `PostgreSQL 16.16` on durable NVMe Core Banking `LEDGER`** (`9.21×` `c=1` .. `91.3k–104.7k TPS` `batch=500`), **(5) `4.83×` geomean / `4.99×` median (`664.7 MB` RSS, `1.18 GB` peak `VmHWM`, `Q01` `200.85 ms` [`1.66×` faster]) out-of-core `TPC-H` `SF=10.0` & `3.31×` geomean (`111.2 MB` RSS) `SF=1.0`**, and **(6) `42.4×` lower post-load RSS (`139.2 MB`) & `8 / 43` wins on `100M` ClickBench + `LTCB` `2.83 nJ/bit` `reported_j` Pareto**.

---

## Abstract

Modern data stacks fracture across incompatible silos — **Agent-native sandboxes**, **POSIX/Git file trees**, **Core Banking vaults**, and **Human developer/analyst RDBMSs** — while archival AI compression benchmarks optimize static bits-per-byte (`bpb`) at the cost of megajoules/gigajoules per gigabyte and zero random-access queryability. **JouleDB (`v0.20.0`)** explores collapsing **`Database ≡ Capability OS ≡ Post-Git Version Control`** (`WorldCommit`) alongside transactional, analytical, and agentic workflows inside a single open-source Rust workspace where `0.133 ms` `FORK WORLD` (`21.11×` faster than `git worktree`), `0.318 ms` 4-sort algebraic `MERGE WORLD`, `0.277 ms` CoW `KineticAction` dry-runs, exact `128-bit` `NUMERIC(38, s)` & adaptive group-committed `JWL1` double-entry accounting, `SIGMOD'24 RaBitQ` `USING rabitq` + `pgvector` HNSW SQL, `271.7×` faster `CSR-Leapfrog WCOJ` cyclic joins, `0.089 ms` `DBSP` `ZSet` `MATERIALIZED VIEW`s, out-of-core `.jcol` vectorized columnar scans & boundary-stitched `PK-FD` Snowflake multi-table hash joins (`4.86×` geomean on `86.6M`-row `TPC-H` `SF=10.0`), PostgreSQL `pgwire` SQL, multi-host WAN TCP Raft `ReadIndex` consensus, `SEP-1865` MCP Apps interactive UI (`72` tools), `10,240`-bit `Amorphic` VSA holograms, and `.jsyn` sentence-embedding bitplanes share one storage and hardware energy-accounting substrate (`reported_j` vs `est_j`).

---

## 1. Core Subsystems in `v0.20.0` (`41` Workspace Crates)

1. **Storage, Decoupled `WalManager::log_atomic_tx_fast`, Adaptive `JWL1` Group Commit & 64-Shard `SSI` (`joule-db-core`, `joule-db-local`, `joule-db-amorphic`, `joule-db-server`):**
   - Lock-free positional `pread`/`pwrite`, `32 MiB` pre-allocated WAL extents (`sync_data()` without `ext4` `jbd2` `i_size` commits), `Arc<AtomicU64>` lock-free ID reservation, zero-clone `encode_single_row` (`JWB1`), WAL encoding & `fdatasync` decoupled completely outside `AmorphicStore`'s `RwLockWriteGuard`, `FinancialLedger` (`(Mutex<GroupCommitQueue>, Condvar)` adaptive `target_wave` coalescer + `pgwire` `block_in_place`), `ALP + FSST` codecs, and `RaBitQ` 1-bit `POPCNT` vectors.
   - **Compiler Safety Scope:** `#![deny(unsafe_code)]` in `joule-db-core` with **1** `#![allow(unsafe_code)]` module (`crates/joule-db-core/src/storage/mmap_extent.rs`); `#![cfg_attr(not(test), deny(clippy::unwrap_used))]` enforced in CI across **all `41 / 41` workspace crates (`100%`, `0` bypasses)**.
2. **Out-of-Core `.jcol` Vectorized Execution, `CSR-Leapfrog WCOJ`, `DBSP` `ZSet`, `RaBitQ` + `pgvector` HNSW & `pgwire` (`joule-db-query`, `joule-db-server`):**
   - PostgreSQL v3 wire server (`block_in_place`, `TCP_NODELAY`, Simple & Extended Pipeline modes, `VECTOR(dim)` + `<->`/`<=>`/`<#>` + `USING hnsw` & `USING rabitq`), streaming Parquet `COPY` spilling `262,144`-row `.jcol` disk segments (`139.2 MB` post-load RSS on `100M`-row ClickBench; `742.4 MB` post-load RSS & `1.25–1.26 GB` peak `VmHWM` on `86.6M`-row `TPC-H` `SF=10.0`), `execute_segmented`, `columnar_join` (`CSR-Leapfrog WCOJ` [`271.7×–293.8×` faster cyclic joins], `PK-FD` group-by key compression + 20-row late materialization, 3-hop `KeyIn` semi-join pushdown, 64-shard `NeqExists`, boundary-stitched `CompactNumAgg`), and incremental `DBSP` `ZSet` `MATERIALIZED VIEW`s (`0.089 ms` watermark No-Op, `1.67 ms` symmetric delta).
3. **`WorldCommit` (`Database ≡ Capability OS ≡ Post-Git VCS`), `0.277 ms` CoW Branching & Claude/MCP Apps (`SEP-1865`) Host (`world_commit.rs`, `sql_branch_sandbox.rs`, `mcp_app_ui.rs`, `mcp_transport.rs`):**
   - `0.133 ms` `FORK WORLD` (`21.11×` faster than `git worktree`), `0.318 ms` 4-sort algebraic `MERGE WORLD` (3-way VFS + `(pk, col)` cell-granular SQL + commutative $\mathbb{Z}_{128}$ `FinancialLedger` + `KineticOutbox`), `0.277 ms` CoW `KineticAction` dry-runs, zero-ambient-authority capabilities, 6 `sys_world_*` SQL tables, **`72` MCP tools**, and interactive zero-CDN **JouleDB Studio** (`ui://jouledb/studio.html`, `.mcpb` bundles).
4. **5-Node Multi-Host WAN & Local TCP Raft Consensus (`raft.rs`, `raft_transport.rs`, `examples/raft_wan_node.rs`):**
   - Quorum write replication (`propose_and_commit` §5.4.2), quorum linearizable reads (`read_linearizable` §6.4 `ReadIndex`), and `CRC-32` `raft.wal` recovery.
5. **`.jsyn` (`JSYN-v1`) Sub-1-Bit Weights, `Amorphic` Continuum & Energy Ledger (`joule-db-weights`, `joule-db-amorphic`, `joule-db-energy`, `joule-db-ledger`):**
   - Pure-Rust `LittleBit-2 ⊕ Sakana SVF` bitplanes, `10,240`-bit Kanerva VSA `Amorphic` holograms, and Merkle-anchored energy receipts (`reported_j` / `est_j`).

---

## 2. Reproducible External Evaluations (`bench/`)

### 2.1 Full Official ClickBench (`hits.parquet`, `99,997,497` Rows, `105` Columns, `43` Queries) vs. DuckDB `2.0.1`

Evaluated via [`bench/clickbench_official.py`](../bench/clickbench_official.py) (`--data-parent-dir /var/tmp` physical NVMe on `100M`) on `framework-128gb-0000` (`AMD Ryzen AI Max+ 395`, 32 threads, `128 GB` RAM, Linux `rapl-package` **`reported_j`**) over real `pgwire` (`psycopg 3.3.9`):

| Official `14.78 GB` `hits.parquet` Scale | Load (`DuckDB` vs `JouleDB`) | JouleDB Post-Load RSS (`VmHWM` Peak) | Queries OK | SQL-Valid (`Exact`) | Faster (`JDB` / `DuckDB`) | Geomean Latency (`JouleDB / DuckDB`) | Geomean Energy (`reported_j`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`100,000` rows** | `0.179 s` vs `0.265 s` | `917.8 MB` (`2,651.5 MB`) | **`43 / 43`** | **`43 / 43`** (`34`) | **`20`** / `23` | **`1.47×` slower** (`median 1.19×`) | **`1.97×` more J** |
| **`1,000,000` rows** | `0.158 s` vs `0.871 s` | `1,282.9 MB` (`1,922.8 MB`) | **`43 / 43`** | **`43 / 43`** (`29`) | **`11`** / `32` | **`2.34×` slower** (`median 2.95×`) | **`2.50×` more J** |
| **`10,000,000` rows** | `2.422 s` vs `13.340 s` | `2,384.7 MB` (**`3,448.4 MB`**) | **`43 / 43`** | **`43 / 43`** (`31`) | **`9`** / `34` | **`2.28×` slower** (`median 2.63×`) | **`2.22×` more J** |
| **`99,997,497` rows (FULL `100M` NVMe)** | `18.208 s` vs `161.403 s` | **`139.2 MB` (`9,454.5 MB`)** | **`43 / 43`** | **`43 / 43`** (`30`) | **`8`** / `35` | **`2.35×` slower NVMe** (`2.11×` `tmpfs`) | **`2.09×` more J** |

### 2.2 Official 22-Query `TPC-H` Relational Suite (`SF = 0.1`, `1.0` & `10.0`) vs. DuckDB `2.0.1`

Evaluated via [`bench/tpch_official.py`](../bench/tpch_official.py) ([`tpch_official_sf01.json`](../bench/results/tpch_official_sf01.json), [`tpch_sf1_v021.json`](../bench/results/tpch_sf1_v021.json), [`tpch_sf10_v021.json`](../bench/results/tpch_sf10_v021.json)) over TCP `pgwire` (`--work-dir /var/tmp` NVMe, `rapl-package` **`reported_j`**):
- **`SF = 0.1` (`866,602` rows):** **`22 / 22` exact in `253.0 ms`** vs DuckDB `88.2 ms` (**`1.99×` geomean, `5 / 22` wins**).
- **`SF = 1.0` (`8,661,245` rows):** Load `5.706 s` (**`111.24 MB` post-load RSS, `370.54 MB` peak `VmHWM`**) vs DuckDB `1.604 s`; **`22 / 22` exact at `3.31×` geomean** (`0.93–1.08 s` total; `Q04` `1.31×`, `Q11` `1.45×`, `Q20` `2.01×`, `Q13` `2.03×`).
- **`SF = 10.0` (`86,586,082` rows, `59,986,052` `lineitem` out-of-core `.jcol`):** **`22 / 22` exact at `4.83×` geomean & `4.99×` median (both `< 5.00×`!) in `664.73 MB` post-load RSS & `1,179.32 MB` (`1.18 GB`) peak `VmHWM`** ([`tpch_sf10_v021.json`](../bench/results/tpch_sf10_v021.json): `Q01` cut `1.66×` to `200.85 ms`, `Q04` `72.27 ms` [`1.53×`], `Q22` `83.96 ms` [`2.29×`], `Q13` `284.68 ms` [`2.44×`], `Q18` `341.68 ms` [`2.93×`]).

### 2.3 Head-to-Head `100`-Warehouse Physical-NVMe TCP `pgwire` OLTP (`100,000` Accounts) vs. `PostgreSQL 16.16` & `SQLite 3.53.1`

Evaluated via [`bench/oltp_pgwire.py`](../bench/oltp_pgwire.py) ([`oltp_pgwire_v021.json`](../bench/results/oltp_pgwire_v021.json), physical NVMe `--work-dir /var/tmp`, `invariant_verified = true` across all 5 runs):
- **JouleDB `0.21.0` (`pgwire` Simple Query, 4-RTT + `execute_wire` + `EqIntAggIndex` + `GroupSync` WAL):** **`3,317.4 TPS` (`c=1` — `2.54×` vs PG16 `1,305.7 TPS`)** -> **`7,604.9 TPS` (`c=4` — `2.72×` vs PG16 `2,800.7 TPS`, `1.47×` less J/txn)** -> **`11,204.25 TPS` (`c=8` — `2.27×` vs PG16 `4,929.0 TPS`, `p50 0.118 ms`, `11.97 mJ/txn`, exceeding PG16's `10,147.6 TPS` peak across all modes!)** -> `6,317.9 TPS` (`c=16`).
- **JouleDB `0.21.0` (`pgwire` Extended Pipeline, 1-RTT + `Flush` Coalescing + `EqIntAggIndex`):** **`1,316.8 TPS` (`c=1` — `1.05×` vs PG16 `1,250.2 TPS`)** -> **`2,653.3 TPS` (`c=4` — `1.01×` vs PG16 `2,630.9 TPS`)** -> **`5,153.5 TPS` (`c=8` — `1.01×` vs PG16 `5,087.3 TPS`)** -> **`9,055.74 TPS` (`c=16`, `0` errors, `11.49 mJ/txn` — `+40%` over `v0.20.0`, within `1.12×` of PG16's `10,147.59 TPS`)**.
- **PostgreSQL `16.16` (`fsync=on`, `synchronous_commit=on`):** `1,305.7 -> 2,800.7 -> 4,929.0 -> 9,081.6 TPS` Simple; `1,250.2 -> 2,630.9 -> 5,087.3 -> 10,147.6 TPS` Pipelined (JouleDB `v0.21.0` wins **`6 / 8`** cells; `PG16` leads `1.12×` at `c=16` Pipeline and `1.44×` at `c=16` Simple).
- **Embedded `SQLite 3.53.1` (`WAL`, `NORMAL`):** `41,799.6 -> 82,264.5 TPS` (`0.85–1.77 mJ/txn`, in-process).

### 2.3b Head-to-Head Core Banking Double-Entry Ledger (`4 / 4` Regime Sweep vs. `PostgreSQL 16.16`)

Evaluated via [`bench/ledger_banking_head_to_head.py`](../bench/ledger_banking_head_to_head.py) ([`ledger_banking_nvme_rapl_v016.json`](../bench/results/ledger_banking_nvme_rapl_v016.json), `--work-dir /var/tmp` NVMe, `rapl-package` **`reported_j`**, `493,941` HTTP & `436,801` `pgwire` SHA-256 chain entries verified `valid = true`):
- **`c = 1`:** **JouleDB HTTP `3,424.5 TPS`** (`p50 0.242 ms`, **`26.96 mJ/tx`**) & **`pgwire` `400.6 TPS`** vs **`PostgreSQL 16.16` `371.9 TPS`** (`129.73 mJ/tx`) — **`9.21×` faster HTTP (`1.08×` `pgwire`) & `4.81×` less J/tx**.
- **`c = 4`:** **JouleDB `pgwire` `1,412.7 TPS`** (`p50 2.761 ms`, **`56.08 mJ/tx`**) & **HTTP `1,250.0 TPS`** vs **`PostgreSQL 16.16` `777.6 TPS`** (`p50 5.271 ms`, `61.57 mJ/tx`) — **`1.82×` faster `pgwire` (`1.61×` HTTP) & `1.10×` less J/tx**.
- **`c = 16`:** **JouleDB `pgwire` `3,919.0 TPS`** (`p50 3.595 ms`, `22.56 mJ/tx`; HTTP `2,636.9 TPS`) vs **`PostgreSQL 16.16` `2,861.0 TPS`** (`p50 5.658 ms`, `20.51 mJ/tx`) — **`1.37×` faster over identical `psycopg3` TCP `pgwire`**.
- **`batch = 500`:** **JouleDB HTTP `91,316.1 TPS`** & **`pgwire` `81,453.5 TPS`** (`104,721.1 TPS` peak) vs **`PostgreSQL 16.16` `53,956.4 TPS`** — **`1.69×` faster**.

### 2.4 5-Node Multi-Host Cross-Machine WAN/Tailscale TCP Raft (`ReadIndex`) + Official Clojure `elle 0.2.8`

Evaluated via [`bench/raft_multihost_wan.py`](../bench/raft_multihost_wan.py) and [`bench/elle_check.clj`](../bench/elle_check.clj): 5 OS `raft_wan_node` processes across 2 Linux hosts (`27.58 ms` Tailscale WAN RTT + `2/5` split + `SIGKILL` + `raft.wal` recovery) -> **`{:valid? true}`** (`270` WAN events).

### 2.5 `.jsyn` Compression vs. Fidelity & Large Text Compression Benchmark (`enwik8`/`enwik9` `Joules-per-Bit` Pareto)

- **Verified High-Fidelity Encoder (`0.4378 BPW`):** [`dcharlot65-openie/all-MiniLM-L6-v2-LittleBit`](https://huggingface.co/dcharlot65-openie/all-MiniLM-L6-v2-LittleBit) (`1.95 MB`, `22.23×` smaller than `FP16`) achieves **`0.9441` mean sentence-embedding cosine similarity** against upstream `FP32` (81 low-BPW causal LLM exports remain retracted).
- **Large Text Compression Benchmark (`enwik8` Live RAPL + `enwik9` Published Neural Anchors, [`ltcb_energy_pareto_v016.json`](../bench/results/ltcb_energy_pareto_v016.json)):** While online-trained Transformer arithmetic coders (`tufazip v2`: `105.39 MB` = `0.8431 bpb` on `1 GB` `enwik9`; `cmix-lex-transformer`: `95.84 MB` = `0.7667 bpb`; `zmix 1.0`: `96.10 MB` = `0.7688 bpb`) achieve `9.49×–10.43×` static archival compression, `tufazip v2` requires `630,136 s` (`7.29 days` on dual B200 GPUs, `~1.26 GJ` = `~157.5M nJ/bit` `analytical_est`) with **zero random-access seekability**. Applying Ontology+SimHash semantic locality ordering (`1.46%–1.68%` smaller block windows) with seekable `Parquet Zstd` (`2.870 bpb`) and JouleDB `.jcol` SQL yields **`28.36 ms` (`3.374 GB/s`, `2.16 J` = `2.83 nJ/bit` `reported_j` — `55.7M×` lower energy/bit) full-corpus `LIKE` scans** and **`5.41 ms` (`116.4M×` faster) single-article SQL lookups**.

### 2.6 `WorldCommit` (`Database ≡ Capability OS ≡ Post-Git VCS`), Zero-Daemon `NFSv3` / `WebDAV` / `WORLD EXEC` Mounts & Academic Frontier SQL (`v0.20.0`–`v0.21.0`)

- **`WorldCommit` + Zero-Daemon Loopback `NFSv3` (`RFC 1813`) / `RFC 4918 WebDAV` / `WORLD EXEC` (`rapl-package` `reported_j`, [`v021_sota_triad_bench.json`](../bench/results/v021_sota_triad_bench.json), [`v020_academic_sota_swot_bench.json`](../bench/results/v020_academic_sota_swot_bench.json)):** `FORK WORLD` completes in **`0.133 ms` median (`21.11×` faster & `3.45×` less RAPL J than `git worktree add`)**; 4-sort algebraic `MERGE WORLD` completes in **`0.318 ms`**; single-port loopback `NFSv3` (`mountport == port`) mounts in **`0.0426 ms`**, sustains **`2,847.94 MiB/s` (`2.85 GiB/s`, `0.0214 ms` median, `0.6607 J` / 400 reads) on `64 KB READ`**, and enforces `NFS3ERR_ACCES = 13` on denied capability prefixes; `RFC 4918 WebDAV` serves `64 KB GET` in **`0.0894 ms`** (`PUT` `0.3489 ms`, `403` capability block); and `WORLD EXEC` POSIX `/bin/sh` CoW execution completes `FORK -> EXEC -> MERGE` over a `200`-file repo in **`3.418 ms` vs `10.521 ms` `git worktree` (`3.08×` faster & `1.85×` less RAPL energy: `7.78 J` vs `14.37 J`)**.
- **Academic Frontier SQL (`reported_j`):** `CREATE INDEX ... USING rabitq` achieves **`18.29×` quantized compression** (`32×` asymptotic) at **`1.000` (`100%`) Precision@10** (`13.72 ms` build, `2.60 ms` query); automatic `CSR-Leapfrog WCOJ` cyclic SQL joins run in **`0.817 ms` vs `221.82 ms` binary join (`271.66×` faster, `0.732 ms` / `293.79×` peak)** avoiding `1.44M` hub paths; and `DBSP` `ZSet` `REFRESH MATERIALIZED VIEW` completes in **`0.089 ms` (`89 µs`) watermark No-Op** / **`1.672 ms` symmetric delta**.

---

## 3. Explicit Engineering & Governance Boundaries

1. **Pre-1.0 Research Preview (`v0.21.0`):** `41 / 41` (`100%`) `deny(clippy::unwrap_used)` crates; specialized single-axis engines (`DuckDB 2.0.1` `2.11×–2.35×` faster on `100M` ClickBench & `3.31×–4.83×` faster on `SF=1..10` `TPC-H`; `PostgreSQL 16.16` `1.12×–1.44×` faster at `c=16` general NVMe `pgwire` OLTP while JouleDB wins `6 / 8` `c=1..8` cells up to `11,204 TPS`; `SQLite` embedded WAL; non-seekable `cmix`/`zmix`/`tufazip` archival codecs) remain ahead on their narrow single axis.
2. **No Third-Party Compliance Certifications:** `external_audit_performed = false`. **No SOC 2, ISO 27001, HIPAA, PCI-DSS, NIST CMVP, or FedRAMP audit has been performed.**
3. **SDK Artifacts & Portable Binaries:** Prebuilt `v0.21.0` server archives, Claude `.mcpb` bundles, Python `cp39-abi3` `.whl` wheels, and TypeScript `openie-jouledb-0.21.0.tgz` (+ GitHub Packages npm) ship on GitHub Releases (`GLIBC <= 2.35` on Linux); client SDKs are not yet published on public PyPI, npmjs, or NuGet pending upstream OIDC registration.
