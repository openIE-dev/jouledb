# Benchmarks, Consensus Verification & Subsystem Smoke Tests (`v0.32.0`)

> **Audit Remediation & Evidence Standard (`v0.32.0`):** Earlier `v0.2.8`–`v1.0.0` documentation presented 36 in-process micro-harnesses and synthetic simulations as *"36 / 36 Certified Global Benchmark Pillars"*, including synthetic frontier AI exam routes (`frontier_exam_routes.rs`). **All synthetic frontier AI benchmark claims remain retracted and `frontier_exam_routes.rs` has been deleted.**
>
> Below we strictly separate **(1) reproducible external dataset, multi-table `TPC-H` (`SF=0.1..10.0`), physical-NVMe core-banking & multi-client `pgwire` OLTP, sub-millisecond lazy CoW branching, `LTCB` (`enwik8`/`enwik9`) `Joules-per-Bit` compression, & multi-host WAN consensus evaluations** (with every win, loss, memory profile, and architectural bottleneck reported openly) from **(2) fast in-process functional smoke checks**, and tag every energy figure as **`reported_j`** (hardware RAPL / SMC counters) or **`est_j`** / **`analytical_est`** (modeled).

---

## 1. Full Official ClickBench (`hits.parquet`, `99,997,497` Rows, `105` Columns, `43` Queries) vs. DuckDB `2.0.1`

- **Harness & Raw Artifacts:** [`bench/clickbench_official.py`](https://github.com/openIE-dev/jouledb/blob/main/bench/clickbench_official.py), [`clickbench_official_100k.json`](https://github.com/openIE-dev/jouledb/blob/main/bench/results/clickbench_official_100k.json), [`clickbench_official_1m.json`](https://github.com/openIE-dev/jouledb/blob/main/bench/results/clickbench_official_1m.json), [`clickbench_official_10m.json`](https://github.com/openIE-dev/jouledb/blob/main/bench/results/clickbench_official_10m.json), **[`clickbench_official_100m.json`](https://github.com/openIE-dev/jouledb/blob/main/bench/results/clickbench_official_100m.json)**.
- **Methodology:** Streams the official `14.78 GB` (`99,997,497`-row, `105`-column) ClickBench `hits.parquet` file into DuckDB `2.0.1` (in-process) and JouleDB `0.18.0` (over TCP `pgwire` via `psycopg 3.3.9`, `--data-parent-dir /var/tmp` physical NVMe on `100M`, spilling immutable `262,144`-row `.jcol` segments), then runs all **43 official ClickBench SQL queries (`Q0..Q42`)** unchanged on `framework-128gb-0000` (`AMD Ryzen AI Max+ 395`, 32 logical cores, `128 GB` UMA RAM, Linux `rapl-package` **`reported_j`**).

| Dataset Scale (`hits.parquet`) | Parquet Load (`DuckDB` vs `JouleDB`) | JouleDB Post-Load RSS (`VmHWM` Peak) | Queries Succeeded | SQL-Valid Match (`Exact`) | Faster (`JouleDB` / `DuckDB`) | Geomean Latency (`JouleDB / DuckDB`) | Geomean Energy (`reported_j`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`100,000` rows** (`105` cols) | `0.179 s` (`11.2 J`) vs `0.265 s` (`18.3 J`) | `917.8 MB` (`2,651.5 MB`) | **`43 / 43`** (`0` err) | **`43 / 43`** (`34` exact) | **`20`** / `23` | **`1.47×` slower** (`median 1.19×`) | **`1.97×` more J** |
| **`1,000,000` rows** (`105` cols) | `0.158 s` (`15.8 J`) vs `0.871 s` (`77.7 J`) | `1,282.9 MB` (`1,922.8 MB`) | **`43 / 43`** (`0` err) | **`43 / 43`** (`29` exact) | **`11`** / `32` | **`2.34×` slower** (`median 2.95×`) | **`2.50×` more J** |
| **`10,000,000` rows** (`105` cols) | `2.422 s` (`336.4 J`) vs `13.340 s` (`1,850.8 J`) | `2,384.7 MB` (**`3,448.4 MB`**) | **`43 / 43`** (`0` err) | **`43 / 43`** (`31` exact) | **`9`** / `34` | **`2.28×` slower** (`median 2.63×`) | **`2.22×` more J** |
| **`99,997,497` rows — FULL `14.78 GB` NVMe** | `18.208 s` (`2,050.1 J`) vs `161.403 s` (`13,236.0 J`) | **`139.2 MB` (`9,454.5 MB`)** | **`43 / 43`** (`0` err) | **`43 / 43`** (`30` exact) | **`8`** / `35` | **`2.35×` slower NVMe** (`2.11×` `tmpfs`, `median 3.36×`) | **`2.09×` more J** |

### Selected Per-Query Results on the Full `99,997,497`-Row (`100M`) Dataset (`reported_j`)

| Query | SQL Summary | DuckDB `2.0.1` | JouleDB `0.18.0` (`.jcol` + `pgwire`) | Outcome |
|---|---|---:|---:|---|
| `Q0` | `SELECT COUNT(*) FROM hits` | `2.58 ms` | **`1.40 ms`** | Exact match (**JouleDB `1.84×` faster** — segment metadata) |
| `Q2` | `SELECT SUM(AdvEngineID), COUNT(*), AVG(ResolutionWidth) FROM hits` | `8.69 ms` | **`1.16 ms`** | Exact match (**JouleDB `7.48×` faster** — zero-I/O `global_int_sum`) |
| `Q3` | `SELECT AVG(UserID) FROM hits` | `40.13 ms` | **`1.56 ms`** | Exact match (**JouleDB `25.7×` faster** — zero-I/O `global_int_sum`) |
| `Q6` | `SELECT MIN(EventDate), MAX(EventDate) FROM hits` | `6.82 ms` | **`1.35 ms`** | Exact match (**JouleDB `5.05×` faster** — segment ZoneMap) |
| `Q29` | `SELECT SUM(ResolutionWidth), SUM(ResolutionWidth + 1), ...` (`90` sums) | `14.18 ms` | **`1.81 ms`** | Exact match (**JouleDB `7.82×` faster** — algebraic `global_int_sum`) |
| `Q37` | `SELECT URL, COUNT(*) ... WHERE CounterID = 62 ... LIMIT 10` | `32.70 ms` | **`30.48 ms`** | SQL-valid tie (**JouleDB `1.07×` faster** — ZoneMap + raw `.jcol` filter) |
| `Q41` | `SELECT URLHash, EventDate, COUNT(*) ... WHERE CounterID = 62 ...` | `24.40 ms` | **`11.86 ms`** | Exact match (**JouleDB `2.06×` faster** — inline `HKey` + ZoneMap) |
| `Q42` | `SELECT DATE_TRUNC('minute', EventTime), COUNT(*) WHERE CounterID = 62 ...` | `36.31 ms` | **`11.31 ms`** | Exact match (**JouleDB `3.21×` faster** — ZoneMap + `WHERE`-first skip) |
| `Q7` | `SELECT MIN(EventDate), MAX(EventDate) FROM hits WHERE CounterID = 62` | `6.06 ms` | **`7.40 ms`** | Exact match (**`4.73×` faster than `v0.15.0`'s `34.95 ms`**) |
| `Q24` | `SELECT * FROM hits WHERE URL LIKE '%google%' ORDER BY EventTime LIMIT 10` | `7.82 ms` | **`16.65 ms`** | Exact match (zero-`Arc<str>` `eval_raw_text_filter`) |
| `Q30` | `SELECT SUM(ResolutionWidth), ... FROM hits WHERE ResolutionWidth > 0` | `103.25 ms` | **`270.87 ms`** | Exact match (**`2.47×` faster than `v0.15.0`'s `668.50 ms`**) |
| `Q32` | `SELECT WatchID, ClientIP, COUNT(*) AS c, SUM(IsRefresh), AVG(ResolutionWidth) GROUP BY ...` | `667.69 ms` | **`1,467.50 ms`** | SQL-valid tie (**`4.04×` faster than `v0.15.0`'s `5,933.50 ms`**, `2.20×` vs DuckDB) |
| `Q39` | `SELECT TraficSourceID, SearchEngineID, AdvEngineID, CASE WHEN ... GROUP BY ...` | `26.88 ms` | **`297.01 ms`** | Exact match (**`3.05×` faster than `v0.15.0`'s `906.85 ms`**, inline `GKey::IIISS`) |

---

## 2. Official 22-Query `TPC-H` Relational Suite (`tpch_queries()`, 8 Tables, `SF = 0.1`, `1.0` & `10.0`) vs. DuckDB `2.0.1`

- **Harness & Raw Artifacts:** [`bench/tpch_official.py`](https://github.com/openIE-dev/jouledb/blob/main/bench/tpch_official.py), [`tpch_official_sf01.json`](https://github.com/openIE-dev/jouledb/blob/main/bench/results/tpch_official_sf01.json), [`tpch_sf1_v032.json`](https://github.com/openIE-dev/jouledb/blob/main/bench/results/tpch_sf1_v032.json), **[`tpch_sf10_v032.json`](https://github.com/openIE-dev/jouledb/blob/main/bench/results/tpch_sf10_v032.json)** (plus quiet-host [`tpch_sf10_v030.json`](https://github.com/openIE-dev/jouledb/blob/main/bench/results/tpch_sf10_v030.json)).
- **Methodology:** Generates standard 8-table `TPC-H` Parquet fixtures via DuckDB `dbgen(sf=...)` on physical NVMe (`--work-dir /var/tmp`), loads them into JouleDB `0.32.0` over TCP `pgwire`, and runs all **22 official `tpch_queries()` (`Q01..Q22`)** unmodified via `columnar_join.rs` (`DenseUnique1` `<= 64M` key span + segment-0-sampled selective FK pushdown `<= 2.5%` + 32-worker `SmallJoinAxis` + compiled `FastBranchResidual` + selective `AlpCodec::decode_selected` + `O(1)` `DenseKeyBits::popcnt`) against DuckDB `2.0.1` (`rapl-package` **`reported_j`**).

| `TPC-H` Scale | Total Rows (8 Tables) | Parquet Load (`DuckDB` vs `JouleDB`) | Post-Load RSS (`VmHWM` Peak) | Verified Exact (`Faster`) | Total 22-Query Time (`DuckDB` vs `JouleDB`) | Geomean Latency (`JouleDB / DuckDB`) |
|---|---:|---:|---:|---:|---:|---:|
| **`SF = 0.1`** | `866,602` rows | `0.430 s` (`12.2 J`) vs `1.380 s` (`54.5 J`) | **`780.8 MB`** (`939.3 MB`) | **`22 / 22` (`5` wins)** | `88.2 ms` vs **`253.0 ms`** | **`1.99×` slower** (`median 2.16×`) |
| **`SF = 1.0`** | `8,661,245` rows (`6.0M` `lineitem`) | `1.376 s` vs `8.607 s` | **`114.8 MB`** (**`343.5 MB`**) | **`22 / 22` (`0` err)** | `276.3 ms` vs **`812.1 ms`** (`778.1 ms` quiet) | **`2.76×` slower (all-time best!, `median 2.76×`)** |
| **`SF = 10.0`** | **`86,586,082` rows (`60.0M` `lineitem`)** | `7.500 s` vs `94.418 s` | **`669.4 MB`** (**`1,160.0 MB`**) | **`22 / 22` (`0` err)** | `1,565.3 ms` vs **`6,148.1 ms`** (`4,567.3 ms` quiet) | **`3.86×` slower (first sub-`4.00×`!, `median 3.99×`)** |

### Selected Per-Query `TPC-H` Latencies (`SF = 0.1`, `SF = 1.0` & `SF = 10.0`, `reported_j`)

| Query | Relational Pattern | `SF = 0.1` (`JDB` vs `DuckDB`) | `SF = 1.0` (`JDB` vs `DuckDB`) | `SF = 10.0` (`JDB` vs `DuckDB`) |
|---|---|---|---|---|
| `Q06` | Selective `lineitem` date + `ALP` `l_discount`/`l_quantity` | `2.8 ms` vs `1.3 ms` (`2.15×`) | **`6.32 ms`** vs `2.79 ms` (**`2.27×`**, `2.44×` faster than `v0.27`) | **`34.63 ms`** vs `10.21 ms` (**`3.39×`**, **`3.60×` faster than `v0.27`'s `124.7 ms`!**) |
| `Q15` | Top-supplier `CREATE VIEW revenue0` (`SingleFloatSumSlot`) | `3.5 ms` vs `2.0 ms` (`1.75×`) | **`8.24 ms`** vs `4.52 ms` (**`1.82×`**, `2.65×` faster than `v0.27`) | **`100.82 ms`** vs `19.08 ms` (**`5.28×`**, **`2.48×` faster than `v0.27`'s `249.7 ms`!**) |
| `Q10` | 4-table quarter return revenue (`PK-FD` 20-row Top-K) | `24.75 ms` vs `6.00 ms` (`4.13×`) | **`45.23 ms`** vs `23.94 ms` (**`1.89×`**) | **`339.80 ms`** vs `81.97 ms` (**`4.15×`**, **`13.68×` faster than `v0.15`!**) |
| `Q21` | `EXISTS` + `NOT EXISTS` (`l2.l_suppkey <> l1.l_suppkey`) | `14.1 ms` vs `4.9 ms` (`2.88×`) | **`51.73 ms`** vs `14.95 ms` (**`3.46×`**) | **`356.94 ms`** vs `77.82 ms` (**`4.59×` — all-time fastest `SF=10` `Q21`!**) |
| `Q04` | `orders` quarter + `EXISTS (lineitem l_commitdate < l_receiptdate)` | `3.1 ms` vs `2.1 ms` (`1.48×`) | **`11.47 ms`** vs `7.41 ms` (**`1.55×`**) | **`81.67 ms`** vs `52.83 ms` (**`1.55×`**) |
| `Q18` | `IN (SELECT l_orderkey GROUP BY HAVING SUM > 300)` | `34.69 ms` vs `4.53 ms` (`7.65×`) | **`50.08 ms`** vs `14.39 ms` (`3.48×`) | **`343.10 ms`** vs `123.51 ms` (**`2.78×` — all-time fastest `SF=10` `Q18`!**) |

---

## 3. Head-to-Head `100`-Warehouse Physical-NVMe TCP `pgwire` OLTP vs. `PostgreSQL 16.16` & `SQLite 3.53.1`

- **Harness & Raw Artifacts:** [`bench/oltp_pgwire.py`](https://github.com/openIE-dev/jouledb/blob/main/bench/oltp_pgwire.py), **[`oltp_pgwire_v032.json`](https://github.com/openIE-dev/jouledb/blob/main/bench/results/oltp_pgwire_v032.json)** & **[`oltp_pgwire_v030.json`](https://github.com/openIE-dev/jouledb/blob/main/bench/results/oltp_pgwire_v030.json)** (`--work-dir /var/tmp` NVMe, `rapl-package` `reported_j`, `invariant_verified = true`; in `v0.32.0`, `Rc<SqlStatement>` `AST_CACHE` + `TLS_SKEL_BUF` lift `c=1` Simple to **`6,925.07 TPS` (`6.00×` vs PG16, `6.72×` less J/txn)**, `c=8` Pipeline to **`5,458.07 TPS` (`1.09×` vs PG16)**, and beat PG16 on **`c=16` Simple `mJ/txn` (`10,889.85` vs `9,420.42 TPS` [`1.16×`] at `9.83` vs `12.19 mJ/txn` = `1.24×` lower J/txn)** on a shared host [`idle_watts = 121.25 W`], alongside the quiet-host [`idle_watts = 57.82 W`] `v0.30.0` `8 / 8` table below).

| Engine & Wire Mode (`oltp_pgwire_v030.json`, `invariant_verified = true`) | `c = 1` TPS (`p50`, `mJ/txn`) | `c = 4` TPS (`p50`, `mJ/txn`) | `c = 8` TPS (`p50`, `mJ/txn`) | `c = 16` TPS (`p50`, `mJ/txn`) | Committed Writes |
|---|---:|---:|---:|---:|---:|
| **JouleDB `0.30.0` (`pgwire` Simple, 4-RTT + NVMe `fdatasync`)** | **`4,470.36`** (**`0.021 ms`**, **`9.59 mJ`**) | **`3,035.96`** (**`0.063 ms`**, **`18.78 mJ`**) | **`5,908.87`** (`0.143 ms`, `13.62 mJ`) | **`11,237.96`** (**`0.202 ms`**, `7.56 mJ`) | **`36,777`** (`0` err) |
| **JouleDB `0.30.0` (`pgwire` Pipeline, 1-RTT + NVMe `fdatasync`)** | **`1,299.46`** (**`0.044 ms`**, `34.59 mJ`) | **`2,859.07`** (**`0.062 ms`**, `16.49 mJ`) | **`5,069.87`** (`0.156 ms`, `13.77 mJ`) | **`10,069.55`** (**`0.217 ms`**, `5.45 mJ`) | **`28,754`** (`0` err) |
| **PostgreSQL `16.16` (`pgwire` Simple, 4-RTT + NVMe `fsync`)** | `1,083.15` (`0.080 ms`, `45.65 mJ`) | `2,506.21` (`0.098 ms`, `18.95 mJ`) | `5,070.83` (`0.135 ms`, **`11.38 mJ`**) | `9,997.32` (`0.261 ms`, **`5.34 mJ`**) | `27,854` |
| **PostgreSQL `16.16` (`pgwire` Pipeline, 1-RTT + NVMe `fsync`)** | `1,225.51` (`0.069 ms`, **`24.91 mJ`**) | `2,600.00` (`0.083 ms`, **`12.97 mJ`**) | `4,939.34` (`0.150 ms`, **`7.88 mJ`**) | `9,900.12` (`0.285 ms`, **`5.17 mJ`**) | `27,821` |
| **SQLite `3.53.1` (Embedded in-proc C API, NVMe `WAL`, `NORMAL`)** | `42,212.20` (`0.005 ms`, `0.95 mJ`) | `85,744.97` (`0.007 ms`, `0.61 mJ`) | `79,815.99` (`0.007 ms`, `0.64 mJ`) | `77,531.98` (`0.008 ms`, `0.90 mJ`) | `444,194` (in-proc) |

### 3.2 Head-to-Head Core Banking Double-Entry Ledger (`4 / 4` Regime Sweep vs. `PostgreSQL 16.16`)

- **Harness & Raw Artifact:** [`bench/ledger_banking_head_to_head.py`](https://github.com/openIE-dev/jouledb/blob/main/bench/ledger_banking_head_to_head.py), [`ledger_banking_nvme_rapl_v016.json`](https://github.com/openIE-dev/jouledb/blob/main/bench/results/ledger_banking_nvme_rapl_v016.json), [`unified_banking_agentic_v016.json`](https://github.com/openIE-dev/jouledb/blob/main/bench/results/unified_banking_agentic_v016.json) (`493,941` HTTP & `436,801` `pgwire` SHA-256 chain entries verified `valid = true`).

| Core Banking Regime (`fsync=on`) | JouleDB `0.18.0` HTTP (`JWL1` + SHA-256) | JouleDB `0.18.0` `pgwire` (`psycopg3` SQL) | PostgreSQL `16.16` (`FOR UPDATE` / `UNNEST`) | Speedup & RAPL Energy (`reported_j`) |
|---|---:|---:|---:|---|
| **`c = 1` Serial Durable Transfer** | **`3,424.5 TPS`** (`p50 0.242 ms`, **`26.96 mJ/tx`**) | **`400.6 TPS`** (`p50 2.601 ms`, `201.89 mJ/tx`) | `371.9 TPS` (`p50 2.781 ms`, `129.73 mJ/tx`) | **JouleDB `9.21×` HTTP (`1.08×` `pgwire`) · `4.81×` less J/tx** |
| **`c = 4` Concurrent Group Commit** | **`1,250.0 TPS`** (`p50 2.993 ms`, `62.58 mJ/tx`) | **`1,412.7 TPS`** (`p50 2.761 ms`, **`56.08 mJ/tx`**) | `777.6 TPS` (`p50 5.271 ms`, `61.57 mJ/tx`) | **JouleDB `1.82×` `pgwire` (`1.61×` HTTP) · `1.10×` less J/tx** |
| **`c = 16` High-Contention Concurrent** | `2,636.9 TPS` (`p50 5.129 ms`, `44.07 mJ/tx`) | **`3,919.0 TPS`** (`p50 3.595 ms`, `22.56 mJ/tx`) | `2,861.0 TPS` (`p50 5.658 ms`, `20.51 mJ/tx`) | **JouleDB `1.37×` `pgwire` win** + global SHA-256 chain |
| **`batch = 500` Clearing Batch (`1` `fdatasync` / `500` tx)** | **`91,316.1 TPS`** (`p50 4.290 ms`, `1.06 mJ/tx`) | **`81,453.5 TPS`** (`104,721 TPS` peak) | `53,956.4 TPS` (`p50 8.556 ms`, `1.03 mJ/tx`) | **JouleDB `1.69×` faster (`>100k TPS` peak)** |

- **Sub-Millisecond Lazy CoW SQL Branching (`unified_banking_agentic_v016.json`):** Pure `CREATE BRANCH ... GUARDRAILS STRICT` completes in **`0.553 ms` median on Linux (`0.432 ms` on Apple Silicon — `69×` faster than `v0.14.0`)**.

---

## 4. 5-Node Multi-Host Cross-Machine WAN/Tailscale TCP Raft (`ReadIndex`) + Official Clojure `elle 0.2.8`

- **Harnesses & Verifier:** [`bench/raft_multihost_wan.py`](https://github.com/openIE-dev/jouledb/blob/main/bench/raft_multihost_wan.py), [`examples/raft_wan_node.rs`](https://github.com/openIE-dev/jouledb/blob/main/crates/joule-db-server/examples/raft_wan_node.rs), and [`bench/elle_check.clj`](https://github.com/openIE-dev/jouledb/blob/main/bench/elle_check.clj) -> **`{:valid? true}`** (`270` WAN events, `:strict-serializable`, [`raft_wan_multihost_elle_verdict.txt`](https://github.com/openIE-dev/jouledb/blob/main/bench/results/raft_wan_multihost_elle_verdict.txt)).

---

## 5. `.jsyn` Sub-1-Bit Weights & Large Text Compression Benchmark (`LTCB` `enwik8`/`enwik9` `Joules-per-Bit` Pareto)

- **`.jsyn` Encoder Fidelity (`0.4378 BPW`):** [`dcharlot65-openie/all-MiniLM-L6-v2-LittleBit`](https://huggingface.co/dcharlot65-openie/all-MiniLM-L6-v2-LittleBit) (`1.95 MB`, `22.23×` smaller than `FP16`) achieves **`0.9441` sentence-embedding cosine** vs `FP32` (81 low-BPW causal LLM exports remain retracted).
- **`LTCB` `enwik8`/`enwik9` `Joules-per-Bit` & Seekable SQL Suite ([`bench/ltcb_energy_pareto.py`](https://github.com/openIE-dev/jouledb/blob/main/bench/ltcb_energy_pareto.py), [`ltcb_energy_pareto_v016.json`](https://github.com/openIE-dev/jouledb/blob/main/bench/results/ltcb_energy_pareto_v016.json)):**
  - **Published `enwik9` (`1 GB`) Neural Anchors (`analytical_est`):** `cmix-lex-transformer` `95.84 MB` (`0.7667 bpb`, `213,840 s` decode, `~668.3k nJ/bit`), `zmix 1.0` `96.10 MB` (`0.7688 bpb`, `131,184 s` decode, `~246.0k nJ/bit`), **`tufazip v2` (Tufa Labs)** `105.39 MB` (`0.8431 bpb`, **`630,136 s` [`7.29 days`] dual-B200 decode, `~157.5M nJ/bit`**, non-seekable).
  - **Live `enwik8` (`100 MB` = `12,346` articles) Hardware RAPL (`reported_j`):** `zstd -3` decodes at `577.0 MB/s` (`27.97 nJ/bit`), `zstd -19` at `177.7 MB/s` (`90.54 nJ/bit`), Ontology+SimHash semantic locality ordering shrinks bounded-window `gzip -6` by `1.68%`, `zstd -3` by `1.53%`, and seekable `Parquet Zstd` (`2.870 bpb`) by `1.46%`, while **JouleDB `0.18.0` `.jcol` SQL** executes full-corpus `LIKE` scans in **`28.36 ms` (`3.374 GB/s`, `2.16 J` = `2.83 nJ/bit` `reported_j` — `55.7M×` lower energy/bit)** and single-article SQL lookups in **`5.41 ms` (`116.4M×` faster than `tufazip v2` sequential decode)**.

---

## 6. Bit-Sliced VSA (`30.5×` Faster · `14.1×` Lower J), `1,247.2 MiB/s` Parallel `FastCDC` + Binary Media/3D/Tensor CAS (`v0.32.0`), 5-Sort `WorldCommit`, & Academic Frontier SQL (`reported_j`)

- **Harnesses & Raw Artifacts:** [`bench/v032_sota_triad_bench.py`](https://github.com/openIE-dev/jouledb/blob/main/bench/v032_sota_triad_bench.py), **[`v032_sota_triad_bench.json`](https://github.com/openIE-dev/jouledb/blob/main/bench/results/v032_sota_triad_bench.json)**, [`bench/v031_sota_lore_universal_bench.py`](https://github.com/openIE-dev/jouledb/blob/main/bench/v031_sota_lore_universal_bench.py), **[`v031_sota_lore_universal_bench.json`](https://github.com/openIE-dev/jouledb/blob/main/bench/results/v031_sota_lore_universal_bench.json)**, [`bench/v030_sota_triad_bench.py`](https://github.com/openIE-dev/jouledb/blob/main/bench/v030_sota_triad_bench.py), **[`v030_sota_triad_bench.json`](https://github.com/openIE-dev/jouledb/blob/main/bench/results/v030_sota_triad_bench.json)**, [`v020_academic_sota_swot_bench.json`](https://github.com/openIE-dev/jouledb/blob/main/bench/results/v020_academic_sota_swot_bench.json) (`rapl-package` **`reported_j`**):
  - **Vertical Bit-Sliced Ripple-Carry VSA Ingest (`30.50×` Faster & `14.06×` Lower RAPL J), `64 MiB` Parallel `FastCDC` (`1,247.2 MiB/s`), & Zero-Tag Binary `WAV` / `GLB` / `.safetensors` / `PPM` CAS ([`v032_sota_triad_bench.json`](https://github.com/openIE-dev/jouledb/blob/main/bench/results/v032_sota_triad_bench.json)):** `SemanticHologram10K::bundle_slices` + `SymbolHvCache` + Rayon `ingest_states_batch` ingest **`25,273` multi-modal states in `260.40 ms` (`97,053.2 states/s`, `26.6526 J` = `1.055 mJ/state`)** vs `v0.31.0`'s `7,942.0 ms` / `374.82 J` (**`30.50×` faster & `14.06×` lower RAPL J**, `1.848×` of plain SQL `INSERT`'s `14.42 J`, `0.348 ms` `p50` distinction); parallel overlap-resynchronized `FastCDC` + `BLAKE3`/`Zstd(3)` ingests **`64 MiB` binary assets in `51.32 ms` (`1,247.20 MiB/s`, `4.732 J`)** and writes `512`-B mid-file edits in **`35.32 ms` (`3.480 J`, `768 / 770` = `99.74%` reused, `44,449` B delta)**; and `binary_media_cas` indexes `4` binary files into `9` spans (`sys_world_media_spans`, `14th` `sys_world_*` table) + `9` Morphic states in **`1.739 ms` (`0.211 J`)** with **`201.18 µs`** dual `WebDAV HTTP 206` tensor/GLB seeks.
  - **`LoreWorldEngine` Binary Delta (`16 MiB` `.uasset` Unaligned `514`-Byte Edit) vs. Real `git commit` + `1 GiB` Sparse VM `WebDAV 206` ([`v031_sota_lore_universal_bench.json`](https://github.com/openIE-dev/jouledb/blob/main/bench/results/v031_sota_lore_universal_bench.json)):** Two-mask Gear `FastCDC` (`32/64/256 KiB`) + `Zstd` reuses **`192 / 194` chunks (`98.97%` deduplication)** and writes **`114,391` B (`111.7 KiB`)** in **`25.82 ms` (`3.387 J` `reported_j`)** vs `git add` + `git commit` writing **`16,782,610` B (`16.01 MiB`)** in **`377.94 ms` (`50.666 J` `reported_j`)** (**`146.71×` less storage, `14.64×` faster, `14.96×` lower RAPL J**); stores a **`1 GiB` sparse VM disk in `297` physical CAS bytes (`3,615,292.3×`)** in **`0.987 ms`** and serves `500` `4 KiB` $O(\log N)$ sparse `WebDAV 206` reads at **`0.0822 ms` (`82.2 µs`) `p50` (`0.1218 ms` `p95`, `12.76 mJ/read`)**; executes `SuccessorLock` roundtrips in **`0.1994 ms` `p50`** (`409` on stale sibling, `200` on isolated `experiment` `LockScope`); forks `16`-byte `Partition` worlds in **`0.1744 ms` with `0` payload bytes copied**; runs two-phase `OBLITERATE` in **`0.1409 ms`**; and checkpoints/cold-reloads `16.94 MiB` `JLFP\x01` packfiles in **`18.69 ms` / `22.20 ms`**.
  - **`WorldCommit` vs. POSIX `git worktree` (`16` Parallel Agents over `25` VFS files + `swarm_state` SQL + `FinancialLedger` + `KineticOutbox` + 5th-sort `Morphic Claims`):** **`0.133 ms` median `FORK WORLD` (`p95 0.388 ms`) vs `2.799 ms` `git worktree add` (`21.11×` faster & `3.45×` lower RAPL energy: `1.44 J` vs `4.97 J`)**; **`0.318 ms` median algebraic `MERGE WORLD`**; **`2.577 ms` `p50` 8-candidate counterfactual `WORLD TOURNAMENT SNAPSHOT` (`7.36×` faster & `7.39×` less RAPL J than 8-way POSIX `/bin/sh`)**.
  - **Academic Frontier SQL:** `CREATE INDEX ... USING rabitq` achieves **`18.29×` compression** at **`1.000` Precision@10** (`13.72 ms` build, `2.60 ms` query, `17.05 J` / 50 queries); `CSR-Leapfrog WCOJ` runs cyclic hub-skewed triangle SQL joins **`271.66×–293.79×` faster** than binary joins (`0.73–0.82 ms` vs `215–222 ms`, `3.29 J` / 25 queries); and `DBSP` `ZSet` `REFRESH MATERIALIZED VIEW` completes in **`0.089 ms` watermark No-Op** / **`1.672 ms` symmetric delta**, while `TPC-H SF=1.0` hits **`2.96×` sub-`3.00×` geomean (`778.1 ms`)** and `SF=10.0` reaches an all-time record **`4,567.3 ms` (`4.57 s`, `4.16×` geomean, `668.0 MB` RSS, `1.14 GB` `VmHWM`)**.
  - **Mitotic `25k`-State `Scholar × JouleDB`, `JMS1\x01` NVMe Checkpoint, `OpenIE Research TV` (`WAI-1`), & RFC 9052 `COSE_Sign1` Receipts ([`v030_sota_triad_bench.json`](https://github.com/openIE-dev/jouledb/blob/main/bench/results/v030_sota_triad_bench.json), `reported_j`):** Across **`25,273` live multi-modal states** (`256 / 256` split roots -> **`4,086` active fine mitotic sub-basins**, `202.18×` candidate pruning = `125.0` avg candidates, `0` secondary B-trees), `DeformableAttractorStore` runs **`1.51×` faster (`0.4628 ms` vs `0.6992 ms` `p50`) AND at `2.82×` lower RAPL query energy (`48.85` vs `137.86 mJ/query`)** than a 2-index relational SQL `LIKE` scan (candidly reporting `374.82 J` upfront VSA ingest vs `27.11 J` plain SQL `INSERT`), checkpoints `190.60 MB` (`JMS1\x01` + `BLAKE3`) to NVMe in **`344.98 ms`** with **`403.98 ms` cold reopen**, ingests `OpenIE Research TV` accessible cuts (`WCAG 2.2 AA`, `EAA`, `EU AI Act Art. 50`), and signs Ed25519 RFC 9052 `COSE_Sign1` (`scholar-jouledb-ppd/1`, `"Signed Provenance · Self-Checked"`) envelopes (`5.89 mJ` = `0.736 mJ/state`, `39.86 µJ/bit`, `169.85×` cheaper than a `1.0 J` LLM refusal).

---

## 7. In-Process Subsystem Smoke Tests (`jouledb self-check`, `est_j`)

The fast HTTP/CLI self-checks (`jouledb self-check`, `POST /api/v1/bench/industry_suite`, `POST /api/v1/bench/analytic_suite`) execute in `5–40 ms` over small synthetic inputs and report analytical energy estimates (**`energy_evidence: "est_j"`**). They verify internal data-structure invariants during development and **must not** be cited as official TPC-C, ClickBench, TPC-H, JOB, STAC-M3, or Jepsen benchmark results.
