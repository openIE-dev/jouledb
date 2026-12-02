# Client Libraries, Claude `.mcpb` Bundles & Polyglot SDKs (`v0.38.0`)

JouleDB can be accessed through standard PostgreSQL drivers (`pgwire` on `:8082`), **Claude Apps / MCP Apps (`jouledb mcp` & `/mcp`, `ui://jouledb/studio.html`, `124` SOTA tools)**, the Rust client/embedded crates, the Python `PyO3` `cp39-abi3` package, or six zero-dependency polyglot SDKs under `sdks/` (`TypeScript`, `Go`, `Java`, `.NET`, `Swift` + `visionOS`, and `C`).

## Honest Maturity & Registry Status Matrix (`v0.38.0`)

| Language / Host | Path in Repo | Size / Scope | Distribution & Public Registry Status (`v0.38.0`) |
| :--- | :--- | :--- | :--- |
| **PostgreSQL Drivers** (`Python`, `Node`, `Java`, `Go`, `C#`, `Ruby`) | Standard `psycopg3` (Simple & Extended Pipeline), `node-pg`, `JDBC`, `pgx`, `Npgsql` against `:8082` | Production client ecosystems speaking PostgreSQL v3 wire (`tests/clients/`) | Upstream registries |
| **Claude Desktop / Claude Code / Antigravity (`MCP Apps`)** | `deploy/claude-app/`, `deploy/antigravity-plugin/`, `jouledb mcp` | Built-in 5-tab `SEP-1865` Studio UI (`ui://jouledb/studio.html` `v0.38.0`, 5-device responsive) + `124` MCP tools | **`.mcpb` bundles attached to GitHub Release `v0.38.0`** (`manifest_version: "0.3"`) |
| **Rust (`1.100.1`)** | `crates/joule-db-core`, `joule-db-local`, `joule-db-client` | Full embedded storage engine + async `HttpFabricClient` | Workspace source (`jouledb` `0.38.0` on `crates.io` is the CLI binary-fetcher stub) |
| **Python (`>= 3.9`, `cp39-abi3`)** | `python/` (`PyO3` + HTTP client) | Native `cp39-abi3` Rust extension + `LoreWorldEngine` (`FastCDC`, `51`-Format Binary CAS, `SuccessorLock`, `OBLITERATE`) + `RoaringBitmap32` + `DBSP Join IVM` (`sync_tables` + `delta`) + `RegExprVM` + `Abacus Bandit` + Fused `ACORN-RaBitQ` + Incremental `GRAPH_PPR_DELTA` + `Free Join` + `Palimpzest SEM_PLAN` + `LOTUS SEM_CASCADE` + Flat-Combining OLTP + 5-sort `WorldCommit` + Bit-Sliced `Scholar × JouleDB` (`JMS1`, `OpenIE TV`, `COSE_Sign1`) | **Prebuilt `.whl` wheels (macOS ARM64/x86_64 & `manylinux_2_34_x86_64`) on GitHub Release `v0.38.0`** (**not** yet published on PyPI) |
| **TypeScript / JS** | `sdks/typescript/` | Zero-dep `fetch` wrapper + full `.d.ts` types over `/api/v1/*` (`LoreWorldEngine` + `51`-Format Binary CAS + `RoaringBitmap32` + `DBSP Join IVM` + `RegExprVM` + `Abacus Bandit` + Fused `ACORN-RaBitQ` + Incremental `GRAPH_PPR_DELTA` + `Free Join` + `Palimpzest SEM_PLAN` + `LOTUS SEM_CASCADE` + Flat-Combining OLTP + `WorldCommit` + `Scholar × JouleDB`) | **`openie-jouledb-0.38.0.tgz` attached to GitHub Release `v0.38.0` + GitHub Packages npm** (**not** yet published on public npmjs) |
| **Go** | `sdks/go/jouledb.go` | Zero-dep `net/http` client covering SQL, `LoreWorldEngine` CAS/`51`-Format Media/Locks/Obliterate, `RoaringUpsert`/`RoaringIntersect`, `DbspJoinSyncTables`/`DbspJoinDelta*`, `RegVmEval`, `AbacusCalibrate`, `AcornRabitq*`, `PprIncremental*`, `Free Join`, `Palimpzest`, `LOTUS SEM_CASCADE`, `OltpCombinerStats`, `WorldCommit`, & `Scholar × JouleDB` | In-repo Go module (`v0.38.0`) |
| **C99 / C++20** | `crates/joule-db-c` & `sdks/c/jouledb_universal.h` | Native `cdylib` FFI + single-header POSIX/Winsock HTTP `POST`/`GET`, `LoreWorldEngine` CAS/`51`-Format Media/Locks/Obliterate, `roaring_upsert`/`roaring_intersect`, `dbsp_join_sync_tables`/`dbsp_join_delta_apply`, `reg_vm_eval`, `abacus_calibrate`, `acorn_rabitq_search`, `ppr_incremental_delta`, `Free Join`, `LOTUS SEM_CASCADE`, `oltp_combiner_stats`, `JMS1`, & `COSE_Sign1` verify helpers | In-repo source (`v0.38.0`) |
| **Swift (`macOS`, `iOS`, `tvOS`, `visionOS`)** | `sdks/swift/` | Async/await `URLSession` `actor` client supporting Apple Vision Pro (`visionOS`), iPad, iPhone, & Mac (`LoreWorldEngine` + `51`-Format CAS + `roaringUpsert`/`roaringIntersect` + `dbspJoinSyncTables`/`dbspJoinDelta*` + `regVmEval` + `abacusCalibrate` + `acornRabitq*` + `pprIncremental*` + `Free Join` + `Palimpzest` + `LOTUS SEM_CASCADE` + `oltpCombinerStats` + `WorldCommit` + `Scholar`) | In-repo SwiftPM source (`v0.38.0`) |
| **Java (`17+`)** | `sdks/java/` | Zero-dep `java.net.http.HttpClient` wrapper covering SQL, `LoreWorldEngine`, `51`-Format CAS, `roaringUpsert`/`roaringIntersect`, `dbspJoinSyncTables`/`dbspJoinDelta*`, `regVmEval`, `abacusCalibrate`, `acornRabitq*`, `pprIncremental*`, `Free Join`, `Palimpzest`, `LOTUS SEM_CASCADE`, `oltpCombinerStats`, `WorldCommit`, & `Scholar × JouleDB` | In-repo Maven source (`v0.38.0`) |
| **C# / .NET (`8.0+`)** | `sdks/dotnet/` | Async `HttpClient` + `JsonDocument` wrapper covering SQL, `LoreWorldEngine`, `51`-Format CAS, `RoaringUpsertAsync`/`RoaringIntersectAsync`, `DbspJoinSyncTablesAsync`/`DbspJoinDelta*Async`, `RegVmEvalAsync`, `AbacusCalibrateAsync`, `AcornRabitq*Async`, `PprIncremental*Async`, `Free Join`, `Palimpzest`, `LOTUS SEM_CASCADE`, `OltpCombinerStatsAsync`, `WorldCommit`, & `Scholar × JouleDB` | In-repo `.csproj` (`v0.38.0`; **not** published on NuGet) |

### Installing Prebuilt `v0.38.0` Python Wheel or TypeScript Tarball from GitHub Releases

```bash
# Python (>= 3.9, macOS Apple Silicon/Intel or Linux x86_64 glibc >= 2.34)
pip install https://github.com/openIE-dev/jouledb/releases/download/v0.38.0/jouledb-0.38.0-cp39-abi3-manylinux_2_34_x86_64.whl

# Node.js / Bun / Deno
npm install https://github.com/openIE-dev/jouledb/releases/download/v0.38.0/openie-jouledb-0.38.0.tgz
```
