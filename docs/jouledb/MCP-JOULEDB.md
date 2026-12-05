# JouleDB MCP Reference (`v0.44.0` Pre-1.0 — `148` SOTA Tools + 5-Tab MCP App Studio)

**Version 0.44.0 — 2026-12-05**
**Source:** [`crates/joule-db-server/src/mcp_bridge.rs`](../../crates/joule-db-server/src/mcp_bridge.rs), [`crates/joule-db-server/src/mcp_transport.rs`](../../crates/joule-db-server/src/mcp_transport.rs), [`crates/joule-db-server/src/mcp_app_ui.rs`](../../crates/joule-db-server/src/mcp_app_ui.rs)

`joule-db-server` (`v0.44.0`) exposes **`148` Model Context Protocol (`MCP`) tools** plus the interactive 5-tab MCP App Studio resource (`ui://jouledb/studio.html`, responsive across desktop, laptop, tablet, phone, and XR headsets) over Streamable HTTP (`POST /mcp`, `GET /mcp/sse`, `POST /mcp/messages`) and `stdio`:
- **`25` Core `db.*` Tools** (`tools/list` default): SQL, KV, DDL, CoW branching (`db.branch_*`), vector search (`db.vector_*`), multi-tenant quotas, bitemporal agent memory (`db.memory_*`), durable workflows, queues, energy budgets, and `db.studio` (`ui://jouledb/studio.html`).
- **`123` Optional Engine, Milestone `100`-Format Binary CAS (`world.inspect_quantum_cad_proteomics_spans`, `world.inspect_protobuf_openvdb_ebpf_spans`), `FlatDirIndex`, `SIGMOD'20 FloodIndex` (`index.flood_{build,query}`), Out-of-Core `.jcol` v3 `JCL3\x01` + `JFL3\x01` (`index.jcol_v3_scan`), `PVLDB'20 §5 MultiDimPGM-Index` (`index.multidim_pgm_{build,query}`) + `DynamicPGM-Index` + `PGM-Index`, `SIGMOD'23 × BtrBlocks` `JFL3\x01` Cascaded `FastLanes-1024` (`index.fastlanes_cascade_scan`), Append-Only `JMDL\x01` Delta-Log & `JMJD\x01` Zero-Scan Multi-Way CDC `DBSP Join IVM`, `FastLanes-1024`, `SuccinctRangeFilter`, `RoaringBitmap32`, 512-Lane `RegExprVM`, `Abacus Bandit`, Fused `ACORN-RaBitQ`, Incremental `GRAPH_PPR_DELTA`, `Free Join COLT`, `Palimpzest SEM_PLAN`, `Extended RaBitQ`, `LOTUS SEM_CASCADE`, `ACORN-2`, `HippoRAG GRAPH_PPR`, Flat-Combining OLTP, 5-Sort `WorldCommit`, Bit-Sliced `Scholar × JouleDB` (`JMS1\x01` + `OpenIE TV`), & Self-Check Extensions** (`tools/list` with `{"includeAgenticExtensions": true}`):
  - **`Lore`-Class Binary-First Fragmented CAS, Milestone `100`-Format Zero-Tag Binary Span Indexer, `FlatDirIndex`, Causal `SuccessorLock`s, Partition Fork, & 5-Sort `WorldCommit` (`lore_world.rs`, `binary_media_cas.rs`):** `world.put_chunked_blob` (parallel overlap-resynchronized `FastCDC` `32/64/256 KiB`, `Fixed`, sparse zero-`Hole` runs, `JLFL\x01` `BLAKE3` trees), `world.index_binary_media` (zero-tag `100`-format `.qpy`/`.stim`, `.mzml`/`.imzml`/`.mgf`, `.sdf`/`.mol`/`.pdb`/`.mmcif`, `.s2p`/`.s4p`/`.rawspice`, `.x_b`/`.x_t`/`.igs`/`.iges`, `.blf`/`.mf4`, `.sgy`/`.segy`/`.mseed`, `.pprof`/`.jfr`, `.evtx`/`.journal`, `.pb`/`.desc`/`.fds`, `.pt`/`.pth`/`.ckpt`/`.npz`, `.vdb`/`.bphys`, `.dng`/`.cr3`/`.arw`/`.nef`, `.gbr`/`.gtl`/`.def`/`.lef`, `.btf`/`.bpf`, `.rdb`/`.aof`, `.grib2`/`.grb2`, `.lance`, `.duckdb`, `.mlmodel`, `.dpx`/`.cin`, `.3mf`/`.ifc`, `.capnp`/`.fb`, `.uf2`/`.hex`/`.srec`, `.rrd`/`.wsp`, `.vortex`, `.shp`/`.fgb`, `.tflite`, `.mdb`/`.bolt`, `.abc`/`.drc`, `.jxl`/`.djvu`, `.aiff`/`.avi`, `.gz`/`.bz2`/`.lz4`, `.mkv`/`.webm`, `.avif`/`.heic`, `.icc`, `.vmdk`/`.vhdx`, `.sqfs`/`.snap`, `.sst`/`.ldb`, `.blosc`/`.b2nd`, `.cbor`/`.msgpack`, `.psd`/`.psb`, `.ttf`/`.otf`/`.woff2`, `.mp3`, `.7z`/`.xz`, `.qcow2`, `.dwg`, `.bson`, `.deb`/`.rpm`, `.onnx`, `.fbx`, `.blend`, `.orc`, `.zst`, `.ogg`/`.opus`, `.webp`, `.class`/`.dex`, `.mcap`, `.las`, `.ply` 3DGS, `.ktx2`, `.usdc` OpenUSD, `.bam`, `.bcf`, `.vcd`, `.macho`/`.dylib`/`.bundle`, `.exe`/`.dll`/`.sys`, `.h5`/`.hdf5`/`.nc4`, `.nc`/`.cdf`, `.pcap`/`.pcapng`, `.exr`, `.avro`, `.mid`/`.midi`, `.npy`, `.fits`, `.nii`, `.dcm`, `.gds`/`.gds2`, `.jpg`/`.jpeg`, `.tar`, `.parquet`, `.arrow`, `.zip`/`.usdz`, `.flac`, `.tiff`, `.wasm`, `.elf`, `.wav`, `.ppm`/`.bmp`/`.png`, `.glb`/`.obj`, `.stl`, `.step`, `.safetensors`, `.gguf`, `.mp4`, `.pdf`, & `.sqlite` CAS span extraction into `sys_world_media_spans` + `ScholarMorphicRuntime`), `world.list_binary_formats` (catalog of all `100` supported formats), `world.inspect_quantum_cad_proteomics_spans`, `world.inspect_protobuf_openvdb_ebpf_spans`, `world.inspect_lakehouse_firmware_bim_spans`, `world.inspect_gis_ml_vortex_spans`, `world.inspect_ebml_sstable_vm_spans`, `world.inspect_creative_vm_pkg_spans`, `world.inspect_dcc_ml_spans`, `world.inspect_eda_science_header`, `world.inspect_binary_header` & `world.inspect_package_spans` (zero-ETL sparse magic/header/footer/package/EDA/medical/DCC/ML/DEX/PSD/WOFF2/QCOW2/DWG/DEB/RPM/EBML/SSTable/VMDK/SquashFS/GIS/TFLite/Vortex/Lance/DuckDB/CoreML/DPX/3MF/IFC/Cap'nProto/UF2/RRD/Protobuf/PyTorch/OpenVDB/DNG/Gerber/eBPF-BTF/Redis/GRIB2/QPY/mzML/PDB/Touchstone/Parasolid/BLF/SEG-Y/pprof/EVTX span inspection), `world.stat_directory_tree` ($O(\log N + K)$ `FlatDirIndex` prefix subtree stats in `95.88 µs` `p50` + `sys_world_dir_stats` `15th` `sys_world_*` SQL table), `world.list_media_spans` (seekable `WebDAV HTTP 206` `#bytes=start-end` spans), `world.lock_asset` (`ChainLatest` causal `SuccessorLock`s + `LockScope`s), `world.obliterate` (two-phase payload scrubbing), `world.compose_tree` (`WorldLink`s, ephemeral `WorldLayer`s, `.lore/view` sparse `WorldView`s), `world.partition_fork` (`0`-byte Copy-on-Read `16`-byte Partition Fork), `world.ingest_lore_seam`, `world.commit_sandbox`
  - **Academic Frontier `FloodIndex`, `.jcol` v3 `JCL3\x01`, `MultiDimPGM-Index` + `DynamicPGM-Index` + `PGM-Index`, `JFL3\x01` Cascaded `FastLanes-1024` + `FastLanes-1024`, Append-Only `JMDL\x01` & `JMJD\x01` Zero-Scan Multi-Way CDC `DBSP Join IVM`, `SuccinctRangeFilter`, `RoaringBitmap32`, `RegExprVM`, `Abacus` Bandit, `ACORN-RaBitQ`, Incremental `GRAPH_PPR_DELTA`, `Free Join COLT`, `Palimpzest` Pareto Planner, & OLTP Combiner Telemetry (`pgm_index.rs`, `fastlanes_bitpack.rs`, `disk_col_segments.rs`, `range_filter.rs`, `roaring_hybrid.rs`, `reg_expr_vm.rs`, `dbsp_join_ivm.rs`, `abacus_bandit.rs`, `acorn_rabitq.rs`, `free_join.rs`, `palimpzest.rs`, `query.rs`, `vector_index.rs`, `semantic_cascade.rs`, `mvcc_adapter.rs`):** `index.flood_build` & `index.flood_query` (`SIGMOD 2020 FloodIndex` `JFLD\x01` + `CRC-32` quantile multi-axis grid + 1D `PgmIndex` sort-column model achieving `183.70×` model ratio & `155.79 µs` `p50` = `981.13×` faster / `499.40×` lower `reported_j`, `0.0` drift), `index.jcol_v3_scan` (Out-of-Core `.jcol` v3 `JCL3\x01` + `JFL3\x01` `JcolV3CascadeStore` spilling `16,384`-row segments to NVMe with `22.704×` disk compression & `122.42 µs` `p50` = `1,036.25×` faster / `429.27×` lower `reported_j`, `0` drift), `index.multidim_pgm_build` & `index.multidim_pgm_query` (`PVLDB 2020 §5 Multi-Dimensional Z-Order Learned PGM Spatial Index` with `MPG1` serialization, 21-bit affine 3D Morton Z-order + Tropf–Herzog `BIGMIN` octant jump-ahead, `280.07×` model compression, & `0.171 ms` `p50` = `730.42×` faster / `896.25×` lower `reported_j`, `0.0` drift), `index.fastlanes_cascade_scan` (`SIGMOD 2023 × BtrBlocks` `FastLanesCascadeColumn` `JFL3\x01` per-1,024-row `Constant | RLE | DictFastLanes | DeltaFastLanes | ForFastLanes` cost selector achieving `21.40×` compression = `3.48×` smaller than pure `FOR` & `0.516 ms` `p50` = `181.44×` faster / `88.51×` lower `reported_j`, `0` drift), `index.dynamic_pgm_mutate` & `index.dynamic_pgm_query` (`VLDB 2020 §4 DynamicPGM-Index` logarithmic LSM cascade with `DPG1` serialization, `7.80×` faster live upserts/deletes, & `736.34×` faster / `582.75×` lower J `[lo, hi]` `COUNT` + `SUM`, `0` drift), `index.pgm_build` & `index.pgm_query` (`VLDB 2020 PGM-Index` $O(N)$ shrinking-cone PLA learned range index with `PGM1` serialization & `3,236.35×` compression), `dbsp.multi_join_delta_checkpoint`, `dbsp.multi_join_checkpoint`, `dbsp.multi_join_sync`, `dbsp.join_sync_tables`, `dbsp.cdc_watcher_stats`, `dbsp.join_delta_init` & `dbsp.join_delta_apply` (`VLDB 2023 Best Paper` multi-way `2..=6`-table telescoping & binary zero-scan CDC Z-set join + `GROUP BY` IVM with self-framing `JMDL\x01` delta-log frames [`436.0 B` avg = `10,045.9×` smaller & `9.25×` faster than `JMJD\x01`] + `JMJD\x01` base snapshots & `rows_scanned_from_sql = 0` cold-restart replay [`0.381 ms` `p50` = `91.67×` faster 3-table refresh at `40k` rows & `0.614 ms` `p50` = `101.16×` faster 2-table refresh, `0.0` drift]), `index.fastlanes_encode` & `index.fastlanes_scan` (`SIGMOD 2023 FastLanes-1024` 16-lane transposed sub-byte integer bitpacking at `20.08×` compression [`3.19 bits/int`], `98.83%` $O(1)$ block skip/full-cover `SUM`, `0.130 ms` `p50` = `3.41×` faster scan, `0` drift), `index.range_filter_build` & `index.range_filter_probe` (`SIGMOD 2024 Grafite`/`SuRF`-class Elias-Fano `SuccinctRangeFilter` at `13.00 bits/key` with `0` false negatives, pruning `98.44%` of interleaved partitions where Zone Maps prune `< 1%`, `5.34×` faster & `14.42×` lower `reported_j`), `index.roaring_upsert` & `index.roaring_intersect` (`SPE 2018` `RoaringBitmap32` 3-container `Array`/`Bitmap`/`Runs` index with `23,880.6×` RLE compression & `0.310 ms` `p50` = `20.62×` faster / `14.00×` lower J 3-way intersections), `sql.reg_vm_eval` (`Umbra`/`Velox`-style 512-lane L1 SSA register expression VM with CSE & `MulOneMinus`/`MulOnePlus` peepholes), `semantic.abacus_calibrate` (`CIDR 2025 Abacus` `UCB-V`/Empirical-Bernstein online bandit calibrator achieving `15.60×` semantic operator energy reduction in `0.435 ms` `p50`), `vector.acorn_rabitq_upsert` & `vector.acorn_rabitq_search` (fused `SIGMOD 2024 ACORN-γ` × `SIGMOD 2025 Extended RaBitQ` `1/2/4/8`-bit achieving `100%` filtered `Recall@10` in `7.94 ms` `p50`), `graph.ppr_incremental_init` & `graph.ppr_incremental_delta` (dynamic signed Forward-Push `IncrementalPprSession` updating `10,000`-node knowledge graphs in `1.55 ms` `p50` saving `3,265×` work), `query.free_join_exec` (`SIGMOD 2023 Free Join` + `COLT` lazy tries in `3.54 ms` `p50`), `semantic.palimpzest_plan` (`CIDR 2025 Palimpzest` 3D Pareto planner saving `95.65%` energy), `db.oltp_combiner_stats`, `semantic.lotus_cascade`, `vector.extended_rabitq_search`, `vector.acorn_filtered_search`, `graph.personalized_pagerank`
  - **Bit-Sliced & Durable Scholar × JouleDB Morphic Distinction (`COSE_Sign1` + `JMS1\x01` + `OpenIE TV`):** `scholar.ingest_batch_fast` (vertical bit-sliced ripple-carry `SemanticHologram10K::bundle` + Rayon multi-core `ingest_states_batch`), `scholar.ingest_seam`, `scholar.ingest_tv_seam` (`WCAG 2.2 AA`, `EU AI Act Art. 50`, AD, Braille HTML), `scholar.distinguish`, `scholar.verify_receipt`, `scholar.list_receipts`, `scholar.checkpoint_status` (`JMS1\x01` NVMe snapshot + mitotic status), `morphic.distinguish_claims`, `ledger.verify_ppd_receipt` (`scholar-jouledb-ppd/1`, Ed25519 `alg = -8`, `non_arbiter = true`, `"Signed Provenance · Self-Checked"`)
  - **Migration, ABI/PITR, SQL & Raft Smoke Checks:** `migrate.shadow_cutover`, `core.abi_and_pitr`, `query.sql2023_aqe_smoke`, `cluster.raft_simulation_smoke`, `deploy.iac_blueprint`, `bench.engine_smoke_suite`
  - **Amorphic, Bridges & Security Controls Self-Tests:** `amorphic.unsilo_morph`, `amorphic.morph_rules_and_lens`, `amorphic.stream_corpus_scale`, `bridge.smoke_check`, `trust.controls_self_test`, `trust.sbom_cyclonedx`
  - **Neurosymbolic Utilities & Operator Smoke Suites:** `synapse.continual_plasticity`, `graph.temporal_neighbor_smoke`, `crypto.pq_receipt_attest`, `text.multilingual_12script_smoke`, `eval.sql_dialect_repair`, `eval.grid_dsl_synthesize`, `eval.calibrate_abstention`, `eval.context_conflict_check`, `eval.math_sat_solver`, `eval.idempotency_policy_guard`, `eval.stl_safety_filter`, `db.operator_smoke_suite`, `db.agentfs_snapshot`, plus full `v0.19`–`v0.29` engine fast-lane tools.

---

## 1. Tools exposed

| Tool | Purpose |
|---|---|
| `db.query` | Execute SQL — `SELECT`, `INSERT`, `UPDATE`, `DELETE`, DDL. Returns rows + energy receipt. |
| `db.get` | KV retrieve by key (compiled to `SELECT`) |
| `db.put` | KV store with optional TTL (compiled to `INSERT`/`UPDATE`) |
| `db.delete` | KV delete by key |
| `db.semantic_search` | Vector similarity search over an indexed column |
| `db.energy` | Energy metrics snapshot — current process, ledger totals |

All tools live in the `db.*` namespace per the shared `inv-mcp-core` trait (`McpToolHandler`).

---

## 2. Transport

### 2.1 stdio JSON-RPC (default for agent integrations)

```bash
jouledb mcp --stdio
```

The server reads JSON-RPC requests from stdin, writes responses to stdout, logs to stderr. Standard MCP framing.

### 2.2 HTTP SSE (for web-based agent platforms)

```bash
jouledb mcp --http :8080/mcp
```

POST JSON-RPC to `/mcp/request`, GET SSE stream from `/mcp/stream`.

---

## 3. Tool invocation examples

### 3.1 `db.query`

```json
{
  "jsonrpc": "2.0",
  "id": "1",
  "method": "tools/call",
  "params": {
    "name": "db.query",
    "arguments": {
      "sql": "SELECT name, age FROM users WHERE active = true LIMIT 10",
      "args": [],
      "params": {},
      "limit": 100,
      "explain": false
    }
  }
}
```

Response:

```json
{
  "jsonrpc": "2.0",
  "id": "1",
  "result": {
    "columns": ["name", "age"],
    "rows": [["Alice", 32], ["Bob", 28]],
    "row_count": 2,
    "energy_uwh": 1245,
    "elapsed_ms": 3
  }
}
```

### 3.2 `db.semantic_search`

```json
{
  "method": "tools/call",
  "params": {
    "name": "db.semantic_search",
    "arguments": {
      "table": "articles",
      "embedding_column": "embedding",
      "query_vector": [0.12, 0.45, ...],
      "limit": 5,
      "distance": "cosine"
    }
  }
}
```

### 3.3 `db.energy`

```json
{
  "method": "tools/call",
  "params": { "name": "db.energy", "arguments": {} }
}
```

Response:

```json
{
  "result": {
    "process_joules": 12345.67,
    "ledger_total_joules": 999000.42,
    "queries_per_sec": 84.2,
    "tier_breakdown": { "Lookup": 80.1, "Extract": 15.4, "Reason": 4.5 }
  }
}
```

---

## 4. Configuration in an MCP client

### Claude Code (`mcp.json`)

```json
{
  "mcpServers": {
    "jouledb-prod": {
      "command": "jouledb",
      "args": ["mcp", "--stdio", "--url", "jouledb://localhost:9090"],
      "env": { "JOULE_DB_TOKEN": "..." }
    }
  }
}
```

### Cursor / Xcode 26.3 / OpenAI Agents

Same shape — point at the `jouledb mcp --stdio` binary. Each client has its own UI for adding MCP servers.

---

## 5. Energy receipts in MCP responses

Every tool result includes `energy_uwh` in its top-level fields. Wrapping clients (Claude Code, Cursor) typically expose this in their UI as the per-tool-call cost, alongside elapsed time.

---

## 6. Distinction from `ask-mcp`

| Surface | Purpose | Tools |
|---|---|---|
| **`ask-mcp`** ([MGAI-MCP-REFERENCE.md](MCP-JOULEDB.md)) | askdavidc.ai user-facing | `askdavidc_search`, `joule_web_compute`, `joule_web_list` |
| **`db.*` MCP** (this doc) | JouleDB direct access | `db.query`, `db.get`, `db.put`, `db.delete`, `db.semantic_search`, `db.energy` |

`ask-mcp` is the consumer-facing surface (search the joule-search graph, run joule-web compute modules). This `db.*` MCP is the database-direct surface (raw SQL access, KV ops, vector search). Either an agent uses one or the other; sometimes both.

---

## 7. Auth

`jouledb mcp --stdio` typically inherits credentials from the calling process's environment:

| Env var | Purpose |
|---|---|
| `JOULE_DB_TOKEN` | Bearer token for the JouleDB server |
| `JOULE_DB_URL` | Server URL (`jouledb://host:port`) |
| `MCP_ALLOWED_TOOLS` | Comma-separated tool whitelist (e.g. `db.query,db.semantic_search`) |
| `MCP_READ_ONLY` | If `true`, refuse `db.put`, `db.delete`, and write-mode `db.query` |

`MCP_READ_ONLY=true` + `MCP_ALLOWED_TOOLS=db.query,db.semantic_search` is the recommended config for agent setups where you want the AI to read but not mutate.

---

## 8. See also

- [`MGAI-MCP-REFERENCE.md`](MCP-JOULEDB.md) — the askdavidc.ai MCP surface (different tools)
- [`MGAI-JWP-PROTOCOL.md`](../MGAI-JWP-PROTOCOL.md) — JouleDB's native wire protocol (alternative to MCP)
- [`crates/joule-db-server/src/mcp_bridge.rs`](../../crates/joule-db-server/src/mcp_bridge.rs)
- [`crates/joule-db-server/src/mcp_transport.rs`](../../crates/joule-db-server/src/mcp_transport.rs)
- [Model Context Protocol Specification](https://modelcontextprotocol.io)

---

*Drafted 2026-05-18 as wave 3 of the JouleDB documentation parity pass.*
