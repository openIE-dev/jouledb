# Claude Apps, MCP Apps (`SEP-1865`) & Antigravity Studio UI (`v0.44.0`)

JouleDB `v0.44.0` ships a built-in, zero-CDN, 5-device-responsive **MCP App (`SEP-1865` / `@modelcontextprotocol/ext-apps`)** directly inside the single `jouledb` binary (`ui://jouledb/studio.html`, MIME `text/html;profile=mcp-app`).

When connected to **Claude** (Claude Desktop, Claude on the web / mobile via remote MCP connectors, Claude Cowork, or Claude Code), **Google Antigravity** (inline chat cards, `aux_pane` side panel, and `global` sidebar view), **ChatGPT**, **VS Code**, **Cursor**, or **Goose**, calling `db.studio`, `db.query`, `db.branch_list`, or `db.schema_inspect` renders a live sandboxed **JouleDB Studio** workbench directly inside the conversation — while simultaneously returning compact token-efficient text + `structuredContent` for hosts without UI rendering.

---

## 1. Architecture & `SEP-1865` Compliance

The built-in Studio UI (`crates/joule-db-server/src/mcp_app_ui.rs`) is served over **both** MCP transports from the same `jouledb` binary:

1. **Local `stdio` MCP (`jouledb mcp --data <dir>`):** Opens a durable local `DurableAmorphicStore` + `SimpleQueryExecutor` + `DatabaseToolHandler` over JSON-RPC 2.0 `stdin`/`stdout` (`notifications/initialized` silent handling compliant with Claude Desktop & Claude Code).
2. **Remote Streamable HTTP MCP (`POST /mcp` on `jouledb --port 8080`):** Serves remote Claude Connector / multi-agent HTTP clients with session headers (`Mcp-Session-Id`) and SSE streaming.

### Security & Sandbox Posture
- **Strict Content Security Policy:** `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:;">` — zero external CDN requests, zero third-party scripts, zero telemetry beacons.
- **Standard `SEP-1865` Lifecycle Handshake:** Sends `ui/initialize` (`protocolVersion: "2026-01-26"`) over `window.parent.postMessage`, emits `ui/notifications/initialized`, tracks `ui/notifications/tool-input`, `ui/notifications/tool-result`, and `ui/notifications/host-context-changed` (`data-theme` + `--color-*` host CSS custom properties), and reports iframe height via `ResizeObserver` (`ui/notifications/size-changed`).
- **Interactive Capabilities Inside the Sandboxed Iframe:**
  - **SQL & Vector/Graph Workbench:** Run arbitrary SQL queries (`Cmd/Ctrl+Enter`) via `tools/call` -> `db.query`, sort any result column client-side, and switch between tabular grid and automatic inline distribution bar charts.
  - **Live Schema & Sample Inspector:** Browse tables via `db.schema_inspect` and one-click sample (`SELECT * FROM <tbl> LIMIT 25`).
  - **Copy-on-Write (`O(1)`) Branch Manager:** List, fork (`db.branch_create`), switch, and merge (`db.branch_merge`) isolated database branches for safe agentic sandboxing before mutating `main`.
  - **Thermodynamic Receipt Telemetry & Model Context Sync:** Displays latency (`ms`), row counts, active branch, and joule telemetry (`reported_j` hardware RAPL / `powermetrics` when metered, or `est_j` analytical fallback), plus one-click **"Pin to Claude Context"** (`ui/update-model-context`) and **"Ask Claude to Analyze"** (`ui/message`).

---

## 2. Four Ways to Connect JouleDB to Claude & Antigravity

### Option A: One-Click Claude Desktop Bundle (`.mcpb`, `manifest_version: "0.3"`)

Each GitHub Release (`v0.44.0+`) attaches platform-native `.mcpb` bundles (`jouledb-0.44.0-aarch64-apple-darwin.mcpb`, `jouledb-0.44.0-x86_64-apple-darwin.mcpb`, `jouledb-0.44.0-x86_64-unknown-linux-gnu.mcpb`):

1. Download the `.mcpb` file for your OS/architecture from [GitHub Releases (`v0.44.0`)](https://github.com/openIE-dev/jouledb/releases/tag/v0.44.0).
2. Double-click the `.mcpb` file (or drag it into **Claude Desktop -> Settings -> Extensions**).
3. Choose an optional local data directory (defaults to `~/.jouledb/claude-studio`).
4. Ask Claude: *"Open JouleDB Studio, create a `sensors` table with 5 rows, fork branch `exp-threshold`, and compare aggregates."*

*(Source manifest: [`deploy/claude-app/manifest.json`](https://github.com/openIE-dev/jouledb/blob/main/deploy/claude-app/manifest.json))*

### Option B: Claude Code CLI (`claude mcp add`)

```bash
# Install jouledb v0.44.0 via cargo-binstall (or GitHub Release tarball)
cargo binstall -y jouledb

# Register local durable JouleDB MCP server + Studio App in Claude Code
claude mcp add jouledb -- jouledb mcp --data ~/.jouledb/claude-code
```

### Option C: Claude Desktop Manual `claude_desktop_config.json`

```json
{
  "mcpServers": {
    "jouledb": {
      "command": "jouledb",
      "args": ["mcp", "--data", "/Users/you/.jouledb/studio"]
    }
  }
}
```

### Option D: Remote Streamable HTTP Connector (Claude Web / Cowork / Mobile) & Google Antigravity Plugin

For remote Claude Connectors (`Settings -> Connectors -> Add Custom Connector`) or multi-user deployments, expose `https://<your-host>/mcp` in front of `jouledb --port 8080 --data ./data`.

For **Google Antigravity**, copy or symlink [`deploy/antigravity-plugin/`](https://github.com/openIE-dev/jouledb/tree/main/deploy/antigravity-plugin) — `db.studio` declares `com.google.antigravity/ui.entrypoints: ["aux_pane", "global"]` so JouleDB Studio opens both inline in chat and as a docked side-pane or full-screen sidebar panel.

---

## 3. UI-Linked MCP Tools (`148` Total Tools: `25` Core + `123` Agentic / `LoreWorldEngine` / `BinaryMediaCAS` [`100` Formats] / `FlatDirIndex` / `MultiDimPGM-Index` / `DynamicPGM-Index` / `JFL3 Cascaded FastLanes-1024` / `Append-Only JMDL & JMJD Zero-Scan Multi-Way CDC DBSP Join IVM` / `SuccinctRangeFilter` / `RoaringBitmap32` / `RegExprVM` / `Abacus Bandit` / `ACORN-RaBitQ` / `GRAPH_PPR_DELTA` / `Free Join COLT` / `Palimpzest` / `LOTUS` / `WorldCommit` / `Scholar`)

| Tool | UI Resource URI | Visibility | Purpose |
| :--- | :--- | :--- | :--- |
| `db.studio` | `ui://jouledb/studio.html` | `["model", "app"]` (`aux_pane`, `global`) | Opens the 5-tab JouleDB Studio workbench (`SQL`, `Schema`, `Branches`, `World & Scholar`, `Energy`) across Desktop, Laptop, Tablet, Phone & Headset |
| `db.query` | `ui://jouledb/studio.html` | `["model", "app"]` | Executes SQL and renders sortable table + distribution chart + joule receipt |
| `db.branch_list` | `ui://jouledb/studio.html` | `["model", "app"]` | Lists `O(1)` CoW branches (`main` + forks) and hydrates the Studio branch bar |
| `db.schema_inspect` | `ui://jouledb/studio.html` | `["model", "app"]` | Inspects table columns/types and hydrates the Studio schema sidebar |

All remaining `21` core database/branch/workflow/queue tools and `123` agentic extension tools (`index.flood_build`, `index.flood_query`, `index.jcol_v3_scan`, `world.inspect_quantum_cad_proteomics_spans`, `index.multidim_pgm_build`, `index.multidim_pgm_query`, `index.fastlanes_cascade_scan`, `world.inspect_protobuf_openvdb_ebpf_spans`, `index.dynamic_pgm_mutate`, `index.dynamic_pgm_query`, `dbsp.multi_join_delta_checkpoint`, `world.inspect_lakehouse_firmware_bim_spans`, `index.pgm_build`, `index.pgm_query`, `dbsp.multi_join_checkpoint`, `world.inspect_gis_ml_vortex_spans`, `index.fastlanes_encode`, `index.fastlanes_scan`, `dbsp.multi_join_sync`, `world.inspect_ebml_sstable_vm_spans`, `index.range_filter_build`, `index.range_filter_probe`, `dbsp.cdc_watcher_stats`, `world.inspect_creative_vm_pkg_spans`, `dbsp.join_sync_tables`, `index.roaring_upsert`, `index.roaring_intersect`, `world.inspect_dcc_ml_spans`, `sql.reg_vm_eval`, `dbsp.join_delta_init`, `dbsp.join_delta_apply`, `semantic.abacus_calibrate`, `vector.acorn_rabitq_upsert`, `vector.acorn_rabitq_search`, `graph.ppr_incremental_init`, `graph.ppr_incremental_delta`, `query.free_join_exec`, `semantic.palimpzest_plan`, `world.inspect_eda_science_header`, `db.oltp_combiner_stats`, `world.{commit_sandbox,put_chunked_blob,index_binary_media,list_binary_formats,inspect_binary_header,inspect_package_spans,stat_directory_tree,list_media_spans,lock_asset,obliterate,compose_tree,partition_fork,ingest_lore_seam,...}`, `semantic.lotus_cascade`, `vector.extended_rabitq_search`, `vector.acorn_filtered_search`, `graph.personalized_pagerank`, `scholar.{ingest_batch_fast,ingest_seam,ingest_tv_seam,distinguish,list_receipts,verify_receipt,checkpoint_status}`, `ontology.*`, `jouleroute.*`, `adapter.*`, `ducklake.*`, `capsule.*`, `space.*`, `amorphic.*`) are available in the `148`-tool catalog (`includeAgenticExtensions: true`).
