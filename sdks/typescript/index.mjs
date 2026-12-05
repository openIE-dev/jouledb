/**
 * @openie/jouledb v0.44.0
 * Universal Fetch-native client for Node.js (>=18), Deno, Bun, Cloudflare Workers & Browsers.
 */

export const VERSION = "0.44.0";

export class JouleDBError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.name = "JouleDBError";
    this.status = status;
  }
}

export class JouleDBClient {
  constructor(url = "http://127.0.0.1:8080", options = {}) {
    this.url = url.replace(/\/+$/, "");
    this.token = options.token ?? null;
    this.fetchImpl = options.fetch ?? globalThis.fetch;
  }

  async _request(method, path, body = undefined) {
    const headers = { "accept": "application/json" };
    if (body !== undefined) {
      headers["content-type"] = "application/json";
    }
    if (this.token) {
      headers["authorization"] = `Bearer ${this.token}`;
    }
    const resp = await this.fetchImpl(`${this.url}${path}`, {
      method,
      headers,
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
    const text = await resp.text();
    let parsed;
    try {
      parsed = text ? JSON.parse(text) : {};
    } catch {
      parsed = { raw: text };
    }
    if (!resp.ok) {
      throw new JouleDBError(parsed?.error || `HTTP ${resp.status}`, resp.status);
    }
    return parsed;
  }

  /** Execute SQL and return rows, columns, and the 6-rail nanojoule receipt. */
  async query(sql, params = {}) {
    return this._request("POST", "/api/v1/query", { sql, params });
  }

  /** Dissolve heterogeneous JSON/CSV/XML/Prose/Triples into the 10,240-bit Amorphic Continuum. */
  async unsilo(fragments = [], intent = "BalancedOverview") {
    return this._request("POST", "/api/v1/amorphic/unsilo", { fragments, intent });
  }

  /** Apply programmable MorphRule DSL + Custom Lens compilation. */
  async morphRules(fragments, morphDsl, customLensDsl = null) {
    return this._request("POST", "/api/v1/amorphic/morph_rules", {
      fragments,
      morph_dsl: morphDsl,
      custom_lens_dsl: customLensDsl,
    });
  }

  /** Run zero-downtime migration with multiset BLAKE3 reconciliation & ML-DSA-65 cutover certificate. */
  async migrateRun(sourceFormat, payload, collectionOrTable = "migrated", cdcEvents = []) {
    return this._request("POST", "/api/v1/migrate/run", {
      source_format: sourceFormat,
      collection_or_table: collectionOrTable,
      payload,
      cdc_events: cdcEvents,
    });
  }

  /** Certify zero-downtime migration across PostgreSQL, MongoDB, Elasticsearch & CSV. */
  async migrateCertify() {
    return this._request("POST", "/api/v1/migrate/certify", {});
  }

  /** Execute continuous SOC 2 Type II, HIPAA, GDPR Art.17, SEC 17a-4(f) & FedRAMP/MLS trust audit. */
  async trustAudit() {
    return this._request("POST", "/api/v1/trust/compliance_audit", {});
  }

  /** Fetch CycloneDX v1.6 SBOM + .jsyn AI-BOM. */
  async sbom() {
    return this._request("GET", "/api/v1/trust/sbom");
  }

  /** Inspect the 10-DB + 7-AI Universal Ecosystem Bridge matrix. */
  async bridgeMatrix() {
    return this._request("GET", "/api/v1/bridge/matrix");
  }

  /** Run OpenAI-compatible 4-tier thermodynamic chat completion over .jsyn bitplanes. */
  async chat(prompt, model = "jouledb-cascade-v1") {
    return this._request("POST", "/v1/chat/completions", {
      model,
      messages: [{ role: "user", content: prompt }],
    });
  }

  /** Run the 6 fast in-process subsystem smoke checks (`jouledb self-check`). */
  async powerhouseSuite() {
    return this._request("POST", "/api/v1/bench/v1_powerhouse", {});
  }

  /** Fork an atomic WorldCommit workspace unifying VFS + Lore Binary CAS + OCI + SQL + FinancialLedger + Morphic + OpLog. */
  async forkWorld(name, options = {}) {
    return this._request("POST", "/api/v1/worlds/fork", {
      name,
      parent: options.parent ?? "main",
      oci_image: options.ociImage ?? null,
      energy_budget_uj: options.energyBudgetUj ?? null,
      guardrails_strict: options.guardrailsStrict ?? false,
      scope: options.scope ?? null,
      partition_id: options.partitionId ?? null,
    });
  }

  /** Write a capability-checked, secret-scrubbed virtual file into a WorldCommit workspace. */
  async writeWorldFile(world, path, content, actor = "agent", promptIntent = null) {
    return this._request("POST", `/api/v1/worlds/${encodeURIComponent(world)}/vfs`, {
      path,
      content,
      actor,
      prompt_intent: promptIntent,
    });
  }

  /** Compute unified multi-sorted 3-way diff across VFS, SQL tables, Ledger, and KineticOutbox. */
  async diffWorld(world) {
    return this._request("GET", `/api/v1/worlds/${encodeURIComponent(world)}/diff`);
  }

  /** Execute 4-sort algebraic MERGE WORLD (VFS + cell-granular SQL + commutative Ledger + Outbox). */
  async mergeWorld(world, options = {}) {
    return this._request("POST", `/api/v1/worlds/${encodeURIComponent(world)}/merge`, {
      target: options.target ?? null,
      allow_conflicts: options.allowConflicts ?? false,
      delete_after: options.deleteAfter ?? false,
    });
  }

  /** Non-destructively revert the most recent VFS or KineticOutbox operation on a world. */
  async undoWorld(world = "main", actor = "human") {
    return this._request("POST", `/api/v1/worlds/${encodeURIComponent(world)}/undo`, { actor });
  }

  /** Stage a transactional external side effect released only when MERGE WORLD succeeds. */
  async stageWorldOutbox(world, idempotencyKey, targetUri, payload = {}, kind = "webhook") {
    return this._request("POST", `/api/v1/worlds/${encodeURIComponent(world)}/outbox`, {
      idempotency_key: idempotencyKey,
      kind,
      target_uri: targetUri,
      payload,
    });
  }

  /** Start zero-daemon loopback RFC 1813 NFSv3 + MOUNTv3 server for WorldCommit workspaces. */
  async startWorldNfs(port = 0) {
    return this._request("POST", "/api/v1/worlds/nfs/start", { port });
  }

  /** Execute an unmodified POSIX binary or WASI module over a WorldCommit CoW VFS overlay. */
  async execWorld(world, program, args = [], options = {}) {
    return this._request("POST", `/api/v1/worlds/${encodeURIComponent(world)}/exec`, {
      program,
      args,
      cwd: options.cwd ?? "/",
      timeout_ms: options.timeoutMs ?? 15000,
    });
  }

  /** Capture a content-addressed BLAKE3 Wasm linear-memory + globals + WorldCommit snapshot. */
  async snapshotWorld(world, wasmPath, options = {}) {
    return this._request("POST", `/api/v1/worlds/${encodeURIComponent(world)}/snapshots`, {
      wasm_path: wasmPath,
      tag: options.tag ?? null,
      args: options.args ?? [],
      timeout_ms: options.timeoutMs ?? 15000,
    });
  }

  /** Resume a content-addressed Wasm agent snapshot inside its original or forked WorldCommit branch. */
  async resumeWorldSnapshot(world, snapshotId, options = {}) {
    return this._request(
      "POST",
      `/api/v1/worlds/${encodeURIComponent(world)}/snapshots/${encodeURIComponent(snapshotId)}/resume`,
      {
        entrypoint: options.entrypoint ?? null,
        args: options.args ?? [],
        timeout_ms: options.timeoutMs ?? 15000,
      }
    );
  }

  /** Compute O(changed_4k_chunks) structural diff across two content-addressed Wasm snapshots. */
  async diffWorldSnapshots(snapshotA, snapshotB) {
    const qs = `a=${encodeURIComponent(snapshotA)}&b=${encodeURIComponent(snapshotB)}`;
    return this._request("GET", `/api/v1/worlds/snapshots/diff?${qs}`);
  }

  /** Cryptographically verify BLAKE3 chunk integrity and optional deterministic replay equivalence. */
  async verifyWorldSnapshot(snapshotId, options = {}) {
    return this._request(
      "POST",
      `/api/v1/worlds/snapshots/${encodeURIComponent(snapshotId)}/verify`,
      {
        replay: options.replay ?? false,
        entrypoint: options.entrypoint ?? null,
      }
    );
  }

  /** Speculatively fan out a Wasm snapshot across K isolated CoW child worlds in parallel and optionally merge winners. */
  async fanoutWorldSnapshot(snapshotId, options = {}) {
    return this._request(
      "POST",
      `/api/v1/worlds/snapshots/${encodeURIComponent(snapshotId)}/fanout`,
      {
        count: options.count ?? 4,
        branch_args: options.branchArgs ?? null,
        base_world: options.baseWorld ?? null,
        branch_prefix: options.branchPrefix ?? null,
        entrypoint: options.entrypoint ?? null,
        merge_into: options.mergeInto ?? null,
        cleanup_branches: options.cleanupBranches ?? true,
        timeout_ms: options.timeoutMs ?? 15000,
      }
    );
  }

  /** Reclaim older content-addressed Wasm snapshot pages while retaining keepLatest newest snapshots. */
  async pruneWorldSnapshots(options = {}) {
    return this._request("POST", "/api/v1/worlds/snapshots/prune", {
      world: options.world ?? null,
      keep_latest: options.keepLatest ?? 8,
    });
  }

  /** Run a K-branch CoW Wasm snapshot counterfactual tournament, score via SQL, compute Pareto frontier, and optionally merge winner. */
  async tournamentWorldSnapshot(snapshotId, scoreSql, options = {}) {
    return this._request(
      "POST",
      `/api/v1/worlds/snapshots/${encodeURIComponent(snapshotId)}/tournament`,
      {
        score_sql: scoreSql,
        direction: options.direction ?? "MAXIMIZE",
        max_energy_uj: options.maxEnergyUj ?? null,
        count: options.count ?? 4,
        branch_args: options.branchArgs ?? null,
        base_world: options.baseWorld ?? null,
        branch_prefix: options.branchPrefix ?? null,
        entrypoint: options.entrypoint ?? null,
        merge_into: options.mergeInto ?? null,
        cleanup_branches: options.cleanupBranches ?? true,
        keep_winner: options.keepWinner ?? false,
        timeout_ms: options.timeoutMs ?? 15000,
      }
    );
  }

  /** List immutable BLAKE3-attested counterfactual WorldCommit snapshot tournament receipts. */
  async listWorldTournaments() {
    return this._request("GET", "/api/v1/worlds/tournaments");
  }

  /** Ingest Scholar /api/ask JSON, OpenIE Research TV JSON, Podcasting 2.0 RSS XML, WebVTT cues, Bilibili subtitle JSON, or multi-modal claims into the DeformableAttractorStore. */
  async ingestScholarSeam(seam, options = {}) {
    return this._request("POST", "/api/v1/scholar/ingest", {
      seam,
      world: options.world ?? null,
      payload: options.payload ?? null,
      raw_text: options.rawText ?? null,
      media_id: options.mediaId ?? null,
      base_uri: options.baseUri ?? null,
      channel_owner: options.channelOwner ?? null,
      media_duration_ms: options.mediaDurationMs ?? null,
      claims: options.claims ?? [],
    });
  }

  /** Ingest OpenIE Research TV (WAI-1) accessible film cuts (WCAG 2.2 AA, EU AI Act Art. 50, Audio Description, Braille HTML). */
  async ingestScholarTvSeam(payload, options = {}) {
    return this._request("POST", "/api/v1/scholar/ingest", {
      seam: "openie_tv",
      world: options.world ?? null,
      payload,
    });
  }

  /** Atomically persist all DeformableAttractorStore states, 10,240-bit VSA holograms, and Merkle leaves into a BLAKE3-verified JMS1 NVMe snapshot. */
  async checkpointScholar() {
    return this._request("POST", "/api/v1/scholar/checkpoint", {});
  }

  /** Inspect durable JMS1 snapshot status, mitotic sub-basin division counts, WCAG/EU AI Act Art. 50 counts, and 5th-sort morphic_state_root_hex. */
  async scholarStatus() {
    return this._request("GET", "/api/v1/scholar/status");
  }

  /** Execute a metered 4-axis Morphic Distinction query, surfacing non-arbiter ContradictionDipoles and a PricePerDistinctionReceipt. */
  async distinguishScholar(queryText = "", options = {}) {
    return this._request("POST", "/api/v1/scholar/distinguish", {
      query_text: queryText,
      limit: options.limit ?? 8,
      modality_filter: options.modalityFilter ?? null,
      time_window_ms: options.timeWindowMs ?? null,
      spectral_probe: options.spectralProbe ?? [],
      visual_probe: options.visualProbe ?? [],
      sensor_probe: options.sensorProbe ?? [],
      spatial_probe: options.spatialProbe ?? null,
      max_basins_to_probe: options.maxBasinsToProbe ?? null,
      calibrate_iters: options.calibrateIters ?? 1,
    });
  }

  /** List immutable BLAKE3 Merkle-chained PricePerDistinctionReceipts and RFC 9052 COSE_Sign1 envelopes. */
  async listDistinctionReceipts() {
    return this._request("GET", "/api/v1/scholar/receipts");
  }

  /** Verify an RFC 9052 COSE_Sign1 (Ed25519, scholar-jouledb-ppd/1) PricePerDistinctionReceipt envelope. */
  async verifyDistinctionReceipt(coseSign1Hex, verifyingKeyHex = null) {
    return this._request("POST", "/api/v1/scholar/verify", {
      cose_sign1_hex: coseSign1Hex,
      verifying_key_hex: verifyingKeyHex,
    });
  }

  /** Fetch and self-verify the canonical cross-repo scholar-jouledb-ppd/1 golden conformance vector. */
  async scholarConformance() {
    return this._request("GET", "/api/v1/scholar/conformance");
  }

  /** Inspect plastic DeformableAttractorStore basins, well depths, and spin-glass frustration indices. */
  async listMorphicBasins() {
    return this._request("GET", "/api/v1/scholar/basins");
  }

  /** Ingest/query claims in MorphicClaimStore across 5 axes (Semantic, Time, Frequency, Spatial, Stance) with non-arbiter contradiction surfacing and MorphicFootprint. */
  async distinguishMorphicClaims(query = "", options = {}) {
    return this._request("POST", "/api/v1/morphic/distinguish", {
      query,
      top_k: options.topK ?? options.top_k ?? 8,
      claims: options.claims ?? [],
      media_url: options.mediaUrl ?? options.media_url ?? null,
      time_window_ms: options.timeWindowMs ?? options.time_window_ms ?? null,
      frequency_band_hz: options.frequencyBandHz ?? options.frequency_band_hz ?? null,
      saliency_hint: options.saliencyHint ?? options.saliency_hint ?? null,
      spatial: options.spatial ?? null,
      stance_polarity: options.stancePolarity ?? options.stance_polarity ?? null,
      speaker: options.speaker ?? null,
      bilibili_seam: options.bilibiliSeam ?? options.bilibili_seam ?? null,
      podcast_seam: options.podcastSeam ?? options.podcast_seam ?? null,
      retract_claim_ids: options.retractClaimIds ?? options.retract_claim_ids ?? [],
    });
  }

  /** Snake_case alias for distinguishMorphicClaims. */
  async distinguish_morphic_claims(query = "", options = {}) {
    return this.distinguishMorphicClaims(query, options);
  }

  /** Verify a scholar-jouledb-ppd/1 COSE_Sign1 hex envelope against an Ed25519 verifying_key_hex via POST /api/v1/ledger/ppd/verify. */
  async verifyPpdReceipt(coseSign1Hex, verifyingKeyHex) {
    return this._request("POST", "/api/v1/ledger/ppd/verify", {
      cose_sign1_hex: coseSign1Hex,
      verifying_key_hex: verifyingKeyHex,
    });
  }

  /** Snake_case alias for verifyPpdReceipt. */
  async verify_ppd_receipt(coseSign1Hex, verifyingKeyHex) {
    return this.verifyPpdReceipt(coseSign1Hex, verifyingKeyHex);
  }

  /** Ingest a FastCDC / Fixed-chunk binary or zero-Hole sparse blob into WorldCommit CAS. */
  async putWorldChunkedBlob(world, path, options = {}) {
    return this._request("POST", `/api/v1/worlds/${encodeURIComponent(world)}/blobs`, {
      path,
      content_utf8: options.contentUtf8 ?? null,
      content_base64: options.contentBase64 ?? null,
      logical_size: options.logicalSize ?? null,
      sparse_extents_base64: options.sparseExtentsBase64 ?? [],
      strategy: options.strategy ?? "fastcdc",
      fixed_chunk_bytes: options.fixedChunkBytes ?? null,
      actor: options.actor ?? "ts-sdk",
      unmergeable: options.unmergeable ?? null,
    });
  }

  /** Execute an O(log N) sparse byte-range read without materializing untouched chunks or zero Holes. */
  async readWorldBlobRange(world, path, offset = 0, len = 4096) {
    const qs = `path=${encodeURIComponent(path)}&offset=${offset}&len=${len}`;
    return this._request("GET", `/api/v1/worlds/${encodeURIComponent(world)}/blobs/range?${qs}`);
  }

  /** Acquire a causal SuccessorLock (LEP 2026-06-19 ChainLatest check) on an unmergeable binary asset. */
  async lockWorldAsset(world, path, options = {}) {
    return this._request("POST", `/api/v1/worlds/${encodeURIComponent(world)}/locks`, {
      path,
      actor: options.actor ?? "ts-sdk",
      ttl_ms: options.ttlMs ?? null,
    });
  }

  /** Release a causal SuccessorLock on a WorldCommit asset. */
  async unlockWorldAsset(world, path, force = false) {
    return this._request("DELETE", `/api/v1/worlds/${encodeURIComponent(world)}/locks`, {
      path,
      force,
    });
  }

  /** Execute crash-safe two-phase GDPR / secret fragment OBLITERATE. */
  async obliterateWorldAsset(world, selector, options = {}) {
    return this._request("POST", `/api/v1/worlds/${encodeURIComponent(world)}/obliterate`, {
      selector,
      dry_run: options.dryRun ?? false,
      force: options.force ?? false,
    });
  }

  /** Configure a committed WorldLink, ephemeral WorldLayer, or view-independent sparse .lore/view projection. */
  async setWorldView(world, rules = []) {
    return this._request("POST", `/api/v1/worlds/${encodeURIComponent(world)}/view`, { rules });
  }

  /** Add a committed cross-world WorldLink (auto_follow). */
  async addWorldLink(world, mountPrefix, targetWorld, options = {}) {
    return this._request("POST", `/api/v1/worlds/${encodeURIComponent(world)}/links`, {
      mount_prefix: mountPrefix,
      target_world: targetWorld,
      source_prefix: options.sourcePrefix ?? "/",
      pinned_commit_id: options.pinnedCommitId ?? null,
      auto_follow: options.autoFollow ?? true,
    });
  }

  /** Add an ephemeral machine-local WorldLayer (visible in reads/NFS/WebDAV/EXEC, excluded from COMMIT WORLD). */
  async addWorldLayer(world, mountPrefix, sourceWorld, options = {}) {
    return this._request("POST", `/api/v1/worlds/${encodeURIComponent(world)}/layers`, {
      mount_prefix: mountPrefix,
      source_world: sourceWorld,
      source_prefix: options.sourcePrefix ?? "/",
      priority: options.priority ?? 10,
    });
  }

  /** Execute an O(1) snapshot-isolated Copy-on-Read 16-byte multi-tenant Partition fork. */
  async forkPartitionCopyOnRead(srcPartition, dstPartition, authorizedPartitions = []) {
    return this._request("POST", "/api/v1/worlds/partitions/fork", {
      src_partition: srcPartition,
      dst_partition: dstPartition,
      authorized_partitions: authorizedPartitions,
    });
  }

  /** Ingest an EpicGames/lore-shaped revision/fragment/scope/view seam packet into WorldCommit. */
  async ingestLoreSeam(world, packet) {
    return this._request("POST", `/api/v1/worlds/${encodeURIComponent(world)}/lore/ingest`, packet);
  }

  /** Zero-tag index binary WAV/PCM, PPM/BMP/PNG, GLB/OBJ 3D meshes, and .safetensors in WorldCommit CAS. */
  async indexWorldMedia(world = "main", options = {}) {
    return this._request("POST", `/api/v1/worlds/${encodeURIComponent(world)}/media/index`, {
      path_prefix: options.pathPrefix ?? "/",
      audio_window_ms: options.audioWindowMs ?? 1000,
      max_spans_per_file: options.maxSpansPerFile ?? 256,
      ingest_morphic: options.ingestMorphic ?? true,
      channel_owner: options.channelOwner ?? null,
    });
  }

  /** List indexed sub-chunk binary media, 3D/CAD mesh, GGUF/safetensors, MP4, PDF, and SQLite byte spans. */
  async listWorldMediaSpans(world = "main") {
    return this._request("GET", `/api/v1/worlds/${encodeURIComponent(world)}/media/spans`);
  }

  /** Zero-ETL sparse magic/header/span inspector for any binary file in a WorldCommit branch. */
  async inspectWorldBinaryHeader(path, world = "main") {
    return this._request(
      "GET",
      `/api/v1/worlds/${encodeURIComponent(world)}/media/inspect?path=${encodeURIComponent(path)}`
    );
  }

  /** O(log N + K) lexicographic FlatDirIndex prefix subtree summary. */
  async statWorldDirectoryTree(world = "main", prefix = "/") {
    return this._request(
      "GET",
      `/api/v1/worlds/${encodeURIComponent(world)}/fs/stat-tree?prefix=${encodeURIComponent(prefix)}`
    );
  }

  /** Execute NeurIPS/ICML HippoRAG Personalized PageRank via SQL GRAPH_PPR(...). */
  async graphPersonalizedPageRank(edgeTable, seedEntity, options = {}) {
    const alpha = Number(options.alpha ?? 0.85);
    const topK = Math.trunc(Number(options.topK ?? 16));
    const safeTbl = String(edgeTable).replace(/'/g, "''");
    const safeSeed = String(seedEntity).replace(/'/g, "''");
    return this.query(`SELECT * FROM GRAPH_PPR('${safeTbl}', '${safeSeed}', ${alpha}, ${topK})`);
  }

  /** List all 35 zero-tag binary software formats natively indexed by BinaryMediaCAS. */
  async listWorldBinaryFormats() {
    return this._request("GET", "/api/v1/worlds/formats");
  }

  /** Execute VLDB 2025 LOTUS calibrated two-threshold (tauLow, tauHigh) semantic confidence cascade. */
  async semanticLotusCascade(query, options = {}) {
    return this._request("POST", "/api/v1/semantic/cascade", {
      table: options.table ?? null,
      column: options.column ?? "body",
      candidates: options.candidates ?? [],
      query,
      tau_low: options.tauLow ?? options.tau_low ?? 0.18,
      tau_high: options.tauHigh ?? options.tau_high ?? 0.68,
      top_k: options.topK ?? options.top_k ?? 16,
    });
  }

  /** Execute SIGMOD 2023 Free Join with COLT Column-Oriented Lazy Tries. */
  async freeJoin(spec, options = {}) {
    return this._request("POST", "/api/v1/query/free_join", {
      spec,
      relations: options.relations ?? [],
      output_vars: options.outputVars ?? options.output_vars ?? null,
      max_rows: options.maxRows ?? options.max_rows ?? 1000,
    });
  }

  /** Execute CIDR 2025 Palimpzest 3D Pareto semantic query planner & executor. */
  async semanticPalimpzestPlan(options = {}) {
    return this._request("POST", "/api/v1/semantic/plan", {
      table: options.table ?? null,
      column: options.column ?? "body",
      candidates: options.candidates ?? [],
      query: options.query ?? null,
      predicates: options.predicates ?? [],
      min_quality: options.minQuality ?? options.min_quality ?? 0.9,
      max_energy_uj: options.maxEnergyUj ?? options.max_energy_uj ?? null,
      max_latency_ms: options.maxLatencyMs ?? options.max_latency_ms ?? null,
      policy: options.policy ?? "balanced_pareto",
      top_k: options.topK ?? options.top_k ?? 25,
    });
  }

  /** Snapshot Hendler et al. (SPAA 2010) Flat-Combining OLTP commit-wave telemetry. */
  async oltpCombinerStats() {
    return this._request("GET", "/api/v1/oltp/combiner-stats");
  }

  /** Upsert attributed vectors into a fused ACORN-gamma + Extended RaBitQ (1/2/4/8-bit) index. */
  async acornRabitqUpsert(index, nodes, options = {}) {
    return this._request("POST", "/api/v1/vector/acorn-rabitq/upsert", {
      index,
      dim: options.dim ?? null,
      ex_bits: options.exBits ?? options.ex_bits ?? 2,
      max_degree: options.maxDegree ?? options.max_degree ?? 16,
      exact_rerank: options.exactRerank ?? options.exact_rerank ?? true,
      nodes,
    });
  }

  /** Search a fused ACORN-gamma + Extended RaBitQ index with zero vector decodes on filtered-out nodes. */
  async acornRabitqSearch(index, query, options = {}) {
    return this._request("POST", "/api/v1/vector/acorn-rabitq/search", {
      index,
      query,
      filter: options.filter ?? null,
      predicates: options.predicates ?? [],
      top_k: options.topK ?? options.top_k ?? 10,
      ef_search: options.efSearch ?? options.ef_search ?? null,
    });
  }

  /** Initialize a stateful Forward-Push Incremental Personalized PageRank session. */
  async pprIncrementalInit(session, nodes, edges, seedWeights, options = {}) {
    return this._request("POST", "/api/v1/graphrag/ppr-incremental/init", {
      session,
      nodes,
      edges,
      seed_weights: seedWeights,
      damping: options.damping ?? 0.85,
      epsilon: options.epsilon ?? 1e-7,
      top_k: options.topK ?? options.top_k ?? 10,
    });
  }

  /** Apply dynamic edge additions/deletions to an IncrementalPprSession via signed Forward-Push. */
  async pprIncrementalDelta(session, options = {}) {
    return this._request("POST", "/api/v1/graphrag/ppr-incremental/delta", {
      session,
      added_edges: options.addedEdges ?? options.added_edges ?? [],
      removed_edges: options.removedEdges ?? options.removed_edges ?? [],
      top_k: options.topK ?? options.top_k ?? 10,
    });
  }

  /** Compile & evaluate arithmetic projections in 512-lane L1 SSA Register VM with CSE & peephole fusion. */
  async regVmEval(expressions, options = {}) {
    return this._request("POST", "/api/v1/sql/reg-vm/eval", {
      expressions,
      filters: options.filters ?? null,
      columns: options.columns ?? {},
      table: options.table ?? null,
    });
  }

  /** Initialize a stateful Bilinear DBSP Z-set incremental join-aggregate IVM session. */
  async dbspJoinDeltaInit(session, options = {}) {
    return this._request("POST", "/api/v1/dbsp/join-delta/init", {
      session,
      measure_op: options.measureOp ?? options.measure_op ?? "product",
      use_right_group_key: options.useRightGroupKey ?? options.use_right_group_key ?? true,
      initial_left: options.initialLeft ?? options.initial_left ?? [],
      initial_right: options.initialRight ?? options.initial_right ?? [],
      verify_exact: options.verifyExact ?? options.verify_exact ?? true,
    });
  }

  /** Apply signed Z-set tuple deltas via exact bilinear DBSP join identity. */
  async dbspJoinDeltaApply(session, options = {}) {
    return this._request("POST", "/api/v1/dbsp/join-delta/apply", {
      session,
      delta_left: options.deltaLeft ?? options.delta_left ?? [],
      delta_right: options.deltaRight ?? options.delta_right ?? [],
      verify_exact: options.verifyExact ?? options.verify_exact ?? true,
    });
  }

  /** Calibrate & query the Abacus UCB1-Tuned online multi-armed bandit semantic operator router. */
  async abacusCalibrate(session, options = {}) {
    return this._request("POST", "/api/v1/semantic/abacus/calibrate", {
      session,
      exploration_c: options.explorationC ?? options.exploration_c ?? null,
      arms: options.arms ?? [],
      observations: options.observations ?? [],
      min_quality: options.minQuality ?? options.min_quality ?? 0.85,
      max_joules: options.maxJoules ?? options.max_joules ?? null,
      max_cost_usd: options.maxCostUsd ?? options.max_cost_usd ?? null,
    });
  }

  /** Auto-diff two live SQL tables across INSERT/UPDATE/DELETE and maintain exact bilinear DBSP Z-set join IVM. */
  async dbspJoinSyncTables(session, options = {}) {
    return this._request("POST", "/api/v1/dbsp/join-delta/sync-tables", {
      session,
      left_table: options.leftTable ?? options.left_table,
      left_id_col: options.leftIdCol ?? options.left_id_col,
      left_join_col: options.leftJoinCol ?? options.left_join_col,
      left_group_col: options.leftGroupCol ?? options.left_group_col,
      left_measure_col: options.leftMeasureCol ?? options.left_measure_col,
      right_table: options.rightTable ?? options.right_table,
      right_id_col: options.rightIdCol ?? options.right_id_col,
      right_join_col: options.rightJoinCol ?? options.right_join_col,
      right_group_col: options.rightGroupCol ?? options.right_group_col,
      right_measure_col: options.rightMeasureCol ?? options.right_measure_col,
      measure_op: options.measureOp ?? options.measure_op ?? "product",
      use_right_group_key: options.useRightGroupKey ?? options.use_right_group_key ?? true,
      verify_exact: options.verifyExact ?? options.verify_exact ?? true,
    });
  }

  /** Upsert a 3-container RoaringBitmap32 (Array / Bitmap / Runs RLE) and run-optimize. */
  async roaringUpsert(name, options = {}) {
    return this._request("POST", "/api/v1/index/roaring/upsert", {
      name,
      ids: options.ids ?? [],
      ranges: options.ranges ?? [],
      spec: options.spec ?? null,
      replace: options.replace ?? false,
    });
  }

  /** Execute SIMD/branchless AND / OR / AND-NOT across named RoaringBitmap32 containers. */
  async roaringIntersect(bitmaps, options = {}) {
    return this._request("POST", "/api/v1/index/roaring/intersect", {
      bitmaps,
      exclude_bitmaps: options.excludeBitmaps ?? options.exclude_bitmaps ?? [],
      op: options.op ?? "and",
      sample_limit: options.sampleLimit ?? options.sample_limit ?? 32,
    });
  }

  /** Inspect zero-scan O(|Delta|) DBSP_JOIN_SYNC base-table CDC watcher watermarks. */
  async dbspCdcWatcherStats() {
    return this._request("GET", "/api/v1/dbsp/cdc-watchers/stats");
  }

  /** Build a SIGMOD 2024 Grafite/SuRF-class Elias-Fano SuccinctRangeFilter (0 false negatives). */
  async rangeFilterBuild(name, options = {}) {
    return this._request("POST", "/api/v1/index/range-filter/build", {
      name,
      keys: options.keys ?? [],
      spec: options.spec ?? null,
      table: options.table ?? null,
      column: options.column ?? null,
      partition_rows: options.partitionRows ?? options.partition_rows ?? 0,
      resolution_bits: options.resolutionBits ?? options.resolution_bits ?? 10,
    });
  }

  /** Probe a named SuccinctRangeFilter over [lo, hi] with 0 false negatives. */
  async rangeFilterProbe(name, lo, hi) {
    return this._request("POST", "/api/v1/index/range-filter/probe", {
      name,
      lo,
      hi,
    });
  }

  /** Return the 75-format zero-tag Binary CAS catalog grouped by software domain. */
  async binaryCasDomainSummary() {
    return this._request("GET", "/api/v1/world/binary-cas/domain-summary");
  }

  /** Encode an i64 column or slice into SIGMOD 2023 FastLanes-1024 16-lane transposed bit-planes. */
  async fastlanesEncode(handle, options = {}) {
    return this._request("POST", "/api/v1/index/fastlanes/encode", {
      handle,
      values: options.values ?? [],
      spec: options.spec ?? null,
      table: options.table ?? null,
      column: options.column ?? null,
    });
  }

  /** Execute a fused WHERE val BETWEEN lo AND hi + exact i128 SUM scan over a FastLanes-1024 column. */
  async fastlanesScan(handle, lo, hi) {
    return this._request("POST", "/api/v1/index/fastlanes/scan", {
      handle,
      lo,
      hi,
    });
  }

  /** Synchronize a multi-way (2..=6 tables) telescoping zero-scan CDC DBSP Z-Set join + GROUP BY IVM session. */
  async dbspMultiJoinSync(session, specs, options = {}) {
    return this._request("POST", "/api/v1/dbsp/multi-join/sync", {
      session,
      specs,
      group_table_idx: options.groupTableIdx ?? options.group_table_idx ?? 0,
      measure_op: options.measureOp ?? options.measure_op ?? "product",
      verify_exact: options.verifyExact ?? options.verify_exact ?? true,
    });
  }

  /** Build a VLDB 2020 Optimal Piecewise Geometric Model Learned Index (PGM-Index). */
  async pgmBuild(name, options = {}) {
    return this._request("POST", "/api/v1/index/pgm/build", {
      name,
      epsilon: options.epsilon ?? 64,
      keys: options.keys ?? [],
      table: options.table ?? null,
      column: options.column ?? null,
    });
  }

  /** Query a registered PGM-Index for exact [lo, hi] COUNT + i128 SUM. */
  async pgmQuery(name, lo, hi) {
    return this._request("POST", "/api/v1/index/pgm/query", {
      name,
      lo,
      hi,
    });
  }

  /** Atomically save a multi-way DBSP Z-Set IVM session to a JMJD\x01 NVMe snapshot. */
  async dbspMultiJoinCheckpoint(session, options = {}) {
    return this._request("POST", "/api/v1/dbsp/multi-join/checkpoint", {
      session,
      path: options.path ?? null,
    });
  }

  /** Cold-restore a multi-way DBSP Z-Set IVM session from a JMJD\x01 snapshot (0 SQL rows scanned). */
  async dbspMultiJoinRestore(session, options = {}) {
    return this._request("POST", "/api/v1/dbsp/multi-join/restore", {
      session,
      path: options.path ?? null,
    });
  }

  /** Mutate (seed, upsert, delete, compact, status) a VLDB 2020 §4 DynamicPGM-Index LSM cascade. */
  async dynamicPgmMutate(name, options = {}) {
    return this._request("POST", "/api/v1/index/dynamic-pgm/mutate", {
      name,
      op: options.op ?? "upsert",
      epsilon: options.epsilon ?? 32,
      pairs: options.pairs ?? [],
      keys: options.keys ?? [],
      table: options.table ?? null,
      key_column: options.keyColumn ?? options.key_column ?? null,
      value_column: options.valueColumn ?? options.value_column ?? null,
      session_id: options.sessionId ?? options.session_id ?? null,
    });
  }

  /** Query a DynamicPGM-Index over [lo, hi] for exact net matched_rows + sum_values (0 SQL drift). */
  async dynamicPgmQuery(name, lo, hi) {
    return this._request("POST", "/api/v1/index/dynamic-pgm/query", {
      name,
      lo,
      hi,
    });
  }

  /** Append, cold-replay, compact, or inspect a self-framing JMDL\x01 DBSP Z-Set delta-log checkpoint. */
  async dbspMultiJoinDeltaCheckpoint(session, options = {}) {
    return this._request("POST", "/api/v1/dbsp/multi-join/delta-checkpoint", {
      session,
      action: options.action ?? "append",
      base_path: options.basePath ?? options.base_path ?? null,
      delta_path: options.deltaPath ?? options.delta_path ?? null,
      max_delta_frames: options.maxDeltaFrames ?? options.max_delta_frames ?? 16,
      force_compact: options.forceCompact ?? options.force_compact ?? false,
    });
  }

  /** Build a PVLDB 2020 §5 MultiDimPGM 3D Z-order + BIGMIN learned spatial index. */
  async multidimPgmBuild(name, options = {}) {
    return this._request("POST", "/api/v1/index/multidim-pgm/build", {
      name,
      epsilon: options.epsilon ?? 64,
      points: options.points ?? [],
      table: options.table ?? null,
      x_column: options.xColumn ?? options.x_column ?? null,
      y_column: options.yColumn ?? options.y_column ?? null,
      z_column: options.zColumn ?? options.z_column ?? null,
      value_column: options.valueColumn ?? options.value_column ?? null,
      session_id: options.sessionId ?? options.session_id ?? null,
    });
  }

  /** Query a MultiDimPGM-Index over an exact 3D orthogonal box [xLo..xHi] × [yLo..yHi] × [zLo..zHi]. */
  async multidimPgmQuery(name, xLo, xHi, yLo, yHi, zLo, zHi) {
    return this._request("POST", "/api/v1/index/multidim-pgm/query", {
      name,
      x_lo: xLo,
      x_hi: xHi,
      y_lo: yLo,
      y_hi: yHi,
      z_lo: zLo,
      z_hi: zHi,
    });
  }

  /** Encode into or range-scan a SIGMOD 2023 × BtrBlocks Cascaded FastLanes-1024 (JFL3\x01) column. */
  async fastlanesCascadeScan(handle, options = {}) {
    return this._request("POST", "/api/v1/index/fastlanes-cascade/scan", {
      handle,
      action: options.action ?? "encode_and_scan",
      values: options.values ?? [],
      table: options.table ?? null,
      column: options.column ?? null,
      lo: options.lo ?? 0,
      hi: options.hi ?? 0,
      session_id: options.sessionId ?? options.session_id ?? null,
    });
  }

  /** Inspect zero-ETL headers and HTTP 206 spans across the 100-format Universal Binary CAS. */
  async inspectProtobufOpenvdbEbpfSpans(path, options = {}) {
    return this._request("POST", "/api/v1/worlds/media/inspect-protobuf-openvdb-ebpf", {
      world: options.world ?? "main",
      path,
      max_spans: options.maxSpans ?? options.max_spans ?? 64,
    });
  }

  /** Build a SIGMOD 2020 Flood multi-dimensional learned grid + PLA spatial index. */
  async floodBuild(name, options = {}) {
    return this._request("POST", "/api/v1/index/flood/build", {
      name,
      grid_bins_0: options.gridBins0 ?? options.grid_bins_0 ?? 16,
      grid_bins_1: options.gridBins1 ?? options.grid_bins_1 ?? 16,
      sort_axis: options.sortAxis ?? options.sort_axis ?? null,
      epsilon: options.epsilon ?? 32,
      points: options.points ?? [],
      table: options.table ?? null,
      x_column: options.xColumn ?? options.x_column ?? null,
      y_column: options.yColumn ?? options.y_column ?? null,
      z_column: options.zColumn ?? options.z_column ?? null,
      value_column: options.valueColumn ?? options.value_column ?? null,
      session_id: options.sessionId ?? options.session_id ?? null,
    });
  }

  /** Query a FloodIndex over an exact 3D orthogonal box [xLo..xHi] × [yLo..yHi] × [zLo..zHi]. */
  async floodQuery(name, xLo, xHi, yLo, yHi, zLo, zHi) {
    return this._request("POST", "/api/v1/index/flood/query", {
      name,
      x_lo: xLo,
      x_hi: xHi,
      y_lo: yLo,
      y_hi: yHi,
      z_lo: zLo,
      z_hi: zHi,
    });
  }

  /** Encode into or out-of-core range-scan a .jcol v3 (JCL3\x01 + JFL3\x01) column. */
  async jcolV3Scan(handle, options = {}) {
    return this._request("POST", "/api/v1/index/jcol-v3/scan", {
      handle,
      action: options.action ?? "encode_and_scan",
      values: options.values ?? [],
      table: options.table ?? null,
      column: options.column ?? null,
      seg_rows: options.segRows ?? options.seg_rows ?? 16384,
      lo: options.lo ?? 0,
      hi: options.hi ?? 0,
      session_id: options.sessionId ?? options.session_id ?? null,
    });
  }

  /** Inspect zero-ETL headers and HTTP 206 spans across the 100-format Universal Binary CAS (v0.44.0). */
  async inspectQuantumCadProteomicsSpans(path, options = {}) {
    return this._request("POST", "/api/v1/worlds/media/inspect-quantum-cad-proteomics", {
      world: options.world ?? "main",
      path,
      max_spans: options.maxSpans ?? options.max_spans ?? 64,
    });
  }
}

export function connect(url = "http://127.0.0.1:8080", options = {}) {
  return new JouleDBClient(url, options);
}
