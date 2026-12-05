export declare const VERSION: string;

export interface JouleDBClientOptions {
  token?: string;
  fetch?: typeof fetch;
}

export interface QueryResponse {
  columns: string[];
  rows: unknown[][];
  affected_rows?: number | null;
  execution_time_ms: number;
  energy_joules?: number | null;
  device_target?: string | null;
  energy_receipt?: Record<string, unknown> | null;
}

export interface MigrationCutoverCertificate {
  migration_id: string;
  source_format: string;
  tables_or_collections: string[];
  snapshot_rows_ingested: number;
  cdc_events_applied: number;
  final_reconciled_rows: number;
  source_multiset_blake3: string;
  target_multiset_blake3: string;
  zero_row_drift: boolean;
  shadow_queries_checked: number;
  shadow_parity_rate: number;
  cutover_write_freeze_ms: number;
  pq_signature_verified: boolean;
}

export declare class JouleDBError extends Error {
  status: number;
  constructor(message: string, status?: number);
}

export declare class JouleDBClient {
  url: string;
  token: string | null;
  constructor(url?: string, options?: JouleDBClientOptions);
  query(sql: string, params?: Record<string, unknown>): Promise<QueryResponse>;
  unsilo(fragments?: unknown[], intent?: string): Promise<Record<string, unknown>>;
  morphRules(
    fragments: unknown[],
    morphDsl: string,
    customLensDsl?: string | null
  ): Promise<Record<string, unknown>>;
  migrateRun(
    sourceFormat: string,
    payload: string,
    collectionOrTable?: string,
    cdcEvents?: unknown[]
  ): Promise<MigrationCutoverCertificate>;
  migrateCertify(): Promise<Record<string, unknown>>;
  trustAudit(): Promise<Record<string, unknown>>;
  sbom(): Promise<Record<string, unknown>>;
  bridgeMatrix(): Promise<Record<string, unknown>>;
  chat(prompt: string, model?: string): Promise<Record<string, unknown>>;
  powerhouseSuite(): Promise<Record<string, unknown>>;
  forkWorld(
    name: string,
    options?: {
      parent?: string;
      ociImage?: string | null;
      energyBudgetUj?: number | null;
      guardrailsStrict?: boolean;
    }
  ): Promise<Record<string, unknown>>;
  writeWorldFile(
    world: string,
    path: string,
    content: string,
    actor?: string,
    promptIntent?: string | null
  ): Promise<Record<string, unknown>>;
  diffWorld(world: string): Promise<Record<string, unknown>>;
  mergeWorld(
    world: string,
    options?: {
      target?: string | null;
      allowConflicts?: boolean;
      deleteAfter?: boolean;
    }
  ): Promise<Record<string, unknown>>;
  undoWorld(world?: string, actor?: string): Promise<Record<string, unknown>>;
  stageWorldOutbox(
    world: string,
    idempotencyKey: string,
    targetUri: string,
    payload?: unknown,
    kind?: string
  ): Promise<Record<string, unknown>>;
  startWorldNfs(port?: number): Promise<Record<string, unknown>>;
  execWorld(
    world: string,
    program: string,
    args?: string[],
    options?: { cwd?: string; timeoutMs?: number }
  ): Promise<Record<string, unknown>>;
  snapshotWorld(
    world: string,
    wasmPath: string,
    options?: { tag?: string | null; args?: string[]; timeoutMs?: number }
  ): Promise<Record<string, unknown>>;
  resumeWorldSnapshot(
    world: string,
    snapshotId: string,
    options?: { entrypoint?: string | null; args?: string[]; timeoutMs?: number }
  ): Promise<Record<string, unknown>>;
  diffWorldSnapshots(
    snapshotA: string,
    snapshotB: string
  ): Promise<Record<string, unknown>>;
  verifyWorldSnapshot(
    snapshotId: string,
    options?: { replay?: boolean; entrypoint?: string | null }
  ): Promise<Record<string, unknown>>;
  fanoutWorldSnapshot(
    snapshotId: string,
    options?: {
      count?: number;
      branchArgs?: string[][] | null;
      baseWorld?: string | null;
      branchPrefix?: string | null;
      entrypoint?: string | null;
      mergeInto?: string | null;
      cleanupBranches?: boolean;
      timeoutMs?: number;
    }
  ): Promise<Record<string, unknown>>;
  pruneWorldSnapshots(options?: {
    world?: string | null;
    keepLatest?: number;
  }): Promise<Record<string, unknown>>;
  tournamentWorldSnapshot(
    snapshotId: string,
    scoreSql: string,
    options?: {
      direction?: "MAXIMIZE" | "MINIMIZE" | string;
      maxEnergyUj?: number | null;
      count?: number;
      branchArgs?: string[][] | null;
      baseWorld?: string | null;
      branchPrefix?: string | null;
      entrypoint?: string | null;
      mergeInto?: string | null;
      cleanupBranches?: boolean;
      keepWinner?: boolean;
      timeoutMs?: number;
    }
  ): Promise<Record<string, unknown>>;
  listWorldTournaments(): Promise<Record<string, unknown>>;
  ingestScholarSeam(
    seam: string,
    options?: {
      world?: string | null;
      payload?: unknown;
      rawText?: string | null;
      mediaId?: string | null;
      baseUri?: string | null;
      channelOwner?: string | null;
      mediaDurationMs?: number | null;
      claims?: unknown[];
    }
  ): Promise<Record<string, unknown>>;
  ingestScholarTvSeam(
    payload: unknown,
    options?: { world?: string | null }
  ): Promise<Record<string, unknown>>;
  checkpointScholar(): Promise<Record<string, unknown>>;
  scholarStatus(): Promise<Record<string, unknown>>;
  distinguishScholar(
    queryText?: string,
    options?: {
      limit?: number;
      modalityFilter?: string | null;
      timeWindowMs?: [number, number] | null;
      spectralProbe?: number[];
      visualProbe?: number[];
      sensorProbe?: number[];
      spatialProbe?: [number, number, number] | null;
      maxBasinsToProbe?: number | null;
      calibrateIters?: number;
    }
  ): Promise<Record<string, unknown>>;
  listDistinctionReceipts(): Promise<Record<string, unknown>>;
  verifyDistinctionReceipt(
    coseSign1Hex: string,
    verifyingKeyHex?: string | null
  ): Promise<Record<string, unknown>>;
  scholarConformance(): Promise<Record<string, unknown>>;
  listMorphicBasins(): Promise<Record<string, unknown>>;
  distinguishMorphicClaims(
    query?: string,
    options?: {
      topK?: number;
      top_k?: number;
      claims?: Record<string, unknown>[];
      mediaUrl?: string | null;
      timeWindowMs?: [number, number] | null;
      frequencyBandHz?: [number, number] | null;
      saliencyHint?: number | null;
      spatial?: Record<string, unknown> | null;
      stancePolarity?: string | null;
      speaker?: string | null;
      bilibiliSeam?: Record<string, unknown> | null;
      podcastSeam?: Record<string, unknown> | null;
      retractClaimIds?: string[];
    }
  ): Promise<Record<string, unknown>>;
  distinguish_morphic_claims(
    query?: string,
    options?: Record<string, unknown>
  ): Promise<Record<string, unknown>>;
  verifyPpdReceipt(
    coseSign1Hex: string,
    verifyingKeyHex: string
  ): Promise<Record<string, unknown>>;
  verify_ppd_receipt(
    coseSign1Hex: string,
    verifyingKeyHex: string
  ): Promise<Record<string, unknown>>;
  putWorldChunkedBlob(
    world: string,
    path: string,
    options?: {
      contentUtf8?: string | null;
      contentBase64?: string | null;
      logicalSize?: number | null;
      sparseExtentsBase64?: [number, string][];
      strategy?: string;
      fixedChunkBytes?: number | null;
      actor?: string;
      unmergeable?: boolean | null;
    }
  ): Promise<Record<string, unknown>>;
  readWorldBlobRange(
    world: string,
    path: string,
    offset?: number,
    len?: number
  ): Promise<Record<string, unknown>>;
  lockWorldAsset(
    world: string,
    path: string,
    options?: { actor?: string; ttlMs?: number | null }
  ): Promise<Record<string, unknown>>;
  unlockWorldAsset(
    world: string,
    path: string,
    force?: boolean
  ): Promise<Record<string, unknown>>;
  obliterateWorldAsset(
    world: string,
    selector: string,
    options?: { dryRun?: boolean; force?: boolean }
  ): Promise<Record<string, unknown>>;
  setWorldView(world: string, rules?: string[]): Promise<Record<string, unknown>>;
  addWorldLink(
    world: string,
    mountPrefix: string,
    targetWorld: string,
    options?: { sourcePrefix?: string; pinnedCommitId?: string | null; autoFollow?: boolean }
  ): Promise<Record<string, unknown>>;
  addWorldLayer(
    world: string,
    mountPrefix: string,
    sourceWorld: string,
    options?: { sourcePrefix?: string; priority?: number }
  ): Promise<Record<string, unknown>>;
  forkPartitionCopyOnRead(
    srcPartition: string,
    dstPartition: string,
    authorizedPartitions?: string[]
  ): Promise<Record<string, unknown>>;
  ingestLoreSeam(
    world: string,
    packet: Record<string, unknown>
  ): Promise<Record<string, unknown>>;
  indexWorldMedia(
    world?: string,
    options?: {
      pathPrefix?: string;
      audioWindowMs?: number;
      maxSpansPerFile?: number;
      ingestMorphic?: boolean;
      channelOwner?: string | null;
    }
  ): Promise<Record<string, unknown>>;
  listWorldMediaSpans(world?: string): Promise<Record<string, unknown>>;
  inspectWorldBinaryHeader(path: string, world?: string): Promise<Record<string, unknown>>;
  statWorldDirectoryTree(world?: string, prefix?: string): Promise<Record<string, unknown>>;
  graphPersonalizedPageRank(
    edgeTable: string,
    seedEntity: string,
    options?: { alpha?: number; topK?: number }
  ): Promise<QueryResult>;
  listWorldBinaryFormats(): Promise<Record<string, unknown>>;
  semanticLotusCascade(
    query: string,
    options?: {
      table?: string | null;
      column?: string;
      candidates?: Array<{ id: string; text: string }>;
      tauLow?: number;
      tauHigh?: number;
      topK?: number;
    }
  ): Promise<Record<string, unknown>>;
  freeJoin(
    spec: string,
    options?: {
      relations?: Array<{ name: string; arity?: number; rows: number[][] }>;
      outputVars?: string[] | null;
      maxRows?: number;
    }
  ): Promise<Record<string, unknown>>;
  semanticPalimpzestPlan(options?: {
    table?: string | null;
    column?: string;
    candidates?: Array<{ id: string; text: string }>;
    query?: string | null;
    predicates?: Array<{ criterion: string; threshold?: number }>;
    minQuality?: number;
    maxEnergyUj?: number | null;
    maxLatencyMs?: number | null;
    policy?: string;
    topK?: number;
  }): Promise<Record<string, unknown>>;
  oltpCombinerStats(): Promise<Record<string, unknown>>;
  acornRabitqUpsert(
    index: string,
    nodes: Array<{ id: number; vector: number[]; attrs?: Record<string, unknown> }>,
    options?: {
      dim?: number | null;
      exBits?: number;
      maxDegree?: number;
      exactRerank?: boolean;
    }
  ): Promise<Record<string, unknown>>;
  acornRabitqSearch(
    index: string,
    query: number[],
    options?: {
      filter?: string | null;
      predicates?: Array<Record<string, unknown>>;
      topK?: number;
      efSearch?: number | null;
    }
  ): Promise<Record<string, unknown>>;
  pprIncrementalInit(
    session: string,
    nodes: number[],
    edges: Array<[number, number]>,
    seedWeights: Record<string, number>,
    options?: { damping?: number; epsilon?: number; topK?: number }
  ): Promise<Record<string, unknown>>;
  pprIncrementalDelta(
    session: string,
    options?: {
      addedEdges?: Array<[number, number]>;
      removedEdges?: Array<[number, number]>;
      topK?: number;
    }
  ): Promise<Record<string, unknown>>;
  regVmEval(
    expressions: string,
    options?: {
      filters?: string | null;
      columns?: Record<string, number[]>;
      table?: string | null;
    }
  ): Promise<Record<string, unknown>>;
  dbspJoinDeltaInit(
    session: string,
    options?: {
      measureOp?: string;
      useRightGroupKey?: boolean;
      initialLeft?: Array<Record<string, unknown>>;
      initialRight?: Array<Record<string, unknown>>;
      verifyExact?: boolean;
    }
  ): Promise<Record<string, unknown>>;
  dbspJoinDeltaApply(
    session: string,
    options?: {
      deltaLeft?: Array<Record<string, unknown>>;
      deltaRight?: Array<Record<string, unknown>>;
      verifyExact?: boolean;
    }
  ): Promise<Record<string, unknown>>;
  abacusCalibrate(
    session: string,
    options?: {
      explorationC?: number | null;
      arms?: Array<Record<string, unknown>>;
      observations?: Array<Record<string, unknown>>;
      minQuality?: number;
      maxJoules?: number | null;
      maxCostUsd?: number | null;
    }
  ): Promise<Record<string, unknown>>;
  dbspJoinSyncTables(
    session: string,
    options: {
      leftTable: string;
      leftIdCol: string;
      leftJoinCol: string;
      leftGroupCol: string;
      leftMeasureCol: string;
      rightTable: string;
      rightIdCol: string;
      rightJoinCol: string;
      rightGroupCol: string;
      rightMeasureCol: string;
      measureOp?: string;
      useRightGroupKey?: boolean;
      verifyExact?: boolean;
    }
  ): Promise<Record<string, unknown>>;
  roaringUpsert(
    name: string,
    options?: {
      ids?: number[];
      ranges?: Array<[number, number]>;
      spec?: string | null;
      replace?: boolean;
    }
  ): Promise<Record<string, unknown>>;
  roaringIntersect(
    bitmaps: string[],
    options?: {
      excludeBitmaps?: string[];
      op?: string;
      sampleLimit?: number;
    }
  ): Promise<Record<string, unknown>>;
  dbspCdcWatcherStats(): Promise<Record<string, unknown>>;
  rangeFilterBuild(
    name: string,
    options?: {
      keys?: number[];
      spec?: string | null;
      table?: string | null;
      column?: string | null;
      partitionRows?: number;
      resolutionBits?: number;
    }
  ): Promise<Record<string, unknown>>;
  rangeFilterProbe(
    name: string,
    lo: number,
    hi: number
  ): Promise<Record<string, unknown>>;
  binaryCasDomainSummary(): Promise<Record<string, unknown>>;
  fastlanesEncode(
    handle: string,
    options?: {
      values?: number[];
      spec?: string | null;
      table?: string | null;
      column?: string | null;
    }
  ): Promise<Record<string, unknown>>;
  fastlanesScan(
    handle: string,
    lo: number,
    hi: number
  ): Promise<Record<string, unknown>>;
  dbspMultiJoinSync(
    session: string,
    specs: Array<Record<string, unknown>>,
    options?: {
      groupTableIdx?: number;
      measureOp?: string;
      verifyExact?: boolean;
    }
  ): Promise<Record<string, unknown>>;
  pgmBuild(
    name: string,
    options?: {
      epsilon?: number;
      keys?: number[];
      table?: string | null;
      column?: string | null;
    }
  ): Promise<Record<string, unknown>>;
  pgmQuery(
    name: string,
    lo: number,
    hi: number
  ): Promise<Record<string, unknown>>;
  dbspMultiJoinCheckpoint(
    session: string,
    options?: { path?: string | null }
  ): Promise<Record<string, unknown>>;
  dbspMultiJoinRestore(
    session: string,
    options?: { path?: string | null }
  ): Promise<Record<string, unknown>>;
  dynamicPgmMutate(
    name: string,
    options?: {
      op?: "seed" | "upsert" | "delete" | "compact" | "status" | string;
      epsilon?: number;
      pairs?: Array<[number, number]>;
      keys?: number[];
      table?: string | null;
      keyColumn?: string | null;
      valueColumn?: string | null;
      sessionId?: string | null;
    }
  ): Promise<Record<string, unknown>>;
  dynamicPgmQuery(
    name: string,
    lo: number,
    hi: number
  ): Promise<Record<string, unknown>>;
  dbspMultiJoinDeltaCheckpoint(
    session: string,
    options?: {
      action?: "append" | "restore" | "compact" | "status" | string;
      basePath?: string | null;
      deltaPath?: string | null;
      maxDeltaFrames?: number;
      forceCompact?: boolean;
    }
  ): Promise<Record<string, unknown>>;
  multidimPgmBuild(
    name: string,
    options?: {
      epsilon?: number;
      points?: Array<[number, number, number, number]>;
      table?: string | null;
      xColumn?: string | null;
      yColumn?: string | null;
      zColumn?: string | null;
      valueColumn?: string | null;
      sessionId?: string | null;
    }
  ): Promise<Record<string, unknown>>;
  multidimPgmQuery(
    name: string,
    xLo: number,
    xHi: number,
    yLo: number,
    yHi: number,
    zLo: number,
    zHi: number
  ): Promise<Record<string, unknown>>;
  fastlanesCascadeScan(
    handle: string,
    options?: {
      action?: "encode" | "scan" | "encode_and_scan" | string;
      values?: number[];
      table?: string | null;
      column?: string | null;
      lo?: number;
      hi?: number;
      sessionId?: string | null;
    }
  ): Promise<Record<string, unknown>>;
  inspectProtobufOpenvdbEbpfSpans(
    path: string,
    options?: {
      world?: string;
      maxSpans?: number;
    }
  ): Promise<Record<string, unknown>>;
  floodBuild(
    name: string,
    options?: {
      gridBins0?: number;
      gridBins1?: number;
      sortAxis?: number | null;
      epsilon?: number;
      points?: Array<[number, number, number, number]>;
      table?: string | null;
      xColumn?: string | null;
      yColumn?: string | null;
      zColumn?: string | null;
      valueColumn?: string | null;
      sessionId?: string | null;
    }
  ): Promise<Record<string, unknown>>;
  floodQuery(
    name: string,
    xLo: number,
    xHi: number,
    yLo: number,
    yHi: number,
    zLo: number,
    zHi: number
  ): Promise<Record<string, unknown>>;
  jcolV3Scan(
    handle: string,
    options?: {
      action?: "encode" | "scan" | "encode_and_scan" | string;
      values?: number[];
      table?: string | null;
      column?: string | null;
      segRows?: number;
      lo?: number;
      hi?: number;
      sessionId?: string | null;
    }
  ): Promise<Record<string, unknown>>;
  inspectQuantumCadProteomicsSpans(
    path: string,
    options?: {
      world?: string;
      maxSpans?: number;
    }
  ): Promise<Record<string, unknown>>;
}

export declare function connect(
  url?: string,
  options?: JouleDBClientOptions
): JouleDBClient;
