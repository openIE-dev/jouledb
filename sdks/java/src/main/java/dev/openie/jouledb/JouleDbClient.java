package dev.openie.jouledb;

import java.io.IOException;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;

/**
 * Official zero-dependency Java 17+ SDK for JouleDB v0.44.0.
 */
public final class JouleDbClient {
    public static final String VERSION = "0.44.0";
    private final String baseUrl;
    private final String bearerToken;
    private final HttpClient http;

    public JouleDbClient(String baseUrl, String bearerToken) {
        this.baseUrl = baseUrl.endsWith("/") ? baseUrl.substring(0, baseUrl.length() - 1) : baseUrl;
        this.bearerToken = bearerToken;
        this.http = HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(15))
                .build();
    }

    public JouleDbClient(String baseUrl) {
        this(baseUrl, null);
    }

    public String queryRawJson(String sql) throws IOException, InterruptedException {
        String escaped = sql.replace("\\", "\\\\").replace("\"", "\\\"");
        return postJson("/api/v1/query", "{\"sql\":\"" + escaped + "\"}");
    }

    public String migrateCertifyRawJson() throws IOException, InterruptedException {
        return postJson("/api/v1/migrate/certify", "{}");
    }

    public String trustAuditRawJson() throws IOException, InterruptedException {
        return postJson("/api/v1/trust/compliance_audit", "{}");
    }

    public String powerhouseSuiteRawJson() throws IOException, InterruptedException {
        return postJson("/api/v1/bench/v1_powerhouse", "{}");
    }

    public String forkWorldRawJson(String name, String parent) throws IOException, InterruptedException {
        String p = (parent == null || parent.isEmpty()) ? "main" : parent;
        return postJson("/api/v1/worlds/fork", "{\"name\":\"" + escapeJson(name) + "\",\"parent\":\"" + escapeJson(p) + "\"}");
    }

    public String listWorldTournamentsRawJson() throws IOException, InterruptedException {
        return getJson("/api/v1/worlds/tournaments");
    }

    public String ingestScholarSeamRawJson(String seam, String rawText) throws IOException, InterruptedException {
        return postJson("/api/v1/scholar/ingest", "{\"seam\":\"" + escapeJson(seam) + "\",\"raw_text\":\"" + escapeJson(rawText) + "\"}");
    }

    public String distinguishScholarRawJson(String queryText, int limit) throws IOException, InterruptedException {
        int k = limit > 0 ? limit : 8;
        return postJson("/api/v1/scholar/distinguish", "{\"query_text\":\"" + escapeJson(queryText) + "\",\"limit\":" + k + "}");
    }

    public String verifyDistinctionReceiptRawJson(String coseSign1Hex, String verifyingKeyHex) throws IOException, InterruptedException {
        if (verifyingKeyHex == null || verifyingKeyHex.isEmpty()) {
            return postJson("/api/v1/scholar/verify", "{\"cose_sign1_hex\":\"" + escapeJson(coseSign1Hex) + "\"}");
        }
        return postJson("/api/v1/scholar/verify", "{\"cose_sign1_hex\":\"" + escapeJson(coseSign1Hex) + "\",\"verifying_key_hex\":\"" + escapeJson(verifyingKeyHex) + "\"}");
    }

    public String scholarConformanceRawJson() throws IOException, InterruptedException {
        return getJson("/api/v1/scholar/conformance");
    }

    public String listDistinctionReceiptsRawJson() throws IOException, InterruptedException {
        return getJson("/api/v1/scholar/receipts");
    }

    public String listMorphicBasinsRawJson() throws IOException, InterruptedException {
        return getJson("/api/v1/scholar/basins");
    }

    public String ingestScholarTvSeamRawJson(String rawPayloadJson, String world) throws IOException, InterruptedException {
        if (world == null || world.isEmpty()) {
            return postJson("/api/v1/scholar/ingest", "{\"seam\":\"openie_tv\",\"raw_text\":\"" + escapeJson(rawPayloadJson) + "\"}");
        }
        return postJson("/api/v1/scholar/ingest", "{\"seam\":\"openie_tv\",\"world\":\"" + escapeJson(world) + "\",\"raw_text\":\"" + escapeJson(rawPayloadJson) + "\"}");
    }

    public String checkpointScholarRawJson() throws IOException, InterruptedException {
        return postJson("/api/v1/scholar/checkpoint", "{}");
    }

    public String scholarStatusRawJson() throws IOException, InterruptedException {
        return getJson("/api/v1/scholar/status");
    }

    public String putWorldChunkedBlobRawJson(String world, String path, String contentBase64, long logicalSize, String strategy) throws IOException, InterruptedException {
        String st = (strategy == null || strategy.isEmpty()) ? "fastcdc" : strategy;
        String w = URLEncoder.encode(world, StandardCharsets.UTF_8);
        return postJson("/api/v1/worlds/" + w + "/blobs",
                "{\"path\":\"" + escapeJson(path) + "\",\"content_base64\":\"" + escapeJson(contentBase64) + "\",\"logical_size\":" + logicalSize + ",\"strategy\":\"" + escapeJson(st) + "\"}");
    }

    public String readWorldBlobRangeRawJson(String world, String path, long offset, int len) throws IOException, InterruptedException {
        String w = URLEncoder.encode(world, StandardCharsets.UTF_8);
        String p = URLEncoder.encode(path, StandardCharsets.UTF_8);
        return getJson("/api/v1/worlds/" + w + "/blobs/range?path=" + p + "&offset=" + offset + "&len=" + len);
    }

    public String lockWorldAssetRawJson(String world, String path, String actor) throws IOException, InterruptedException {
        String w = URLEncoder.encode(world, StandardCharsets.UTF_8);
        String a = (actor == null || actor.isEmpty()) ? "java-sdk" : actor;
        return postJson("/api/v1/worlds/" + w + "/locks",
                "{\"path\":\"" + escapeJson(path) + "\",\"actor\":\"" + escapeJson(a) + "\"}");
    }

    public String obliterateWorldAssetRawJson(String world, String selector, boolean dryRun, boolean force) throws IOException, InterruptedException {
        String w = URLEncoder.encode(world, StandardCharsets.UTF_8);
        return postJson("/api/v1/worlds/" + w + "/obliterate",
                "{\"selector\":\"" + escapeJson(selector) + "\",\"dry_run\":" + dryRun + ",\"force\":" + force + "}");
    }

    public String forkPartitionCopyOnReadRawJson(String srcPartition, String dstPartition) throws IOException, InterruptedException {
        return postJson("/api/v1/worlds/partitions/fork",
                "{\"src_partition\":\"" + escapeJson(srcPartition) + "\",\"dst_partition\":\"" + escapeJson(dstPartition) + "\"}");
    }

    public String indexWorldMediaRawJson(String world, String pathPrefix, long audioWindowMs) throws IOException, InterruptedException {
        String w = URLEncoder.encode(world == null || world.isEmpty() ? "main" : world, StandardCharsets.UTF_8);
        String p = (pathPrefix == null || pathPrefix.isEmpty()) ? "/" : pathPrefix;
        long win = audioWindowMs > 0 ? audioWindowMs : 1000L;
        return postJson("/api/v1/worlds/" + w + "/media/index",
                "{\"path_prefix\":\"" + escapeJson(p) + "\",\"audio_window_ms\":" + win + ",\"ingest_morphic\":true}");
    }

    public String listWorldMediaSpansRawJson(String world) throws IOException, InterruptedException {
        String w = URLEncoder.encode(world == null || world.isEmpty() ? "main" : world, StandardCharsets.UTF_8);
        return getJson("/api/v1/worlds/" + w + "/media/spans");
    }

    public String inspectWorldBinaryHeaderRawJson(String world, String filePath) throws IOException, InterruptedException {
        String w = URLEncoder.encode(world == null || world.isEmpty() ? "main" : world, StandardCharsets.UTF_8);
        String p = URLEncoder.encode(filePath, StandardCharsets.UTF_8);
        return getJson("/api/v1/worlds/" + w + "/media/inspect?path=" + p);
    }

    public String statWorldDirectoryTreeRawJson(String world, String prefix) throws IOException, InterruptedException {
        String w = URLEncoder.encode(world == null || world.isEmpty() ? "main" : world, StandardCharsets.UTF_8);
        String pfx = URLEncoder.encode(prefix == null || prefix.isEmpty() ? "/" : prefix, StandardCharsets.UTF_8);
        return getJson("/api/v1/worlds/" + w + "/fs/stat-tree?prefix=" + pfx);
    }

    public String listWorldBinaryFormatsRawJson() throws IOException, InterruptedException {
        return getJson("/api/v1/worlds/formats");
    }

    public String semanticLotusCascadeRawJson(String table, String column, String query, double tauLow, double tauHigh, int topK) throws IOException, InterruptedException {
        String col = (column == null || column.isEmpty()) ? "body" : column;
        int k = topK <= 0 ? 16 : topK;
        String body = "{\"table\":\"" + escapeJson(table) + "\",\"column\":\"" + escapeJson(col) + "\",\"query\":\"" + escapeJson(query) + "\",\"tau_low\":" + tauLow + ",\"tau_high\":" + tauHigh + ",\"top_k\":" + k + "}";
        return postJson("/api/v1/semantic/cascade", body);
    }

    public String freeJoinRawJson(String spec, int maxRows) throws IOException, InterruptedException {
        int lim = maxRows <= 0 ? 1000 : maxRows;
        String body = "{\"spec\":\"" + escapeJson(spec) + "\",\"max_rows\":" + lim + "}";
        return postJson("/api/v1/query/free_join", body);
    }

    public String semanticPalimpzestPlanRawJson(String table, String column, String query, String policy, double minQuality, int topK) throws IOException, InterruptedException {
        String col = (column == null || column.isEmpty()) ? "body" : column;
        String pol = (policy == null || policy.isEmpty()) ? "balanced_pareto" : policy;
        int k = topK <= 0 ? 25 : topK;
        String body = "{\"table\":\"" + escapeJson(table) + "\",\"column\":\"" + escapeJson(col) + "\",\"query\":\"" + escapeJson(query) + "\",\"policy\":\"" + escapeJson(pol) + "\",\"min_quality\":" + minQuality + ",\"top_k\":" + k + "}";
        return postJson("/api/v1/semantic/plan", body);
    }

    public String oltpCombinerStatsRawJson() throws IOException, InterruptedException {
        return getJson("/api/v1/oltp/combiner-stats");
    }

    public String acornRabitqUpsertRawJson(String index, String nodesJsonArray, int exBits) throws IOException, InterruptedException {
        int eb = exBits <= 0 ? 2 : exBits;
        String body = "{\"index\":\"" + escapeJson(index) + "\",\"ex_bits\":" + eb + ",\"nodes\":" + nodesJsonArray + "}";
        return postJson("/api/v1/vector/acorn-rabitq/upsert", body);
    }

    public String acornRabitqSearchRawJson(String index, String queryJsonArray, String filter, int topK) throws IOException, InterruptedException {
        int k = topK <= 0 ? 10 : topK;
        String f = filter == null ? "null" : ("\"" + escapeJson(filter) + "\"");
        String body = "{\"index\":\"" + escapeJson(index) + "\",\"query\":" + queryJsonArray + ",\"filter\":" + f + ",\"top_k\":" + k + "}";
        return postJson("/api/v1/vector/acorn-rabitq/search", body);
    }

    public String pprIncrementalInitRawJson(String session, String nodesJsonArray, String edgesJsonArray, String seedWeightsJsonObject, double damping, int topK) throws IOException, InterruptedException {
        double d = damping <= 0.0 ? 0.85 : damping;
        int k = topK <= 0 ? 10 : topK;
        String body = "{\"session\":\"" + escapeJson(session) + "\",\"nodes\":" + nodesJsonArray + ",\"edges\":" + edgesJsonArray + ",\"seed_weights\":" + seedWeightsJsonObject + ",\"damping\":" + d + ",\"top_k\":" + k + "}";
        return postJson("/api/v1/graphrag/ppr-incremental/init", body);
    }

    public String pprIncrementalDeltaRawJson(String session, String addedEdgesJsonArray, String removedEdgesJsonArray, int topK) throws IOException, InterruptedException {
        int k = topK <= 0 ? 10 : topK;
        String added = (addedEdgesJsonArray == null || addedEdgesJsonArray.isEmpty()) ? "[]" : addedEdgesJsonArray;
        String removed = (removedEdgesJsonArray == null || removedEdgesJsonArray.isEmpty()) ? "[]" : removedEdgesJsonArray;
        String body = "{\"session\":\"" + escapeJson(session) + "\",\"added_edges\":" + added + ",\"removed_edges\":" + removed + ",\"top_k\":" + k + "}";
        return postJson("/api/v1/graphrag/ppr-incremental/delta", body);
    }

    public String regVmEvalRawJson(String expressions, String filters, String columnsJsonObject, String table) throws IOException, InterruptedException {
        String cols = (columnsJsonObject == null || columnsJsonObject.isEmpty()) ? "{}" : columnsJsonObject;
        String flt = (filters == null || filters.isEmpty()) ? "null" : ("\"" + escapeJson(filters) + "\"");
        String tbl = (table == null || table.isEmpty()) ? "null" : ("\"" + escapeJson(table) + "\"");
        String body = "{\"expressions\":\"" + escapeJson(expressions) + "\",\"filters\":" + flt + ",\"columns\":" + cols + ",\"table\":" + tbl + "}";
        return postJson("/api/v1/sql/reg-vm/eval", body);
    }

    public String dbspJoinDeltaInitRawJson(String session, String measureOp, String initialLeftJsonArray, String initialRightJsonArray, boolean verifyExact) throws IOException, InterruptedException {
        String mop = (measureOp == null || measureOp.isEmpty()) ? "product" : measureOp;
        String left = (initialLeftJsonArray == null || initialLeftJsonArray.isEmpty()) ? "[]" : initialLeftJsonArray;
        String right = (initialRightJsonArray == null || initialRightJsonArray.isEmpty()) ? "[]" : initialRightJsonArray;
        String body = "{\"session\":\"" + escapeJson(session) + "\",\"measure_op\":\"" + escapeJson(mop) + "\",\"initial_left\":" + left + ",\"initial_right\":" + right + ",\"verify_exact\":" + verifyExact + "}";
        return postJson("/api/v1/dbsp/join-delta/init", body);
    }

    public String dbspJoinDeltaApplyRawJson(String session, String deltaLeftJsonArray, String deltaRightJsonArray, boolean verifyExact) throws IOException, InterruptedException {
        String left = (deltaLeftJsonArray == null || deltaLeftJsonArray.isEmpty()) ? "[]" : deltaLeftJsonArray;
        String right = (deltaRightJsonArray == null || deltaRightJsonArray.isEmpty()) ? "[]" : deltaRightJsonArray;
        String body = "{\"session\":\"" + escapeJson(session) + "\",\"delta_left\":" + left + ",\"delta_right\":" + right + ",\"verify_exact\":" + verifyExact + "}";
        return postJson("/api/v1/dbsp/join-delta/apply", body);
    }

    public String abacusCalibrateRawJson(String session, String armsJsonArray, String observationsJsonArray, double minQuality) throws IOException, InterruptedException {
        String arms = (armsJsonArray == null || armsJsonArray.isEmpty()) ? "[]" : armsJsonArray;
        String obs = (observationsJsonArray == null || observationsJsonArray.isEmpty()) ? "[]" : observationsJsonArray;
        double mq = minQuality <= 0.0 ? 0.85 : minQuality;
        String body = "{\"session\":\"" + escapeJson(session) + "\",\"arms\":" + arms + ",\"observations\":" + obs + ",\"min_quality\":" + mq + "}";
        return postJson("/api/v1/semantic/abacus/calibrate", body);
    }

    public String dbspJoinSyncTablesRawJson(
            String session,
            String leftTable, String leftIdCol, String leftJoinCol, String leftGroupCol, String leftMeasureCol,
            String rightTable, String rightIdCol, String rightJoinCol, String rightGroupCol, String rightMeasureCol,
            String measureOp, boolean verifyExact
    ) throws IOException, InterruptedException {
        String mop = (measureOp == null || measureOp.isEmpty()) ? "product" : measureOp;
        String body = "{\"session\":\"" + escapeJson(session)
                + "\",\"left_table\":\"" + escapeJson(leftTable)
                + "\",\"left_id_col\":\"" + escapeJson(leftIdCol)
                + "\",\"left_join_col\":\"" + escapeJson(leftJoinCol)
                + "\",\"left_group_col\":\"" + escapeJson(leftGroupCol)
                + "\",\"left_measure_col\":\"" + escapeJson(leftMeasureCol)
                + "\",\"right_table\":\"" + escapeJson(rightTable)
                + "\",\"right_id_col\":\"" + escapeJson(rightIdCol)
                + "\",\"right_join_col\":\"" + escapeJson(rightJoinCol)
                + "\",\"right_group_col\":\"" + escapeJson(rightGroupCol)
                + "\",\"right_measure_col\":\"" + escapeJson(rightMeasureCol)
                + "\",\"measure_op\":\"" + escapeJson(mop)
                + "\",\"verify_exact\":" + verifyExact + "}";
        return postJson("/api/v1/dbsp/join-delta/sync-tables", body);
    }

    public String roaringUpsertRawJson(String name, String idsJsonArray, String rangesJsonArray, boolean replace) throws IOException, InterruptedException {
        String ids = (idsJsonArray == null || idsJsonArray.isEmpty()) ? "[]" : idsJsonArray;
        String ranges = (rangesJsonArray == null || rangesJsonArray.isEmpty()) ? "[]" : rangesJsonArray;
        String body = "{\"name\":\"" + escapeJson(name) + "\",\"ids\":" + ids + ",\"ranges\":" + ranges + ",\"replace\":" + replace + "}";
        return postJson("/api/v1/index/roaring/upsert", body);
    }

    public String roaringIntersectRawJson(String bitmapsJsonArray, String excludeBitmapsJsonArray, String op, int sampleLimit) throws IOException, InterruptedException {
        String bms = (bitmapsJsonArray == null || bitmapsJsonArray.isEmpty()) ? "[]" : bitmapsJsonArray;
        String ex = (excludeBitmapsJsonArray == null || excludeBitmapsJsonArray.isEmpty()) ? "[]" : excludeBitmapsJsonArray;
        String mode = (op == null || op.isEmpty()) ? "and" : op;
        int sl = sampleLimit <= 0 ? 32 : sampleLimit;
        String body = "{\"bitmaps\":" + bms + ",\"exclude_bitmaps\":" + ex + ",\"op\":\"" + escapeJson(mode) + "\",\"sample_limit\":" + sl + "}";
        return postJson("/api/v1/index/roaring/intersect", body);
    }

    public String dbspCdcWatcherStatsRawJson() throws IOException, InterruptedException {
        return getJson("/api/v1/dbsp/cdc-watchers/stats");
    }

    public String rangeFilterBuildRawJson(String name, String spec, int partitionRows, int resolutionBits) throws IOException, InterruptedException {
        int res = resolutionBits <= 0 ? 10 : resolutionBits;
        String sp = spec == null ? "" : spec;
        String body = "{\"name\":\"" + escapeJson(name) + "\",\"spec\":\"" + escapeJson(sp) + "\",\"partition_rows\":" + Math.max(0, partitionRows) + ",\"resolution_bits\":" + res + "}";
        return postJson("/api/v1/index/range-filter/build", body);
    }

    public String rangeFilterProbeRawJson(String name, long lo, long hi) throws IOException, InterruptedException {
        String body = "{\"name\":\"" + escapeJson(name) + "\",\"lo\":" + lo + ",\"hi\":" + hi + "}";
        return postJson("/api/v1/index/range-filter/probe", body);
    }

    public String binaryCasDomainSummaryRawJson() throws IOException, InterruptedException {
        return getJson("/api/v1/world/binary-cas/domain-summary");
    }

    public String fastlanesEncodeRawJson(String handle, String spec) throws IOException, InterruptedException {
        String sp = spec == null ? "" : spec;
        String body = "{\"handle\":\"" + escapeJson(handle) + "\",\"spec\":\"" + escapeJson(sp) + "\"}";
        return postJson("/api/v1/index/fastlanes/encode", body);
    }

    public String fastlanesScanRawJson(String handle, long lo, long hi) throws IOException, InterruptedException {
        String body = "{\"handle\":\"" + escapeJson(handle) + "\",\"lo\":" + lo + ",\"hi\":" + hi + "}";
        return postJson("/api/v1/index/fastlanes/scan", body);
    }

    public String dbspMultiJoinSyncRawJson(String session, String specsJsonArray, int groupTableIdx, String measureOp, boolean verifyExact) throws IOException, InterruptedException {
        String specs = (specsJsonArray == null || specsJsonArray.isEmpty()) ? "[]" : specsJsonArray;
        String mop = (measureOp == null || measureOp.isEmpty()) ? "product" : measureOp;
        String body = "{\"session\":\"" + escapeJson(session) + "\",\"specs\":" + specs + ",\"group_table_idx\":" + Math.max(0, groupTableIdx) + ",\"measure_op\":\"" + escapeJson(mop) + "\",\"verify_exact\":" + verifyExact + "}";
        return postJson("/api/v1/dbsp/multi-join/sync", body);
    }

    public String pgmBuildRawJson(String name, int epsilon, String keysJsonArray) throws IOException, InterruptedException {
        String keys = (keysJsonArray == null || keysJsonArray.isEmpty()) ? "[]" : keysJsonArray;
        int eps = Math.max(1, epsilon);
        String body = "{\"name\":\"" + escapeJson(name) + "\",\"epsilon\":" + eps + ",\"keys\":" + keys + "}";
        return postJson("/api/v1/index/pgm/build", body);
    }

    public String pgmQueryRawJson(String name, long lo, long hi) throws IOException, InterruptedException {
        String body = "{\"name\":\"" + escapeJson(name) + "\",\"lo\":" + lo + ",\"hi\":" + hi + "}";
        return postJson("/api/v1/index/pgm/query", body);
    }

    public String dbspMultiJoinCheckpointRawJson(String session) throws IOException, InterruptedException {
        String body = "{\"session\":\"" + escapeJson(session) + "\"}";
        return postJson("/api/v1/dbsp/multi-join/checkpoint", body);
    }

    public String dbspMultiJoinRestoreRawJson(String session) throws IOException, InterruptedException {
        String body = "{\"session\":\"" + escapeJson(session) + "\"}";
        return postJson("/api/v1/dbsp/multi-join/restore", body);
    }

    public String dynamicPgmMutateRawJson(String name, String op, int epsilon, String pairsJsonArray, String keysJsonArray) throws IOException, InterruptedException {
        String mode = (op == null || op.isEmpty()) ? "upsert" : op;
        int eps = epsilon > 0 ? epsilon : 32;
        String pairs = (pairsJsonArray == null || pairsJsonArray.isEmpty()) ? "[]" : pairsJsonArray;
        String keys = (keysJsonArray == null || keysJsonArray.isEmpty()) ? "[]" : keysJsonArray;
        String body = "{\"name\":\"" + escapeJson(name) + "\",\"op\":\"" + escapeJson(mode) + "\",\"epsilon\":" + eps + ",\"pairs\":" + pairs + ",\"keys\":" + keys + "}";
        return postJson("/api/v1/index/dynamic-pgm/mutate", body);
    }

    public String dynamicPgmQueryRawJson(String name, long lo, long hi) throws IOException, InterruptedException {
        String body = "{\"name\":\"" + escapeJson(name) + "\",\"lo\":" + lo + ",\"hi\":" + hi + "}";
        return postJson("/api/v1/index/dynamic-pgm/query", body);
    }

    public String dbspMultiJoinDeltaCheckpointRawJson(String session, String action, int maxDeltaFrames, boolean forceCompact) throws IOException, InterruptedException {
        String act = (action == null || action.isEmpty()) ? "append" : action;
        int mdf = maxDeltaFrames > 0 ? maxDeltaFrames : 16;
        String body = "{\"session\":\"" + escapeJson(session) + "\",\"action\":\"" + escapeJson(act) + "\",\"max_delta_frames\":" + mdf + ",\"force_compact\":" + forceCompact + "}";
        return postJson("/api/v1/dbsp/multi-join/delta-checkpoint", body);
    }

    public String multidimPgmBuildRawJson(String name, int epsilon, String pointsJson) throws IOException, InterruptedException {
        int eps = epsilon > 0 ? epsilon : 64;
        String pts = (pointsJson == null || pointsJson.isEmpty()) ? "[]" : pointsJson;
        String body = "{\"name\":\"" + escapeJson(name) + "\",\"epsilon\":" + eps + ",\"points\":" + pts + "}";
        return postJson("/api/v1/index/multidim-pgm/build", body);
    }

    public String multidimPgmQueryRawJson(String name, long xLo, long xHi, long yLo, long yHi, long zLo, long zHi) throws IOException, InterruptedException {
        String body = "{\"name\":\"" + escapeJson(name) + "\",\"x_lo\":" + xLo + ",\"x_hi\":" + xHi + ",\"y_lo\":" + yLo + ",\"y_hi\":" + yHi + ",\"z_lo\":" + zLo + ",\"z_hi\":" + zHi + "}";
        return postJson("/api/v1/index/multidim-pgm/query", body);
    }

    public String fastlanesCascadeScanRawJson(String handle, String action, String valuesJson, long lo, long hi) throws IOException, InterruptedException {
        String act = (action == null || action.isEmpty()) ? "encode_and_scan" : action;
        String vals = (valuesJson == null || valuesJson.isEmpty()) ? "[]" : valuesJson;
        String body = "{\"handle\":\"" + escapeJson(handle) + "\",\"action\":\"" + escapeJson(act) + "\",\"values\":" + vals + ",\"lo\":" + lo + ",\"hi\":" + hi + "}";
        return postJson("/api/v1/index/fastlanes-cascade/scan", body);
    }

    public String inspectProtobufOpenvdbEbpfSpansRawJson(String world, String path, int maxSpans) throws IOException, InterruptedException {
        String w = (world == null || world.isEmpty()) ? "main" : world;
        int ms = maxSpans > 0 ? maxSpans : 64;
        String body = "{\"world\":\"" + escapeJson(w) + "\",\"path\":\"" + escapeJson(path) + "\",\"max_spans\":" + ms + "}";
        return postJson("/api/v1/worlds/media/inspect-protobuf-openvdb-ebpf", body);
    }

    public String floodBuildRawJson(String name, int gridBins0, int gridBins1, int epsilon, String pointsJson) throws IOException, InterruptedException {
        int b0 = gridBins0 > 0 ? gridBins0 : 16;
        int b1 = gridBins1 > 0 ? gridBins1 : 16;
        int eps = epsilon > 0 ? epsilon : 32;
        String pts = (pointsJson == null || pointsJson.isEmpty()) ? "[]" : pointsJson;
        String body = "{\"name\":\"" + escapeJson(name) + "\",\"grid_bins_0\":" + b0 + ",\"grid_bins_1\":" + b1 + ",\"epsilon\":" + eps + ",\"points\":" + pts + "}";
        return postJson("/api/v1/index/flood/build", body);
    }

    public String floodQueryRawJson(String name, long xLo, long xHi, long yLo, long yHi, long zLo, long zHi) throws IOException, InterruptedException {
        String body = "{\"name\":\"" + escapeJson(name) + "\",\"x_lo\":" + xLo + ",\"x_hi\":" + xHi + ",\"y_lo\":" + yLo + ",\"y_hi\":" + yHi + ",\"z_lo\":" + zLo + ",\"z_hi\":" + zHi + "}";
        return postJson("/api/v1/index/flood/query", body);
    }

    public String jcolV3ScanRawJson(String handle, String action, String valuesJson, int segRows, long lo, long hi) throws IOException, InterruptedException {
        String act = (action == null || action.isEmpty()) ? "encode_and_scan" : action;
        String vals = (valuesJson == null || valuesJson.isEmpty()) ? "[]" : valuesJson;
        int sr = segRows > 0 ? segRows : 16384;
        String body = "{\"handle\":\"" + escapeJson(handle) + "\",\"action\":\"" + escapeJson(act) + "\",\"values\":" + vals + ",\"seg_rows\":" + sr + ",\"lo\":" + lo + ",\"hi\":" + hi + "}";
        return postJson("/api/v1/index/jcol-v3/scan", body);
    }

    public String inspectQuantumCadProteomicsSpansRawJson(String world, String path, int maxSpans) throws IOException, InterruptedException {
        String w = (world == null || world.isEmpty()) ? "main" : world;
        int ms = maxSpans > 0 ? maxSpans : 64;
        String body = "{\"world\":\"" + escapeJson(w) + "\",\"path\":\"" + escapeJson(path) + "\",\"max_spans\":" + ms + "}";
        return postJson("/api/v1/worlds/media/inspect-quantum-cad-proteomics", body);
    }

    private static String escapeJson(String s) {
        if (s == null) return "";
        return s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n").replace("\r", "\\r");
    }

    private String getJson(String path) throws IOException, InterruptedException {
        HttpRequest.Builder b = HttpRequest.newBuilder()
                .uri(URI.create(this.baseUrl + path))
                .timeout(Duration.ofSeconds(60))
                .header("Accept", "application/json")
                .GET();
        if (this.bearerToken != null && !this.bearerToken.isEmpty()) {
            b.header("Authorization", "Bearer " + this.bearerToken);
        }
        HttpResponse<String> resp = this.http.send(b.build(), HttpResponse.BodyHandlers.ofString());
        if (resp.statusCode() >= 400) {
            throw new IOException("JouleDB HTTP " + resp.statusCode() + ": " + resp.body());
        }
        return resp.body();
    }

    private String postJson(String path, String jsonBody) throws IOException, InterruptedException {
        HttpRequest.Builder b = HttpRequest.newBuilder()
                .uri(URI.create(this.baseUrl + path))
                .timeout(Duration.ofSeconds(60))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(jsonBody));
        if (this.bearerToken != null && !this.bearerToken.isEmpty()) {
            b.header("Authorization", "Bearer " + this.bearerToken);
        }
        HttpResponse<String> resp = this.http.send(b.build(), HttpResponse.BodyHandlers.ofString());
        if (resp.statusCode() >= 400) {
            throw new IOException("JouleDB HTTP " + resp.statusCode() + ": " + resp.body());
        }
        return resp.body();
    }
}
