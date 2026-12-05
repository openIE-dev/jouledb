using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;

namespace OpenIE.JouleDB;

/// <summary>
/// Official async .NET client for JouleDB v0.44.0.
/// </summary>
public sealed class JouleDbClient : IDisposable
{
    public const string SdkVersion = "0.44.0";
    private readonly HttpClient _http;
    private readonly bool _ownsClient;

    public JouleDbClient(string baseUrl = "http://127.0.0.1:8080", string? bearerToken = null, HttpClient? httpClient = null)
    {
        _ownsClient = httpClient is null;
        _http = httpClient ?? new HttpClient();
        _http.BaseAddress = new Uri(baseUrl.TrimEnd('/') + "/");
        if (!string.IsNullOrWhiteSpace(bearerToken))
        {
            _http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", bearerToken);
        }
    }

    public async Task<JsonDocument> QueryAsync(string sql, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/query", new { sql }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> MigrateCertifyAsync(CancellationToken ct = default)
        => await PostJsonAsync("api/v1/migrate/certify", new { }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> TrustAuditAsync(CancellationToken ct = default)
        => await PostJsonAsync("api/v1/trust/compliance_audit", new { }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> PowerhouseSuiteAsync(CancellationToken ct = default)
        => await PostJsonAsync("api/v1/bench/v1_powerhouse", new { }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> ForkWorldAsync(string name, string parent = "main", CancellationToken ct = default)
        => await PostJsonAsync("api/v1/worlds/fork", new { name, parent }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> ListWorldTournamentsAsync(CancellationToken ct = default)
        => await GetJsonAsync("api/v1/worlds/tournaments", ct).ConfigureAwait(false);

    public async Task<JsonDocument> IngestScholarSeamAsync(string seam, object? payload = null, string? rawText = null, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/scholar/ingest", new { seam, payload, raw_text = rawText }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> DistinguishScholarAsync(string queryText, int limit = 8, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/scholar/distinguish", new { query_text = queryText, limit }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> VerifyDistinctionReceiptAsync(string coseSign1Hex, string? verifyingKeyHex = null, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/scholar/verify", new { cose_sign1_hex = coseSign1Hex, verifying_key_hex = verifyingKeyHex }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> ScholarConformanceAsync(CancellationToken ct = default)
        => await GetJsonAsync("api/v1/scholar/conformance", ct).ConfigureAwait(false);

    public async Task<JsonDocument> ListDistinctionReceiptsAsync(CancellationToken ct = default)
        => await GetJsonAsync("api/v1/scholar/receipts", ct).ConfigureAwait(false);

    public async Task<JsonDocument> ListMorphicBasinsAsync(CancellationToken ct = default)
        => await GetJsonAsync("api/v1/scholar/basins", ct).ConfigureAwait(false);

    public async Task<JsonDocument> IngestScholarTvSeamAsync(object payload, string? world = null, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/scholar/ingest", new { seam = "openie_tv", world, payload }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> CheckpointScholarAsync(CancellationToken ct = default)
        => await PostJsonAsync("api/v1/scholar/checkpoint", new { }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> ScholarStatusAsync(CancellationToken ct = default)
        => await GetJsonAsync("api/v1/scholar/status", ct).ConfigureAwait(false);

    public async Task<JsonDocument> PutWorldChunkedBlobAsync(string world, string path, string? contentBase64 = null, string? contentUtf8 = null, ulong? logicalSize = null, string strategy = "fastcdc", CancellationToken ct = default)
        => await PostJsonAsync($"api/v1/worlds/{Uri.EscapeDataString(world)}/blobs", new { path, content_base64 = contentBase64, content_utf8 = contentUtf8, logical_size = logicalSize, strategy }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> ReadWorldBlobRangeAsync(string world, string path, ulong offset = 0, int len = 4096, CancellationToken ct = default)
        => await GetJsonAsync($"api/v1/worlds/{Uri.EscapeDataString(world)}/blobs/range?path={Uri.EscapeDataString(path)}&offset={offset}&len={len}", ct).ConfigureAwait(false);

    public async Task<JsonDocument> LockWorldAssetAsync(string world, string path, string actor = "dotnet-sdk", CancellationToken ct = default)
        => await PostJsonAsync($"api/v1/worlds/{Uri.EscapeDataString(world)}/locks", new { path, actor }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> ObliterateWorldAssetAsync(string world, string selector, bool dryRun = false, bool force = false, CancellationToken ct = default)
        => await PostJsonAsync($"api/v1/worlds/{Uri.EscapeDataString(world)}/obliterate", new { selector, dry_run = dryRun, force }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> ForkPartitionCopyOnReadAsync(string srcPartition, string dstPartition, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/worlds/partitions/fork", new { src_partition = srcPartition, dst_partition = dstPartition }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> IndexWorldMediaAsync(string world = "main", string pathPrefix = "/", ulong audioWindowMs = 1000, CancellationToken ct = default)
        => await PostJsonAsync($"api/v1/worlds/{Uri.EscapeDataString(world)}/media/index", new { path_prefix = pathPrefix, audio_window_ms = audioWindowMs, ingest_morphic = true }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> ListWorldMediaSpansAsync(string world = "main", CancellationToken ct = default)
        => await GetJsonAsync($"api/v1/worlds/{Uri.EscapeDataString(world)}/media/spans", ct).ConfigureAwait(false);

    public async Task<JsonDocument> InspectWorldBinaryHeaderAsync(string path, string world = "main", CancellationToken ct = default)
        => await GetJsonAsync($"api/v1/worlds/{Uri.EscapeDataString(world)}/media/inspect?path={Uri.EscapeDataString(path)}", ct).ConfigureAwait(false);

    public async Task<JsonDocument> StatWorldDirectoryTreeAsync(string world = "main", string prefix = "/", CancellationToken ct = default)
        => await GetJsonAsync($"api/v1/worlds/{Uri.EscapeDataString(world)}/fs/stat-tree?prefix={Uri.EscapeDataString(prefix)}", ct).ConfigureAwait(false);

    public async Task<JsonDocument> ListWorldBinaryFormatsAsync(CancellationToken ct = default)
        => await GetJsonAsync("api/v1/worlds/formats", ct).ConfigureAwait(false);

    public async Task<JsonDocument> SemanticLotusCascadeAsync(string table, string column, string query, double tauLow = 0.18, double tauHigh = 0.68, int topK = 16, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/semantic/cascade", new { table, column, query, tau_low = tauLow, tau_high = tauHigh, top_k = topK }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> FreeJoinAsync(string spec, int maxRows = 1000, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/query/free_join", new { spec, max_rows = maxRows }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> SemanticPalimpzestPlanAsync(string table, string column, string query, string policy = "balanced_pareto", double minQuality = 0.90, int topK = 25, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/semantic/plan", new { table, column, query, policy, min_quality = minQuality, top_k = topK }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> OltpCombinerStatsAsync(CancellationToken ct = default)
        => await GetJsonAsync("api/v1/oltp/combiner-stats", ct).ConfigureAwait(false);

    public async Task<JsonDocument> AcornRabitqUpsertAsync(string index, object nodes, int exBits = 2, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/vector/acorn-rabitq/upsert", new { index, ex_bits = exBits, nodes }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> AcornRabitqSearchAsync(string index, float[] query, string? filter = null, int topK = 10, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/vector/acorn-rabitq/search", new { index, query, filter, top_k = topK }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> PprIncrementalInitAsync(string session, ulong[] nodes, ulong[][] edges, Dictionary<string, double> seedWeights, double damping = 0.85, int topK = 10, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/graphrag/ppr-incremental/init", new { session, nodes, edges, seed_weights = seedWeights, damping, top_k = topK }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> PprIncrementalDeltaAsync(string session, ulong[][]? addedEdges = null, ulong[][]? removedEdges = null, int topK = 10, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/graphrag/ppr-incremental/delta", new { session, added_edges = addedEdges ?? Array.Empty<ulong[]>(), removed_edges = removedEdges ?? Array.Empty<ulong[]>(), top_k = topK }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> RegVmEvalAsync(string expressions, Dictionary<string, double[]>? columns = null, string? filters = null, string? table = null, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/sql/reg-vm/eval", new { expressions, filters, columns = columns ?? new Dictionary<string, double[]>(), table }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> DbspJoinDeltaInitAsync(string session, object? initialLeft = null, object? initialRight = null, string measureOp = "product", bool verifyExact = true, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/dbsp/join-delta/init", new { session, measure_op = measureOp, initial_left = initialLeft ?? Array.Empty<object>(), initial_right = initialRight ?? Array.Empty<object>(), verify_exact = verifyExact }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> DbspJoinDeltaApplyAsync(string session, object? deltaLeft = null, object? deltaRight = null, bool verifyExact = true, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/dbsp/join-delta/apply", new { session, delta_left = deltaLeft ?? Array.Empty<object>(), delta_right = deltaRight ?? Array.Empty<object>(), verify_exact = verifyExact }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> AbacusCalibrateAsync(string session, object? arms = null, object? observations = null, double minQuality = 0.85, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/semantic/abacus/calibrate", new { session, arms = arms ?? Array.Empty<object>(), observations = observations ?? Array.Empty<object>(), min_quality = minQuality }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> DbspJoinSyncTablesAsync(string session, string leftTable, string leftIdCol, string leftJoinCol, string leftGroupCol, string leftMeasureCol, string rightTable, string rightIdCol, string rightJoinCol, string rightGroupCol, string rightMeasureCol, string measureOp = "product", bool verifyExact = true, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/dbsp/join-delta/sync-tables", new { session, left_table = leftTable, left_id_col = leftIdCol, left_join_col = leftJoinCol, left_group_col = leftGroupCol, left_measure_col = leftMeasureCol, right_table = rightTable, right_id_col = rightIdCol, right_join_col = rightJoinCol, right_group_col = rightGroupCol, right_measure_col = rightMeasureCol, measure_op = measureOp, verify_exact = verifyExact }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> RoaringUpsertAsync(string name, uint[]? ids = null, uint[][]? ranges = null, bool replace = false, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/index/roaring/upsert", new { name, ids = ids ?? Array.Empty<uint>(), ranges = ranges ?? Array.Empty<uint[]>(), replace }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> RoaringIntersectAsync(string[] bitmaps, string[]? excludeBitmaps = null, string op = "and", int sampleLimit = 32, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/index/roaring/intersect", new { bitmaps, exclude_bitmaps = excludeBitmaps ?? Array.Empty<string>(), op, sample_limit = sampleLimit }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> DbspCdcWatcherStatsAsync(CancellationToken ct = default)
        => await GetJsonAsync("api/v1/dbsp/cdc-watchers/stats", ct).ConfigureAwait(false);

    public async Task<JsonDocument> RangeFilterBuildAsync(string name, long[]? keys = null, string? spec = null, int partitionRows = 0, int resolutionBits = 10, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/index/range-filter/build", new { name, keys = keys ?? Array.Empty<long>(), spec, partition_rows = partitionRows, resolution_bits = resolutionBits }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> RangeFilterProbeAsync(string name, long lo, long hi, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/index/range-filter/probe", new { name, lo, hi }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> BinaryCasDomainSummaryAsync(CancellationToken ct = default)
        => await GetJsonAsync("api/v1/world/binary-cas/domain-summary", ct).ConfigureAwait(false);

    public async Task<JsonDocument> FastLanesEncodeAsync(string handle, long[]? values = null, string? spec = null, string? table = null, string? column = null, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/index/fastlanes/encode", new { handle, values = values ?? Array.Empty<long>(), spec, table, column }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> FastLanesScanAsync(string handle, long lo, long hi, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/index/fastlanes/scan", new { handle, lo, hi }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> DbspMultiJoinSyncAsync(string session, object specs, int groupTableIdx = 0, string measureOp = "product", bool verifyExact = true, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/dbsp/multi-join/sync", new { session, specs, group_table_idx = groupTableIdx, measure_op = measureOp, verify_exact = verifyExact }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> PgmBuildAsync(string name, int epsilon = 64, long[]? keys = null, string? table = null, string? column = null, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/index/pgm/build", new { name, epsilon, keys = keys ?? Array.Empty<long>(), table, column }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> PgmQueryAsync(string name, long lo, long hi, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/index/pgm/query", new { name, lo, hi }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> DbspMultiJoinCheckpointAsync(string session, string? path = null, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/dbsp/multi-join/checkpoint", new { session, path }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> DbspMultiJoinRestoreAsync(string session, string? path = null, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/dbsp/multi-join/restore", new { session, path }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> DynamicPgmMutateAsync(string name, string op = "upsert", int epsilon = 32, object? pairs = null, long[]? keys = null, string? table = null, string? keyColumn = null, string? valueColumn = null, string? sessionId = null, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/index/dynamic-pgm/mutate", new { name, op, epsilon, pairs = pairs ?? Array.Empty<object>(), keys = keys ?? Array.Empty<long>(), table, key_column = keyColumn, value_column = valueColumn, session_id = sessionId }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> DynamicPgmQueryAsync(string name, long lo, long hi, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/index/dynamic-pgm/query", new { name, lo, hi }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> DbspMultiJoinDeltaCheckpointAsync(string session, string action = "append", string? basePath = null, string? deltaPath = null, int maxDeltaFrames = 16, bool forceCompact = false, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/dbsp/multi-join/delta-checkpoint", new { session, action, base_path = basePath, delta_path = deltaPath, max_delta_frames = maxDeltaFrames, force_compact = forceCompact }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> MultiDimPgmBuildAsync(string name, int epsilon = 64, object? points = null, string? table = null, string? xColumn = null, string? yColumn = null, string? zColumn = null, string? valueColumn = null, string? sessionId = null, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/index/multidim-pgm/build", new { name, epsilon, points = points ?? Array.Empty<object>(), table, x_column = xColumn, y_column = yColumn, z_column = zColumn, value_column = valueColumn, session_id = sessionId }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> MultiDimPgmQueryAsync(string name, long xLo, long xHi, long yLo, long yHi, long zLo, long zHi, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/index/multidim-pgm/query", new { name, x_lo = xLo, x_hi = xHi, y_lo = yLo, y_hi = yHi, z_lo = zLo, z_hi = zHi }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> FastLanesCascadeScanAsync(string handle, string action = "encode_and_scan", long[]? values = null, string? table = null, string? column = null, long lo = 0, long hi = 0, string? sessionId = null, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/index/fastlanes-cascade/scan", new { handle, action, values = values ?? Array.Empty<long>(), table, column, lo, hi, session_id = sessionId }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> InspectProtobufOpenvdbEbpfSpansAsync(string path, string world = "main", int maxSpans = 64, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/worlds/media/inspect-protobuf-openvdb-ebpf", new { world, path, max_spans = maxSpans }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> FloodBuildAsync(string name, int gridBins0 = 16, int gridBins1 = 16, int? sortAxis = null, int epsilon = 32, object? points = null, string? table = null, string? xColumn = null, string? yColumn = null, string? zColumn = null, string? valueColumn = null, string? sessionId = null, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/index/flood/build", new { name, grid_bins_0 = gridBins0, grid_bins_1 = gridBins1, sort_axis = sortAxis, epsilon, points = points ?? Array.Empty<object>(), table, x_column = xColumn, y_column = yColumn, z_column = zColumn, value_column = valueColumn, session_id = sessionId }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> FloodQueryAsync(string name, long xLo, long xHi, long yLo, long yHi, long zLo, long zHi, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/index/flood/query", new { name, x_lo = xLo, x_hi = xHi, y_lo = yLo, y_hi = yHi, z_lo = zLo, z_hi = zHi }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> JcolV3ScanAsync(string handle, string action = "encode_and_scan", long[]? values = null, string? table = null, string? column = null, int segRows = 16384, long lo = 0, long hi = 0, string? sessionId = null, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/index/jcol-v3/scan", new { handle, action, values = values ?? Array.Empty<long>(), table, column, seg_rows = segRows, lo, hi, session_id = sessionId }, ct).ConfigureAwait(false);

    public async Task<JsonDocument> InspectQuantumCadProteomicsSpansAsync(string path, string world = "main", int maxSpans = 64, CancellationToken ct = default)
        => await PostJsonAsync("api/v1/worlds/media/inspect-quantum-cad-proteomics", new { world, path, max_spans = maxSpans }, ct).ConfigureAwait(false);

    private async Task<JsonDocument> GetJsonAsync(string relativePath, CancellationToken ct)
    {
        using var resp = await _http.GetAsync(relativePath, ct).ConfigureAwait(false);
        resp.EnsureSuccessStatusCode();
        var stream = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        return await JsonDocument.ParseAsync(stream, cancellationToken: ct).ConfigureAwait(false);
    }

    private async Task<JsonDocument> PostJsonAsync<T>(string relativePath, T payload, CancellationToken ct)
    {
        var json = JsonSerializer.Serialize(payload);
        using var content = new StringContent(json, Encoding.UTF8, "application/json");
        using var resp = await _http.PostAsync(relativePath, content, ct).ConfigureAwait(false);
        resp.EnsureSuccessStatusCode();
        var stream = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        return await JsonDocument.ParseAsync(stream, cancellationToken: ct).ConfigureAwait(false);
    }

    public void Dispose()
    {
        if (_ownsClient)
        {
            _http.Dispose();
        }
    }
}
