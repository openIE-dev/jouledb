using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;

namespace OpenIE.JouleDB;

/// <summary>
/// Official async .NET client for JouleDB v0.30.0.
/// </summary>
public sealed class JouleDbClient : IDisposable
{
    public const string SdkVersion = "0.30.0";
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
