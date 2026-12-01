package dev.openie.jouledb;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;

/**
 * Official zero-dependency Java 17+ SDK for JouleDB v0.30.0.
 */
public final class JouleDbClient {
    public static final String VERSION = "0.30.0";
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
