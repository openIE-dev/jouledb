/*
 * jouledb_universal.h — Official Single-Header C99 / C++20 SDK for JouleDB v0.44.0
 * Dual-licensed under Apache-2.0 OR MIT. Zero external dependencies.
 */
#ifndef JOULEDB_UNIVERSAL_H
#define JOULEDB_UNIVERSAL_H

#include <stddef.h>
#include <stdio.h>
#include <string.h>

#ifdef _WIN32
  #include <winsock2.h>
  #include <ws2tcpip.h>
#else
  #include <arpa/inet.h>
  #include <netinet/in.h>
  #include <sys/socket.h>
  #include <unistd.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define JOULEDB_SDK_VERSION "0.44.0"

/* Sends an HTTP/1.1 POST JSON request to 127.0.0.1:`port` and writes response body into `out_buf`. */
static inline int jouledb_http_post_local(
    unsigned short port,
    const char *path,
    const char *json_body,
    char *out_buf,
    size_t out_cap
) {
    if (!path || !json_body || !out_buf || out_cap < 16) {
        return -1;
    }
    out_buf[0] = '\0';
#ifdef _WIN32
    SOCKET fd = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (fd == INVALID_SOCKET) return -2;
#else
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -2;
#endif
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(0x7f000001u); /* 127.0.0.1 */

    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
#ifdef _WIN32
        closesocket(fd);
#else
        close(fd);
#endif
        return -3;
    }

    char req_hdr[1024];
    size_t body_len = strlen(json_body);
    int hdr_len = snprintf(
        req_hdr,
        sizeof(req_hdr),
        "POST %s HTTP/1.1\r\nHost: 127.0.0.1:%u\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: %zu\r\n\r\n",
        path,
        (unsigned int)port,
        body_len
    );
    if (hdr_len <= 0 || (size_t)hdr_len >= sizeof(req_hdr)) {
#ifdef _WIN32
        closesocket(fd);
#else
        close(fd);
#endif
        return -4;
    }

    (void)send(fd, req_hdr, (size_t)hdr_len, 0);
    if (body_len > 0) {
        (void)send(fd, json_body, body_len, 0);
    }

    size_t used = 0;
    while (used + 1 < out_cap) {
        int n = (int)recv(fd, out_buf + used, out_cap - 1 - used, 0);
        if (n <= 0) break;
        used += (size_t)n;
    }
    out_buf[used] = '\0';
#ifdef _WIN32
    closesocket(fd);
#else
    close(fd);
#endif
    const char *sep = strstr(out_buf, "\r\n\r\n");
    if (sep) {
        size_t body_off = (size_t)(sep + 4 - out_buf);
        memmove(out_buf, out_buf + body_off, used - body_off + 1);
    }
    return 0;
}

/* Sends an HTTP/1.1 GET request to 127.0.0.1:`port` and writes response body into `out_buf`. */
static inline int jouledb_http_get_local(
    unsigned short port,
    const char *path,
    char *out_buf,
    size_t out_cap
) {
    if (!path || !out_buf || out_cap < 16) {
        return -1;
    }
    out_buf[0] = '\0';
#ifdef _WIN32
    SOCKET fd = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (fd == INVALID_SOCKET) return -2;
#else
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -2;
#endif
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(0x7f000001u);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
#ifdef _WIN32
        closesocket(fd);
#else
        close(fd);
#endif
        return -3;
    }
    char req_hdr[512];
    int hdr_len = snprintf(
        req_hdr,
        sizeof(req_hdr),
        "GET %s HTTP/1.1\r\nHost: 127.0.0.1:%u\r\nAccept: application/json\r\nConnection: close\r\n\r\n",
        path,
        (unsigned int)port
    );
    if (hdr_len <= 0 || (size_t)hdr_len >= sizeof(req_hdr)) {
#ifdef _WIN32
        closesocket(fd);
#else
        close(fd);
#endif
        return -4;
    }
    (void)send(fd, req_hdr, (size_t)hdr_len, 0);
    size_t used = 0;
    while (used + 1 < out_cap) {
        int n = (int)recv(fd, out_buf + used, out_cap - 1 - used, 0);
        if (n <= 0) break;
        used += (size_t)n;
    }
    out_buf[used] = '\0';
#ifdef _WIN32
    closesocket(fd);
#else
    close(fd);
#endif
    const char *sep = strstr(out_buf, "\r\n\r\n");
    if (sep) {
        size_t body_off = (size_t)(sep + 4 - out_buf);
        memmove(out_buf, out_buf + body_off, used - body_off + 1);
    }
    return 0;
}

/* Verifies an RFC 9052 COSE_Sign1 (scholar-jouledb-ppd/1) hex receipt against 127.0.0.1:`port`. */
static inline int jouledb_scholar_verify_cose_local(
    unsigned short port,
    const char *cose_sign1_hex,
    char *out_buf,
    size_t out_cap
) {
    if (!cose_sign1_hex) return -1;
    char body[4096];
    int n = snprintf(body, sizeof(body), "{\"cose_sign1_hex\":\"%s\"}", cose_sign1_hex);
    if (n <= 0 || (size_t)n >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/scholar/verify", body, out_buf, out_cap);
}

/* Fetches the cross-repo scholar-jouledb-ppd/1 golden conformance vector from 127.0.0.1:`port`. */
static inline int jouledb_scholar_conformance_local(
    unsigned short port,
    char *out_buf,
    size_t out_cap
) {
    return jouledb_http_get_local(port, "/api/v1/scholar/conformance", out_buf, out_cap);
}

/* Fetches durable JMS1 snapshot status, mitotic sub-basin counts, and morphic_state_root_hex from 127.0.0.1:`port`. */
static inline int jouledb_scholar_status_local(
    unsigned short port,
    char *out_buf,
    size_t out_cap
) {
    return jouledb_http_get_local(port, "/api/v1/scholar/status", out_buf, out_cap);
}

/* Atomically checkpoints DeformableAttractorStore into a BLAKE3-verified JMS1 NVMe snapshot on 127.0.0.1:`port`. */
static inline int jouledb_scholar_checkpoint_local(
    unsigned short port,
    char *out_buf,
    size_t out_cap
) {
    return jouledb_http_post_local(port, "/api/v1/scholar/checkpoint", "{}", out_buf, out_cap);
}

/* Acquires a causal SuccessorLock (LEP 2026-06-19) on an unmergeable binary asset in `world` on 127.0.0.1:`port`. */
static inline int jouledb_world_lock_asset_local(
    unsigned short port,
    const char *world,
    const char *asset_path,
    const char *actor,
    char *out_buf,
    size_t out_cap
) {
    if (!world || !asset_path) return -1;
    char route[256];
    char body[1024];
    int rn = snprintf(route, sizeof(route), "/api/v1/worlds/%s/locks", world);
    int bn = snprintf(body, sizeof(body), "{\"path\":\"%s\",\"actor\":\"%s\"}", asset_path, actor ? actor : "c99-sdk");
    if (rn <= 0 || (size_t)rn >= sizeof(route) || bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, route, body, out_buf, out_cap);
}

/* Executes an O(1) snapshot-isolated Copy-on-Read 16-byte multi-tenant Partition fork on 127.0.0.1:`port`. */
static inline int jouledb_world_partition_fork_local(
    unsigned short port,
    const char *src_partition,
    const char *dst_partition,
    char *out_buf,
    size_t out_cap
) {
    if (!src_partition || !dst_partition) return -1;
    char body[512];
    int bn = snprintf(body, sizeof(body), "{\"src_partition\":\"%s\",\"dst_partition\":\"%s\"}", src_partition, dst_partition);
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/worlds/partitions/fork", body, out_buf, out_cap);
}

/* Zero-tag indexes binary WAV/PCM, PPM/BMP/PNG, GLB/OBJ 3D meshes, and .safetensors in `world` on 127.0.0.1:`port`. */
static inline int jouledb_world_index_media_local(
    unsigned short port,
    const char *world,
    const char *path_prefix,
    char *out_buf,
    size_t out_cap
) {
    if (!world) world = "main";
    if (!path_prefix) path_prefix = "/";
    char route[256];
    char body[512];
    int rn = snprintf(route, sizeof(route), "/api/v1/worlds/%s/media/index", world);
    int bn = snprintf(body, sizeof(body), "{\"path_prefix\":\"%s\",\"ingest_morphic\":true}", path_prefix);
    if (rn <= 0 || (size_t)rn >= sizeof(route) || bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, route, body, out_buf, out_cap);
}

/* Zero-ETL sparse binary header/span inspection on `file_path` in `world` on 127.0.0.1:`port`. */
static inline int jouledb_world_inspect_binary_header_local(
    unsigned short port,
    const char *world,
    const char *file_path,
    char *out_buf,
    size_t out_cap
) {
    if (!file_path) return -1;
    if (!world) world = "main";
    char route[512];
    int rn = snprintf(route, sizeof(route), "/api/v1/worlds/%s/media/inspect?path=%s", world, file_path);
    if (rn <= 0 || (size_t)rn >= sizeof(route)) return -4;
    return jouledb_http_get_local(port, route, out_buf, out_cap);
}

/* O(log N + K) FlatDirIndex prefix subtree summary in `world` on 127.0.0.1:`port`. */
static inline int jouledb_world_stat_dir_tree_local(
    unsigned short port,
    const char *world,
    const char *prefix,
    char *out_buf,
    size_t out_cap
) {
    if (!world) world = "main";
    if (!prefix) prefix = "/";
    char route[512];
    int rn = snprintf(route, sizeof(route), "/api/v1/worlds/%s/fs/stat-tree?prefix=%s", world, prefix);
    if (rn <= 0 || (size_t)rn >= sizeof(route)) return -4;
    return jouledb_http_get_local(port, route, out_buf, out_cap);
}

/* Lists all 51 zero-tag binary software formats natively indexed by BinaryMediaCAS on 127.0.0.1:`port`. */
static inline int jouledb_world_list_binary_formats_local(
    unsigned short port,
    char *out_buf,
    size_t out_cap
) {
    return jouledb_http_get_local(port, "/api/v1/worlds/formats", out_buf, out_cap);
}

/* Snapshots Hendler et al. (SPAA 2010) Flat-Combining OLTP commit-wave telemetry on 127.0.0.1:`port`. */
static inline int jouledb_oltp_combiner_stats_local(
    unsigned short port,
    char *out_buf,
    size_t out_cap
) {
    return jouledb_http_get_local(port, "/api/v1/oltp/combiner-stats", out_buf, out_cap);
}

/* Executes SIGMOD 2023 Free Join with COLT Lazy Tries on 127.0.0.1:`port`. */
static inline int jouledb_free_join_local(
    unsigned short port,
    const char *spec,
    unsigned int max_rows,
    char *out_buf,
    size_t out_cap
) {
    if (!spec) return -1;
    if (max_rows == 0) max_rows = 1000;
    char body[1024];
    int bn = snprintf(body, sizeof(body), "{\"spec\":\"%s\",\"max_rows\":%u}", spec, max_rows);
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/query/free_join", body, out_buf, out_cap);
}

/* Executes VLDB 2025 LOTUS two-threshold semantic confidence cascade on `table`.`column` on 127.0.0.1:`port`. */
static inline int jouledb_semantic_lotus_cascade_local(
    unsigned short port,
    const char *table,
    const char *column,
    const char *query,
    double tau_low,
    double tau_high,
    unsigned int top_k,
    char *out_buf,
    size_t out_cap
) {
    if (!table || !query) return -1;
    if (!column) column = "body";
    if (top_k == 0) top_k = 16;
    char body[1024];
    int bn = snprintf(
        body,
        sizeof(body),
        "{\"table\":\"%s\",\"column\":\"%s\",\"query\":\"%s\",\"tau_low\":%.4f,\"tau_high\":%.4f,\"top_k\":%u}",
        table,
        column,
        query,
        tau_low,
        tau_high,
        top_k
    );
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/semantic/cascade", body, out_buf, out_cap);
}

/* Searches a fused ACORN-gamma + Extended RaBitQ index on 127.0.0.1:`port`. */
static inline int jouledb_acorn_rabitq_search_local(
    unsigned short port,
    const char *index_name,
    const char *query_json_array,
    const char *filter_spec,
    unsigned int top_k,
    char *out_buf,
    size_t out_cap
) {
    if (!index_name || !query_json_array) return -1;
    if (top_k == 0) top_k = 10;
    char body[1024];
    int bn;
    if (filter_spec && filter_spec[0] != '\0') {
        bn = snprintf(
            body,
            sizeof(body),
            "{\"index\":\"%s\",\"query\":%s,\"filter\":\"%s\",\"top_k\":%u}",
            index_name,
            query_json_array,
            filter_spec,
            top_k
        );
    } else {
        bn = snprintf(
            body,
            sizeof(body),
            "{\"index\":\"%s\",\"query\":%s,\"top_k\":%u}",
            index_name,
            query_json_array,
            top_k
        );
    }
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/vector/acorn-rabitq/search", body, out_buf, out_cap);
}

/* Applies dynamic edge additions/deletions to an IncrementalPprSession on 127.0.0.1:`port`. */
static inline int jouledb_ppr_incremental_delta_local(
    unsigned short port,
    const char *session,
    const char *added_edges_json,
    const char *removed_edges_json,
    unsigned int top_k,
    char *out_buf,
    size_t out_cap
) {
    if (!session) return -1;
    if (!added_edges_json) added_edges_json = "[]";
    if (!removed_edges_json) removed_edges_json = "[]";
    if (top_k == 0) top_k = 10;
    char body[1024];
    int bn = snprintf(
        body,
        sizeof(body),
        "{\"session\":\"%s\",\"added_edges\":%s,\"removed_edges\":%s,\"top_k\":%u}",
        session,
        added_edges_json,
        removed_edges_json,
        top_k
    );
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/graphrag/ppr-incremental/delta", body, out_buf, out_cap);
}

/* Evaluates arithmetic projections in the 512-lane L1 SSA Register VM on 127.0.0.1:`port`. */
static inline int jouledb_reg_vm_eval_local(
    unsigned short port,
    const char *expressions,
    const char *columns_json,
    char *out_buf,
    size_t out_cap
) {
    if (!expressions) return -1;
    if (!columns_json) columns_json = "{}";
    char body[2048];
    int bn = snprintf(
        body,
        sizeof(body),
        "{\"expressions\":\"%s\",\"columns\":%s}",
        expressions,
        columns_json
    );
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/sql/reg-vm/eval", body, out_buf, out_cap);
}

/* Applies signed Z-set tuple deltas via exact bilinear DBSP join identity on 127.0.0.1:`port`. */
static inline int jouledb_dbsp_join_delta_apply_local(
    unsigned short port,
    const char *session,
    const char *delta_left_json,
    const char *delta_right_json,
    char *out_buf,
    size_t out_cap
) {
    if (!session) return -1;
    if (!delta_left_json) delta_left_json = "[]";
    if (!delta_right_json) delta_right_json = "[]";
    char body[2048];
    int bn = snprintf(
        body,
        sizeof(body),
        "{\"session\":\"%s\",\"delta_left\":%s,\"delta_right\":%s,\"verify_exact\":true}",
        session,
        delta_left_json,
        delta_right_json
    );
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/dbsp/join-delta/apply", body, out_buf, out_cap);
}

/* Calibrates & queries the Abacus UCB1-Tuned online multi-armed bandit router on 127.0.0.1:`port`. */
static inline int jouledb_abacus_calibrate_local(
    unsigned short port,
    const char *session,
    const char *arms_json,
    const char *observations_json,
    double min_quality,
    char *out_buf,
    size_t out_cap
) {
    if (!session) return -1;
    if (!arms_json) arms_json = "[]";
    if (!observations_json) observations_json = "[]";
    if (min_quality <= 0.0) min_quality = 0.85;
    char body[2048];
    int bn = snprintf(
        body,
        sizeof(body),
        "{\"session\":\"%s\",\"arms\":%s,\"observations\":%s,\"min_quality\":%.4f}",
        session,
        arms_json,
        observations_json,
        min_quality
    );
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/semantic/abacus/calibrate", body, out_buf, out_cap);
}

/* Upserts a 3-container RoaringBitmap32 (Array / Bitmap / Runs RLE) on 127.0.0.1:`port`. */
static inline int jouledb_roaring_upsert_local(
    unsigned short port,
    const char *name,
    const char *ids_json,
    const char *ranges_json,
    char *out_buf,
    size_t out_cap
) {
    if (!name) return -1;
    if (!ids_json) ids_json = "[]";
    if (!ranges_json) ranges_json = "[]";
    char body[2048];
    int bn = snprintf(
        body,
        sizeof(body),
        "{\"name\":\"%s\",\"ids\":%s,\"ranges\":%s,\"replace\":false}",
        name,
        ids_json,
        ranges_json
    );
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/index/roaring/upsert", body, out_buf, out_cap);
}

/* Executes SIMD/branchless AND / OR / AND-NOT across named RoaringBitmap32 containers on 127.0.0.1:`port`. */
static inline int jouledb_roaring_intersect_local(
    unsigned short port,
    const char *bitmaps_json,
    const char *op,
    char *out_buf,
    size_t out_cap
) {
    if (!bitmaps_json) return -1;
    if (!op) op = "and";
    char body[1024];
    int bn = snprintf(
        body,
        sizeof(body),
        "{\"bitmaps\":%s,\"op\":\"%s\",\"sample_limit\":32}",
        bitmaps_json,
        op
    );
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/index/roaring/intersect", body, out_buf, out_cap);
}

/* Builds a SIGMOD 2024 Grafite/SuRF-class Elias-Fano SuccinctRangeFilter on 127.0.0.1:`port`. */
static inline int jouledb_range_filter_build_local(
    unsigned short port,
    const char *name,
    const char *spec,
    unsigned int partition_rows,
    unsigned int resolution_bits,
    char *out_buf,
    size_t out_cap
) {
    if (!name) return -1;
    if (!spec) spec = "";
    if (resolution_bits == 0) resolution_bits = 10;
    char body[2048];
    int bn = snprintf(
        body,
        sizeof(body),
        "{\"name\":\"%s\",\"spec\":\"%s\",\"partition_rows\":%u,\"resolution_bits\":%u}",
        name,
        spec,
        partition_rows,
        resolution_bits
    );
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/index/range-filter/build", body, out_buf, out_cap);
}

/* Probes a named SuccinctRangeFilter over [lo, hi] with 0 false negatives on 127.0.0.1:`port`. */
static inline int jouledb_range_filter_probe_local(
    unsigned short port,
    const char *name,
    long long lo,
    long long hi,
    char *out_buf,
    size_t out_cap
) {
    if (!name) return -1;
    char body[512];
    int bn = snprintf(
        body,
        sizeof(body),
        "{\"name\":\"%s\",\"lo\":%lld,\"hi\":%lld}",
        name,
        lo,
        hi
    );
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/index/range-filter/probe", body, out_buf, out_cap);
}

/* Encodes a range spec into SIGMOD 2023 FastLanes-1024 16-lane transposed bit-planes on 127.0.0.1:`port`. */
static inline int jouledb_fastlanes_encode_local(
    unsigned short port,
    const char *handle,
    const char *spec,
    char *out_buf,
    size_t out_cap
) {
    if (!handle) return -1;
    if (!spec) spec = "";
    char body[1024];
    int bn = snprintf(body, sizeof(body), "{\"handle\":\"%s\",\"spec\":\"%s\"}", handle, spec);
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/index/fastlanes/encode", body, out_buf, out_cap);
}

/* Executes a fused WHERE val BETWEEN lo AND hi + exact i128 SUM scan over a FastLanes-1024 column on 127.0.0.1:`port`. */
static inline int jouledb_fastlanes_scan_local(
    unsigned short port,
    const char *handle,
    long long lo,
    long long hi,
    char *out_buf,
    size_t out_cap
) {
    if (!handle) return -1;
    char body[512];
    int bn = snprintf(body, sizeof(body), "{\"handle\":\"%s\",\"lo\":%lld,\"hi\":%lld}", handle, lo, hi);
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/index/fastlanes/scan", body, out_buf, out_cap);
}

/* Builds a VLDB 2020 PGM-Index learned range index on 127.0.0.1:`port`. */
static inline int jouledb_pgm_build_local(
    unsigned short port,
    const char *name,
    unsigned int epsilon,
    const char *keys_json,
    char *out_buf,
    size_t out_cap
) {
    if (!name) return -1;
    if (!keys_json) keys_json = "[]";
    if (epsilon == 0) epsilon = 64;
    char body[2048];
    int bn = snprintf(body, sizeof(body), "{\"name\":\"%s\",\"epsilon\":%u,\"keys\":%s}", name, epsilon, keys_json);
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/index/pgm/build", body, out_buf, out_cap);
}

/* Queries a registered PGM-Index for exact [lo, hi] COUNT + i128 SUM on 127.0.0.1:`port`. */
static inline int jouledb_pgm_query_local(
    unsigned short port,
    const char *name,
    long long lo,
    long long hi,
    char *out_buf,
    size_t out_cap
) {
    if (!name) return -1;
    char body[512];
    int bn = snprintf(body, sizeof(body), "{\"name\":\"%s\",\"lo\":%lld,\"hi\":%lld}", name, lo, hi);
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/index/pgm/query", body, out_buf, out_cap);
}

/* Saves or cold-restores a multi-way DBSP Z-Set IVM session via JMJD\x01 on 127.0.0.1:`port`. */
static inline int jouledb_dbsp_multi_join_checkpoint_local(
    unsigned short port,
    const char *session,
    int restore,
    char *out_buf,
    size_t out_cap
) {
    if (!session) return -1;
    char body[512];
    int bn = snprintf(body, sizeof(body), "{\"session\":\"%s\"}", session);
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    const char *ep = restore ? "/api/v1/dbsp/multi-join/restore" : "/api/v1/dbsp/multi-join/checkpoint";
    return jouledb_http_post_local(port, ep, body, out_buf, out_cap);
}

/* Mutates (seed/upsert/delete/compact/status) a VLDB 2020 §4 DynamicPGM-Index on 127.0.0.1:`port`. */
static inline int jouledb_dynamic_pgm_mutate_local(
    unsigned short port,
    const char *name,
    const char *op,
    unsigned int epsilon,
    const char *pairs_json,
    const char *keys_json,
    char *out_buf,
    size_t out_cap
) {
    if (!name) return -1;
    if (!op) op = "upsert";
    if (epsilon == 0) epsilon = 32;
    if (!pairs_json) pairs_json = "[]";
    if (!keys_json) keys_json = "[]";
    char body[2048];
    int bn = snprintf(
        body,
        sizeof(body),
        "{\"name\":\"%s\",\"op\":\"%s\",\"epsilon\":%u,\"pairs\":%s,\"keys\":%s}",
        name,
        op,
        epsilon,
        pairs_json,
        keys_json
    );
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/index/dynamic-pgm/mutate", body, out_buf, out_cap);
}

/* Queries a DynamicPGM-Index over [lo, hi] for exact matched_rows + sum_values on 127.0.0.1:`port`. */
static inline int jouledb_dynamic_pgm_query_local(
    unsigned short port,
    const char *name,
    long long lo,
    long long hi,
    char *out_buf,
    size_t out_cap
) {
    if (!name) return -1;
    char body[512];
    int bn = snprintf(body, sizeof(body), "{\"name\":\"%s\",\"lo\":%lld,\"hi\":%lld}", name, lo, hi);
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/index/dynamic-pgm/query", body, out_buf, out_cap);
}

/* Appends, cold-replays, compacts, or inspects a self-framing JMDL\x01 DBSP delta-log checkpoint on 127.0.0.1:`port`. */
static inline int jouledb_dbsp_multi_join_delta_checkpoint_local(
    unsigned short port,
    const char *session,
    const char *action,
    unsigned int max_delta_frames,
    int force_compact,
    char *out_buf,
    size_t out_cap
) {
    if (!session) return -1;
    if (!action) action = "append";
    if (max_delta_frames == 0) max_delta_frames = 16;
    char body[512];
    int bn = snprintf(
        body,
        sizeof(body),
        "{\"session\":\"%s\",\"action\":\"%s\",\"max_delta_frames\":%u,\"force_compact\":%s}",
        session,
        action,
        max_delta_frames,
        force_compact ? "true" : "false"
    );
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/dbsp/multi-join/delta-checkpoint", body, out_buf, out_cap);
}

/* Builds a PVLDB 2020 §5 MultiDimPGM 3D Z-order + BIGMIN spatial index on 127.0.0.1:`port`. */
static inline int jouledb_multidim_pgm_build_local(
    unsigned short port,
    const char *name,
    unsigned int epsilon,
    const char *points_json,
    char *out_buf,
    size_t out_cap
) {
    if (!name) return -1;
    if (epsilon == 0) epsilon = 64;
    if (!points_json) points_json = "[]";
    char body[4096];
    int bn = snprintf(
        body,
        sizeof(body),
        "{\"name\":\"%s\",\"epsilon\":%u,\"points\":%s}",
        name,
        epsilon,
        points_json
    );
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/index/multidim-pgm/build", body, out_buf, out_cap);
}

/* Queries a MultiDimPGM-Index over [x_lo..x_hi] x [y_lo..y_hi] x [z_lo..z_hi] on 127.0.0.1:`port`. */
static inline int jouledb_multidim_pgm_query_local(
    unsigned short port,
    const char *name,
    long long x_lo,
    long long x_hi,
    long long y_lo,
    long long y_hi,
    long long z_lo,
    long long z_hi,
    char *out_buf,
    size_t out_cap
) {
    if (!name) return -1;
    char body[512];
    int bn = snprintf(
        body,
        sizeof(body),
        "{\"name\":\"%s\",\"x_lo\":%lld,\"x_hi\":%lld,\"y_lo\":%lld,\"y_hi\":%lld,\"z_lo\":%lld,\"z_hi\":%lld}",
        name,
        x_lo,
        x_hi,
        y_lo,
        y_hi,
        z_lo,
        z_hi
    );
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/index/multidim-pgm/query", body, out_buf, out_cap);
}

/* Encodes into or scans a SIGMOD 2023 x BtrBlocks Cascaded FastLanes-1024 (JFL3\x01) column on 127.0.0.1:`port`. */
static inline int jouledb_fastlanes_cascade_scan_local(
    unsigned short port,
    const char *handle,
    const char *action,
    const char *values_json,
    long long lo,
    long long hi,
    char *out_buf,
    size_t out_cap
) {
    if (!handle) return -1;
    if (!action) action = "encode_and_scan";
    if (!values_json) values_json = "[]";
    char body[4096];
    int bn = snprintf(
        body,
        sizeof(body),
        "{\"handle\":\"%s\",\"action\":\"%s\",\"values\":%s,\"lo\":%lld,\"hi\":%lld}",
        handle,
        action,
        values_json,
        lo,
        hi
    );
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/index/fastlanes-cascade/scan", body, out_buf, out_cap);
}

/* Builds a SIGMOD 2020 Flood multi-dimensional grid + PLA spatial index on 127.0.0.1:`port`. */
static inline int jouledb_flood_build_local(
    unsigned short port,
    const char *name,
    unsigned int grid_bins_0,
    unsigned int grid_bins_1,
    unsigned int epsilon,
    const char *points_json,
    char *out_buf,
    size_t out_cap
) {
    if (!name) return -1;
    if (grid_bins_0 == 0) grid_bins_0 = 16;
    if (grid_bins_1 == 0) grid_bins_1 = 16;
    if (epsilon == 0) epsilon = 32;
    if (!points_json) points_json = "[]";
    char body[4096];
    int bn = snprintf(
        body,
        sizeof(body),
        "{\"name\":\"%s\",\"grid_bins_0\":%u,\"grid_bins_1\":%u,\"epsilon\":%u,\"points\":%s}",
        name,
        grid_bins_0,
        grid_bins_1,
        epsilon,
        points_json
    );
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/index/flood/build", body, out_buf, out_cap);
}

/* Queries a FloodIndex over [x_lo..x_hi] x [y_lo..y_hi] x [z_lo..z_hi] on 127.0.0.1:`port`. */
static inline int jouledb_flood_query_local(
    unsigned short port,
    const char *name,
    long long x_lo,
    long long x_hi,
    long long y_lo,
    long long y_hi,
    long long z_lo,
    long long z_hi,
    char *out_buf,
    size_t out_cap
) {
    if (!name) return -1;
    char body[512];
    int bn = snprintf(
        body,
        sizeof(body),
        "{\"name\":\"%s\",\"x_lo\":%lld,\"x_hi\":%lld,\"y_lo\":%lld,\"y_hi\":%lld,\"z_lo\":%lld,\"z_hi\":%lld}",
        name,
        x_lo,
        x_hi,
        y_lo,
        y_hi,
        z_lo,
        z_hi
    );
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/index/flood/query", body, out_buf, out_cap);
}

/* Encodes into or out-of-core scans a .jcol v3 (JCL3\x01 + JFL3\x01) column on 127.0.0.1:`port`. */
static inline int jouledb_jcol_v3_scan_local(
    unsigned short port,
    const char *handle,
    const char *action,
    const char *values_json,
    unsigned int seg_rows,
    long long lo,
    long long hi,
    char *out_buf,
    size_t out_cap
) {
    if (!handle) return -1;
    if (!action) action = "encode_and_scan";
    if (!values_json) values_json = "[]";
    if (seg_rows == 0) seg_rows = 16384;
    char body[4096];
    int bn = snprintf(
        body,
        sizeof(body),
        "{\"handle\":\"%s\",\"action\":\"%s\",\"values\":%s,\"seg_rows\":%u,\"lo\":%lld,\"hi\":%lld}",
        handle,
        action,
        values_json,
        seg_rows,
        lo,
        hi
    );
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/index/jcol-v3/scan", body, out_buf, out_cap);
}

/* Inspects zero-ETL headers and HTTP 206 byte spans across the 100-format Binary CAS on 127.0.0.1:`port`. */
static inline int jouledb_inspect_quantum_cad_proteomics_spans_local(
    unsigned short port,
    const char *world,
    const char *path,
    unsigned int max_spans,
    char *out_buf,
    size_t out_cap
) {
    if (!path) return -1;
    if (!world) world = "main";
    if (max_spans == 0) max_spans = 64;
    char body[1024];
    int bn = snprintf(
        body,
        sizeof(body),
        "{\"world\":\"%s\",\"path\":\"%s\",\"max_spans\":%u}",
        world,
        path,
        max_spans
    );
    if (bn <= 0 || (size_t)bn >= sizeof(body)) return -4;
    return jouledb_http_post_local(port, "/api/v1/worlds/media/inspect-quantum-cad-proteomics", body, out_buf, out_cap);
}

#ifdef __cplusplus
}
#endif

#endif /* JOULEDB_UNIVERSAL_H */
