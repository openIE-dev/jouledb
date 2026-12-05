#include "jouledb_universal.h"
#include <stdlib.h>

int main(void) {
    if (strcmp(JOULEDB_SDK_VERSION, "0.44.0") != 0) {
        return 1;
    }
    const char *port_env = getenv("JOULEDB_PORT");
    if (port_env && port_env[0] != '\0') {
        unsigned short port = (unsigned short)atoi(port_env);
        char buf[65536];
        int rc = jouledb_http_post_local(port, "/api/v1/query", "{\"sql\":\"SELECT 100 AS v\"}", buf, sizeof(buf));
        if (rc != 0 || strstr(buf, "100") == NULL) {
            return 2;
        }
        int rc2 = jouledb_scholar_conformance_local(port, buf, sizeof(buf));
        if (rc2 != 0 || strstr(buf, "scholar-jouledb-ppd/1") == NULL) {
            return 3;
        }
        int rc3 = jouledb_dynamic_pgm_mutate_local(port, "c_dpgm", "seed", 8, "[[10,1.5],[20,2.5],[30,3.5]]", "[]", buf, sizeof(buf));
        if (rc3 != 0 || strstr(buf, "live_rows") == NULL) {
            return 4;
        }
        int rc4 = jouledb_dynamic_pgm_query_local(port, "c_dpgm", 10, 25, buf, sizeof(buf));
        if (rc4 != 0 || strstr(buf, "matched_rows") == NULL) {
            return 5;
        }
        int rc5 = jouledb_multidim_pgm_build_local(port, "c_mpgm", 16, "[[1,2,3,10.0],[4,5,6,20.0]]", buf, sizeof(buf));
        if (rc5 != 0 || strstr(buf, "mpg1_wire_bytes") == NULL) {
            return 6;
        }
        int rc6 = jouledb_multidim_pgm_query_local(port, "c_mpgm", 0, 5, 0, 5, 0, 5, buf, sizeof(buf));
        if (rc6 != 0 || strstr(buf, "matched_rows") == NULL) {
            return 7;
        }
        int rc7 = jouledb_fastlanes_cascade_scan_local(port, "c_jfl3", "encode_and_scan", "[7,7,7,8,9]", 7, 8, buf, sizeof(buf));
        if (rc7 != 0 || strstr(buf, "scan_receipt") == NULL) {
            return 8;
        }
        int rc8 = jouledb_flood_build_local(port, "c_flood", 8, 8, 16, "[[1,2,3,10.0],[4,5,6,20.0]]", buf, sizeof(buf));
        if (rc8 != 0 || strstr(buf, "jfld_wire_bytes") == NULL) {
            return 9;
        }
        int rc9 = jouledb_flood_query_local(port, "c_flood", 0, 5, 0, 5, 0, 5, buf, sizeof(buf));
        if (rc9 != 0 || strstr(buf, "matched_rows") == NULL) {
            return 10;
        }
        int rc10 = jouledb_jcol_v3_scan_local(port, "c_j3", "encode_and_scan", "[7,7,7,8,9]", 16384, 7, 8, buf, sizeof(buf));
        if (rc10 != 0 || strstr(buf, "scan_receipt") == NULL) {
            return 11;
        }
    }
    return 0;
}
