#include "jouledb_universal.h"
#include <stdlib.h>

int main(void) {
    if (strcmp(JOULEDB_SDK_VERSION, "0.42.0") != 0) {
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
    }
    return 0;
}
