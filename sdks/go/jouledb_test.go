package jouledb

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"testing"
)

func TestJouleDBClientQueryAndPowerhouse(t *testing.T) {
	ctx := context.Background()
	if live := os.Getenv("JOULEDB_URL"); live != "" {
		c := NewClient(live, "")
		res, err := c.Query(ctx, "SELECT 7 * 6 AS product")
		if err != nil {
			t.Fatalf("live query failed: %v", err)
		}
		if len(res.Rows) != 1 {
			t.Fatalf("expected 1 row, got %d", len(res.Rows))
		}
		ph, err := c.PowerhouseSuite(ctx)
		if err != nil {
			t.Fatalf("live powerhouse failed: %v", err)
		}
		if ok, _ := ph["all_36_pillars_passed"].(bool); !ok {
			t.Fatalf("expected all_36_pillars_passed=true, got %v", ph["all_36_pillars_passed"])
		}
		return
	}

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/api/v1/query":
			_, _ = w.Write([]byte(`{"columns":["product"],"rows":[[42]],"execution_time_ms":1}`))
		case "/api/v1/scholar/distinguish":
			_, _ = w.Write([]byte(`{"ok":true,"cose_envelope":{"ppd_receipt_tag":"scholar-jouledb-ppd/1","cose_sign1_hex":"d284"}}`))
		case "/api/v1/scholar/verify":
			_, _ = w.Write([]byte(`{"ok":true,"valid":true,"non_arbiter":true}`))
		case "/api/v1/scholar/conformance":
			_, _ = w.Write([]byte(`{"ok":true,"self_verified":true}`))
		default:
			_, _ = w.Write([]byte(`{"all_36_pillars_passed":true,"total_certified_pillars":36}`))
		}
	}))
	defer ts.Close()

	if Version != "0.29.0" {
		t.Fatalf("expected Version 0.29.0, got %s", Version)
	}
	c := NewClient(ts.URL, "test-token")
	res, err := c.Query(ctx, "SELECT 42 AS product")
	if err != nil {
		t.Fatalf("query error: %v", err)
	}
	if len(res.Rows) != 1 {
		t.Fatalf("expected 1 row")
	}
	dist, err := c.DistinguishScholar(ctx, "flux pinning", 5)
	if err != nil || dist["ok"] != true {
		t.Fatalf("distinguish error: %v", err)
	}
	ver, err := c.VerifyDistinctionReceipt(ctx, "d284", "")
	if err != nil || ver["valid"] != true {
		t.Fatalf("verify error: %v", err)
	}
	conf, err := c.ScholarConformance(ctx)
	if err != nil || conf["self_verified"] != true {
		t.Fatalf("conformance error: %v", err)
	}
	ph, err := c.PowerhouseSuite(ctx)
	if err != nil {
		t.Fatalf("powerhouse error: %v", err)
	}
	if ok, _ := ph["all_36_pillars_passed"].(bool); !ok {
		t.Fatalf("expected all_36_pillars_passed=true")
	}
}
