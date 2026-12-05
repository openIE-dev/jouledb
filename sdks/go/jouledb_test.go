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
		ok6, _ := ph["all_6_smoke_checks_passed"].(bool)
		ok36, _ := ph["all_36_pillars_passed"].(bool)
		if !ok6 && !ok36 {
			t.Fatalf("expected all_6_smoke_checks_passed=true, got %v", ph)
		}
		fmts, err := c.ListWorldBinaryFormats(ctx)
		if err != nil {
			t.Fatalf("live ListWorldBinaryFormats failed: %v", err)
		}
		if fc, _ := fmts["format_count"].(float64); int(fc) != 100 {
			t.Fatalf("expected format_count=100, got %v", fmts["format_count"])
		}
		if _, err := c.PgmBuild(ctx, "go_pgm_live", 8, []int64{10, 20, 30, 40}, "", ""); err != nil {
			t.Fatalf("live PgmBuild failed: %v", err)
		}
		pq, err := c.PgmQuery(ctx, "go_pgm_live", 15, 35)
		if err != nil {
			t.Fatalf("live PgmQuery failed: %v", err)
		}
		resMap, _ := pq["result"].(map[string]any)
		if mr, _ := resMap["matched_rows"].(float64); int(mr) != 2 {
			t.Fatalf("expected matched_rows=2, got %v", pq)
		}
		if _, err := c.DynamicPgmMutate(ctx, "go_dpgm_live", "seed", 8, [][2]float64{{10, 1.5}, {20, 2.5}, {30, 3.5}}, nil); err != nil {
			t.Fatalf("live DynamicPgmMutate seed failed: %v", err)
		}
		if _, err := c.DynamicPgmMutate(ctx, "go_dpgm_live", "delete", 8, nil, []int64{20}); err != nil {
			t.Fatalf("live DynamicPgmMutate delete failed: %v", err)
		}
		dpq, err := c.DynamicPgmQuery(ctx, "go_dpgm_live", 10, 35)
		if err != nil {
			t.Fatalf("live DynamicPgmQuery failed: %v", err)
		}
		dresMap, _ := dpq["result"].(map[string]any)
		if mr, _ := dresMap["matched_rows"].(float64); int(mr) != 2 {
			t.Fatalf("expected DynamicPGM matched_rows=2, got %v", dpq)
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
		case "/api/v1/scholar/ingest":
			_, _ = w.Write([]byte(`{"ok":true,"report":{"seam":"openie_tv","ingested_new":2}}`))
		case "/api/v1/scholar/checkpoint":
			_, _ = w.Write([]byte(`{"ok":true,"durable":true}`))
		case "/api/v1/scholar/status":
			_, _ = w.Write([]byte(`{"ok":true,"durable":true,"status":{"mitotic_splits_total":256}}`))
		case "/api/v1/worlds/w1/blobs":
			_, _ = w.Write([]byte(`{"ok":true,"receipt":{"strategy":"fastcdc_64k","hole_spans":1}}`))
		case "/api/v1/worlds/w1/locks":
			_, _ = w.Write([]byte(`{"ok":true,"lock":{"lock_id":"slock-000001","unmergeable":true}}`))
		case "/api/v1/worlds/partitions/fork":
			_, _ = w.Write([]byte(`{"ok":true,"partition_transfer":{"mode":"copy_on_read_snapshot_fork","payload_bytes_copied":0}}`))
		case "/api/v1/worlds/w1/media/index":
			_, _ = w.Write([]byte(`{"ok":true,"media_index":{"world":"w1","spans_extracted":4}}`))
		case "/api/v1/worlds/w1/media/inspect":
			_, _ = w.Write([]byte(`{"ok":true,"format":"gguf","span_count":2}`))
		case "/api/v1/worlds/w1/fs/stat-tree":
			_, _ = w.Write([]byte(`{"ok":true,"world":"w1","file_count":12}`))
		case "/api/v1/worlds/formats":
			_, _ = w.Write([]byte(`{"ok":true,"format_count":100}`))
		case "/api/v1/dbsp/cdc-watchers/stats":
			_, _ = w.Write([]byte(`{"ok":true,"watched_table_count":2}`))
		case "/api/v1/index/range-filter/build":
			_, _ = w.Write([]byte(`{"ok":true,"stats":{"partition_count":8}}`))
		case "/api/v1/index/range-filter/probe":
			_, _ = w.Write([]byte(`{"ok":true,"receipt":{"may_contain":true,"pruned_partitions":7}}`))
		case "/api/v1/world/binary-cas/domain-summary":
			_, _ = w.Write([]byte(`{"ok":true,"format_count":100,"domain_count":30}`))
		case "/api/v1/index/multidim-pgm/build":
			_, _ = w.Write([]byte(`{"ok":true,"mpg1_wire_bytes":512,"stats":{"leaf_segments":3}}`))
		case "/api/v1/index/multidim-pgm/query":
			_, _ = w.Write([]byte(`{"ok":true,"result":{"matched_rows":16,"sum_values":320.0}}`))
		case "/api/v1/index/fastlanes-cascade/scan":
			_, _ = w.Write([]byte(`{"ok":true,"scan_receipt":{"matched_rows":32,"compression_ratio":14.2}}`))
		case "/api/v1/worlds/media/inspect-protobuf-openvdb-ebpf":
			_, _ = w.Write([]byte(`{"ok":true,"format":"blender_bphys_openvdb","supported_format_catalog_count":100}`))
		case "/api/v1/index/flood/build":
			_, _ = w.Write([]byte(`{"ok":true,"jfld_wire_bytes":640,"stats":{"nonempty_cells":8,"sort_axis":2}}`))
		case "/api/v1/index/flood/query":
			_, _ = w.Write([]byte(`{"ok":true,"result":{"matched_rows":16,"sum_values":320.0}}`))
		case "/api/v1/index/jcol-v3/scan":
			_, _ = w.Write([]byte(`{"ok":true,"scan_receipt":{"matched_rows":32,"segments_full_covered_o1":1}}`))
		case "/api/v1/worlds/media/inspect-quantum-cad-proteomics":
			_, _ = w.Write([]byte(`{"ok":true,"detected_format":"openqasm_qpy_quantum","supported_format_catalog_count":100}`))
		case "/api/v1/index/fastlanes/encode":
			_, _ = w.Write([]byte(`{"ok":true,"receipt":{"compression_ratio_vs_i64":6.4}}`))
		case "/api/v1/index/fastlanes/scan":
			_, _ = w.Write([]byte(`{"ok":true,"receipt":{"match_count":128}}`))
		case "/api/v1/dbsp/multi-join/sync":
			_, _ = w.Write([]byte(`{"ok":true,"receipt":{"sync_mode":"cdc_zero_scan","max_abs_error_vs_full_join":0.0}}`))
		case "/api/v1/index/pgm/build":
			_, _ = w.Write([]byte(`{"ok":true,"stats":{"leaf_segments":4}}`))
		case "/api/v1/index/pgm/query":
			_, _ = w.Write([]byte(`{"ok":true,"result":{"count":64}}`))
		case "/api/v1/dbsp/multi-join/checkpoint":
			_, _ = w.Write([]byte(`{"ok":true,"receipt":{"rows_scanned_from_sql":0}}`))
		case "/api/v1/dbsp/multi-join/restore":
			_, _ = w.Write([]byte(`{"ok":true,"receipt":{"rows_scanned_from_sql":0}}`))
		case "/api/v1/index/dynamic-pgm/mutate":
			_, _ = w.Write([]byte(`{"ok":true,"stats":{"live_rows":3,"occupied_levels":1}}`))
		case "/api/v1/index/dynamic-pgm/query":
			_, _ = w.Write([]byte(`{"ok":true,"result":{"matched_rows":2,"sum_values":40.0}}`))
		case "/api/v1/dbsp/multi-join/delta-checkpoint":
			_, _ = w.Write([]byte(`{"ok":true,"receipt":{"mode":"delta_append","rows_scanned_from_sql":0}}`))
		case "/api/v1/sql/reg-vm/eval":
			_, _ = w.Write([]byte(`{"ok":true,"summary":{"cse_hits":1}}`))
		case "/api/v1/dbsp/join-delta/init":
			_, _ = w.Write([]byte(`{"ok":true,"receipt":{"max_abs_error_vs_full_join":0.0}}`))
		case "/api/v1/dbsp/join-delta/apply":
			_, _ = w.Write([]byte(`{"ok":true,"receipt":{"work_saved_ratio_est":24.5}}`))
		case "/api/v1/dbsp/join-delta/sync-tables":
			_, _ = w.Write([]byte(`{"ok":true,"sync_receipt":{"left_deltas_synthesized":2}}`))
		case "/api/v1/index/roaring/upsert":
			_, _ = w.Write([]byte(`{"ok":true,"stats":{"cardinality":1024}}`))
		case "/api/v1/index/roaring/intersect":
			_, _ = w.Write([]byte(`{"ok":true,"receipt":{"result_cardinality":512}}`))
		case "/api/v1/semantic/abacus/calibrate":
			_, _ = w.Write([]byte(`{"ok":true,"recommendation":{"selected_arm_id":"rabitq_int8"}}`))
		case "/api/v1/semantic/cascade":
			_, _ = w.Write([]byte(`{"ok":true,"oracle_calls_saved_pct":75.0}`))
		case "/api/v1/query/free_join":
			_, _ = w.Write([]byte(`{"ok":true,"receipt":{"total_bag_multiplicity":4}}`))
		case "/api/v1/semantic/plan":
			_, _ = w.Write([]byte(`{"ok":true,"receipt":{"pareto_frontier_size":4}}`))
		case "/api/v1/oltp/combiner-stats":
			_, _ = w.Write([]byte(`{"ok":true,"combiner":{"waves_executed":12}}`))
		case "/api/v1/vector/acorn-rabitq/upsert":
			_, _ = w.Write([]byte(`{"ok":true,"total_nodes":1}`))
		case "/api/v1/vector/acorn-rabitq/search":
			_, _ = w.Write([]byte(`{"ok":true,"report":{"filtered_nodes_skipped_zero_dist":42}}`))
		case "/api/v1/graphrag/ppr-incremental/init":
			_, _ = w.Write([]byte(`{"ok":true,"l1_error_vs_exact_power_iter":1.2e-8}`))
		case "/api/v1/graphrag/ppr-incremental/delta":
			_, _ = w.Write([]byte(`{"ok":true,"receipt":{"work_saved_ratio":18.4}}`))
		default:
			_, _ = w.Write([]byte(`{"all_36_pillars_passed":true,"total_certified_pillars":36}`))
		}
	}))
	defer ts.Close()

	if Version != "0.44.0" {
		t.Fatalf("expected Version 0.44.0, got %s", Version)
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
	tv, err := c.IngestScholarTvSeam(ctx, map[string]any{"film_id": "tv-01"}, "w1")
	if err != nil || tv["ok"] != true {
		t.Fatalf("tv seam error: %v", err)
	}
	ck, err := c.CheckpointScholar(ctx)
	if err != nil || ck["durable"] != true {
		t.Fatalf("checkpoint error: %v", err)
	}
	st, err := c.ScholarStatus(ctx)
	if err != nil || st["durable"] != true {
		t.Fatalf("status error: %v", err)
	}
	blob, err := c.PutWorldChunkedBlob(ctx, "w1", "/assets/hero.uasset", "UE5", "", 1048576, "fastcdc")
	if err != nil || blob["ok"] != true {
		t.Fatalf("put blob error: %v", err)
	}
	lk, err := c.LockWorldAsset(ctx, "w1", "/assets/hero.uasset", "alice")
	if err != nil || lk["ok"] != true {
		t.Fatalf("lock asset error: %v", err)
	}
	pf, err := c.ForkPartitionCopyOnRead(ctx, "tenant_a", "tenant_b")
	if err != nil || pf["ok"] != true {
		t.Fatalf("partition fork error: %v", err)
	}
	mi, err := c.IndexWorldMedia(ctx, "w1", "/assets", 1000)
	if err != nil || mi["ok"] != true {
		t.Fatalf("index world media error: %v", err)
	}
	ih, err := c.InspectWorldBinaryHeader(ctx, "w1", "/models/m.gguf")
	if err != nil || ih["format"] != "gguf" {
		t.Fatalf("inspect binary header error: %v", err)
	}
	stree, err := c.StatWorldDirectoryTree(ctx, "w1", "/assets")
	if err != nil || stree["ok"] != true {
		t.Fatalf("stat directory tree error: %v", err)
	}
	fmts, err := c.ListWorldBinaryFormats(ctx)
	if err != nil || fmts["ok"] != true {
		t.Fatalf("list world binary formats error: %v", err)
	}
	cas, err := c.SemanticLotusCascade(ctx, "docs", "body", "flux pinning", 0.18, 0.68, 8)
	if err != nil || cas["ok"] != true {
		t.Fatalf("semantic lotus cascade error: %v", err)
	}
	fj, err := c.FreeJoin(ctx, "edges(x,y); edges(y,z); edges(z,w); edges(w,x)", 100)
	if err != nil || fj["ok"] != true {
		t.Fatalf("free join error: %v", err)
	}
	pz, err := c.SemanticPalimpzestPlan(ctx, "docs", "body", "telemetry && fault", "min_energy", 0.92, 10)
	if err != nil || pz["ok"] != true {
		t.Fatalf("palimpzest plan error: %v", err)
	}
	cs, err := c.OltpCombinerStats(ctx)
	if err != nil || cs["ok"] != true {
		t.Fatalf("oltp combiner stats error: %v", err)
	}
	aru, err := c.AcornRabitqUpsert(ctx, "idx1", []map[string]any{{"id": 7, "vector": []float64{1, 0, 0, 0}}}, 2)
	if err != nil || aru["ok"] != true {
		t.Fatalf("acorn rabitq upsert error: %v", err)
	}
	ars, err := c.AcornRabitqSearch(ctx, "idx1", []float64{1, 0, 0, 0}, "tenant=a", 5)
	if err != nil || ars["ok"] != true {
		t.Fatalf("acorn rabitq search error: %v", err)
	}
	pi, err := c.PprIncrementalInit(ctx, "s1", []uint64{1, 2, 3}, [][2]uint64{{1, 2}, {2, 3}}, map[string]float64{"1": 1.0}, 0.85, 5)
	if err != nil || pi["ok"] != true {
		t.Fatalf("ppr incremental init error: %v", err)
	}
	pd, err := c.PprIncrementalDelta(ctx, "s1", [][2]uint64{{3, 1}}, nil, 5)
	if err != nil || pd["ok"] != true {
		t.Fatalf("ppr incremental delta error: %v", err)
	}
	rvm, err := c.RegVmEval(ctx, "disc=price*(1-discount)", "", "", map[string][]float64{"price": {100.0}, "discount": {0.1}})
	if err != nil || rvm["ok"] != true {
		t.Fatalf("reg vm eval error: %v", err)
	}
	dji, err := c.DbspJoinDeltaInit(ctx, "j1", "product", []map[string]any{{"join_key": 1, "group_key": 10, "val": 5.0, "weight": 1}}, []map[string]any{{"join_key": 1, "group_key": 10, "val": 2.0, "weight": 1}}, true)
	if err != nil || dji["ok"] != true {
		t.Fatalf("dbsp join delta init error: %v", err)
	}
	dja, err := c.DbspJoinDeltaApply(ctx, "j1", []map[string]any{{"join_key": 1, "group_key": 10, "val": 3.0, "weight": 1}}, nil, true)
	if err != nil || dja["ok"] != true {
		t.Fatalf("dbsp join delta apply error: %v", err)
	}
	abc, err := c.AbacusCalibrate(ctx, "ab1", []map[string]any{{"arm_id": "rabitq_int8", "prior_quality": 0.92, "prior_joules": 0.002, "prior_cost_usd": 1e-6}}, nil, 0.85)
	if err != nil || abc["ok"] != true {
		t.Fatalf("abacus calibrate error: %v", err)
	}
	djs, err := c.DbspJoinSyncTables(ctx, "js1", "orders", "id", "cust_id", "region", "amount", "customers", "id", "id", "region", "tier", "product", true)
	if err != nil || djs["ok"] != true {
		t.Fatalf("dbsp join sync tables error: %v", err)
	}
	rup, err := c.RoaringUpsert(ctx, "bm_a", nil, [][2]uint32{{1, 1024}}, false)
	if err != nil || rup["ok"] != true {
		t.Fatalf("roaring upsert error: %v", err)
	}
	rin, err := c.RoaringIntersect(ctx, []string{"bm_a", "bm_b"}, nil, "and", 16)
	if err != nil || rin["ok"] != true {
		t.Fatalf("roaring intersect error: %v", err)
	}
	cdc, err := c.DbspCdcWatcherStats(ctx)
	if err != nil || cdc["ok"] != true {
		t.Fatalf("dbsp cdc watcher stats error: %v", err)
	}
	rfb, err := c.RangeFilterBuild(ctx, "rf_ts", nil, "100..500:5", 64, 10)
	if err != nil || rfb["ok"] != true {
		t.Fatalf("range filter build error: %v", err)
	}
	rfp, err := c.RangeFilterProbe(ctx, "rf_ts", 120, 130)
	if err != nil || rfp["ok"] != true {
		t.Fatalf("range filter probe error: %v", err)
	}
	dom, err := c.BinaryCasDomainSummary(ctx)
	if err != nil || dom["ok"] != true {
		t.Fatalf("binary cas domain summary error: %v", err)
	}
	fle, err := c.FastLanesEncode(ctx, "fl_qty", nil, "1..2048:1")
	if err != nil || fle["ok"] != true {
		t.Fatalf("fastlanes encode error: %v", err)
	}
	fls, err := c.FastLanesScan(ctx, "fl_qty", 100, 227)
	if err != nil || fls["ok"] != true {
		t.Fatalf("fastlanes scan error: %v", err)
	}
	dms, err := c.DbspMultiJoinSync(ctx, "mjs1", []map[string]any{{"table": "customers"}, {"table": "orders"}}, 0, "product", true)
	if err != nil || dms["ok"] != true {
		t.Fatalf("dbsp multi join sync error: %v", err)
	}
	pgb, err := c.PgmBuild(ctx, "pgm_ts", 16, []int64{10, 20, 30, 40}, "", "")
	if err != nil || pgb["ok"] != true {
		t.Fatalf("pgm build error: %v", err)
	}
	pgq, err := c.PgmQuery(ctx, "pgm_ts", 15, 35)
	if err != nil || pgq["ok"] != true {
		t.Fatalf("pgm query error: %v", err)
	}
	dck, err := c.DbspMultiJoinCheckpoint(ctx, "mjs1", "")
	if err != nil || dck["ok"] != true {
		t.Fatalf("dbsp multi join checkpoint error: %v", err)
	}
	drs, err := c.DbspMultiJoinRestore(ctx, "mjs1", "")
	if err != nil || drs["ok"] != true {
		t.Fatalf("dbsp multi join restore error: %v", err)
	}
	dpm, err := c.DynamicPgmMutate(ctx, "dpgm_go", "upsert", 16, [][2]float64{{10, 15.0}, {20, 25.0}}, nil)
	if err != nil || dpm["ok"] != true {
		t.Fatalf("dynamic pgm mutate error: %v", err)
	}
	dpq, err := c.DynamicPgmQuery(ctx, "dpgm_go", 10, 25)
	if err != nil || dpq["ok"] != true {
		t.Fatalf("dynamic pgm query error: %v", err)
	}
	dld, err := c.DbspMultiJoinDeltaCheckpoint(ctx, "mjs1", "append", "", "", 16, false)
	if err != nil || dld["ok"] != true {
		t.Fatalf("dbsp multi join delta checkpoint error: %v", err)
	}
	mpb, err := c.MultiDimPgmBuild(ctx, "mpgm_go", 32, [][4]float64{{1, 2, 3, 10.0}})
	if err != nil || mpb["ok"] != true {
		t.Fatalf("multidim pgm build error: %v", err)
	}
	mpq, err := c.MultiDimPgmQuery(ctx, "mpgm_go", 0, 10, 0, 10, 0, 10)
	if err != nil || mpq["ok"] != true {
		t.Fatalf("multidim pgm query error: %v", err)
	}
	jfl, err := c.FastLanesCascadeScan(ctx, "jfl_go", "encode_and_scan", []int64{7, 7, 7, 8}, 7, 7)
	if err != nil || jfl["ok"] != true {
		t.Fatalf("fastlanes cascade scan error: %v", err)
	}
	vdb, err := c.InspectProtobufOpenvdbEbpfSpans(ctx, "w1", "/sim/smoke.vdb", 64)
	if err != nil || vdb["ok"] != true {
		t.Fatalf("inspect protobuf openvdb ebpf spans error: %v", err)
	}
	flb, err := c.FloodBuild(ctx, "flood_go", 8, 8, 32, [][4]float64{{1, 2, 3, 10.0}})
	if err != nil || flb["ok"] != true {
		t.Fatalf("flood build error: %v", err)
	}
	flq, err := c.FloodQuery(ctx, "flood_go", 0, 10, 0, 10, 0, 10)
	if err != nil || flq["ok"] != true {
		t.Fatalf("flood query error: %v", err)
	}
	j3, err := c.JcolV3Scan(ctx, "j3_go", "encode_and_scan", []int64{7, 7, 7, 8}, 16384, 7, 7)
	if err != nil || j3["ok"] != true {
		t.Fatalf("jcol v3 scan error: %v", err)
	}
	qpy, err := c.InspectQuantumCadProteomicsSpans(ctx, "w1", "/quantum/bell.qpy", 64)
	if err != nil || qpy["ok"] != true {
		t.Fatalf("inspect quantum cad proteomics spans error: %v", err)
	}
	ph, err := c.PowerhouseSuite(ctx)
	if err != nil {
		t.Fatalf("powerhouse error: %v", err)
	}
	if ok, _ := ph["all_36_pillars_passed"].(bool); !ok {
		t.Fatalf("expected all_36_pillars_passed=true")
	}
}
