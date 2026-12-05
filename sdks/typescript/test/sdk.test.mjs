import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { connect, VERSION } from "../index.mjs";

test("@openie/jouledb v0.44.0 client query, 100-format binary CAS, FloodIndex + MultiDimPGM + DynamicPGM + PGM-Index, .jcol v3 JFL3 Cascaded FastLanes-1024, JMDL + JMJD DBSP, FastLanes-1024 scan, Multi-Way Zero-Scan CDC DBSP Join IVM, Roaring Bitmaps, RegExprVM, Abacus bandit, ACORN-RaBitQ, Incremental PPR, Free Join COLT, Palimpzest SEM_PLAN, LOTUS cascade, world snapshots, durable scholar JMS1/TV/COSE_Sign1 distinction & powerhouse roundtrip", async () => {
  assert.equal(VERSION, "0.44.0");
  const liveUrl = process.env.JOULEDB_URL;
  if (liveUrl) {
    const db = connect(liveUrl);
    const q = await db.query("SELECT 42 AS answer");
    assert.equal(q.rows[0][0], 42);
    const p = await db.powerhouseSuite();
    assert.equal(p.all_6_smoke_checks_passed ?? p.all_36_pillars_passed, true);
    const fmts = await db.listWorldBinaryFormats();
    assert.equal(fmts.format_count, 100);
    const fle = await db.fastlanesEncode("fl_live", { values: [10, 12, 14, 15] });
    assert.equal(fle.receipt.num_blocks, 1);
    const fls = await db.fastlanesScan("fl_live", 11, 14);
    assert.equal(fls.receipt.matched_rows, 2);
    const pb = await db.pgmBuild("ts_pgm_live", { epsilon: 8, keys: [10, 20, 30, 40, 50] });
    assert.equal(pb.stats.total_rows, 5);
    const pq = await db.pgmQuery("ts_pgm_live", 15, 45);
    assert.equal(pq.result.matched_rows, 3);
    const dpb = await db.dynamicPgmMutate("ts_dpgm_live", {
      op: "seed",
      epsilon: 8,
      pairs: [[10, 1.5], [20, 2.5], [30, 3.5], [40, 4.5]],
    });
    assert.equal(dpb.stats.live_rows, 4);
    await db.dynamicPgmMutate("ts_dpgm_live", { op: "delete", keys: [20] });
    const dpq = await db.dynamicPgmQuery("ts_dpgm_live", 10, 35);
    assert.equal(dpq.result.matched_rows, 2);
    assert.equal(dpq.result.sum_values, 5.0);
    return;
  }

  const srv = http.createServer((req, res) => {
    res.writeHead(200, { "content-type": "application/json" });
    if (req.url === "/api/v1/query") {
      res.end(JSON.stringify({ columns: ["v"], rows: [[1]], execution_time_ms: 1, energy_joules: 1e-6 }));
    } else if (req.url === "/api/v1/worlds/fork") {
      res.end(JSON.stringify({ ok: true, columns: ["world", "commit_id"], rows: [["w1", "wc-123"]] }));
    } else if (req.url === "/api/v1/worlds/w1/snapshots") {
      res.end(JSON.stringify({ ok: true, snapshot_id: "snap-abc123" }));
    } else if (req.url === "/api/v1/worlds/w1/snapshots/snap-abc123/resume") {
      res.end(JSON.stringify({ ok: true, receipt: { resumed_from_snapshot: true, exit_code: 0 } }));
    } else if (req.url.startsWith("/api/v1/worlds/snapshots/diff?")) {
      res.end(JSON.stringify({ ok: true, diff: { changed_bytes: 4, modified_chunks: [2] } }));
    } else if (req.url === "/api/v1/worlds/snapshots/snap-abc123/verify") {
      res.end(JSON.stringify({ ok: true, verification: { blake3_valid: true, replay_deterministic: true } }));
    } else if (req.url === "/api/v1/worlds/snapshots/snap-abc123/fanout") {
      res.end(JSON.stringify({ ok: true, fanout: { branch_count: 8, succeeded_count: 8, merged_count: 8 } }));
    } else if (req.url === "/api/v1/worlds/snapshots/snap-abc123/tournament") {
      res.end(JSON.stringify({ ok: true, tournament: { tournament_id: "tourn-123", candidate_count: 8, pareto_count: 2, winner_index: 3, winner_merged: true } }));
    } else if (req.url === "/api/v1/worlds/tournaments") {
      res.end(JSON.stringify({ ok: true, tournaments: [{ tournament_id: "tourn-123", winner_index: 3 }] }));
    } else if (req.url === "/api/v1/worlds/snapshots/prune") {
      res.end(JSON.stringify({ ok: true, prune: { pruned_count: 2, retained_count: 4 } }));
    } else if (req.url === "/api/v1/scholar/ingest") {
      res.end(JSON.stringify({ ok: true, report: { ingested_new: 3, total_states_in_store: 3, active_basins: 2 } }));
    } else if (req.url === "/api/v1/scholar/distinguish") {
      res.end(JSON.stringify({
        ok: true,
        hits: [{ content_cid: "cid:blake3:abc", distinction_score: 0.91 }],
        receipt: {
          receipt_id: "ppd-1",
          states_distinguished: 3,
          distinction_bits: 4.58,
          contradiction_dipoles: [{ resolution_stance: "non_arbiter_preserved" }],
        },
      }));
    } else if (req.url === "/api/v1/scholar/receipts") {
      res.end(JSON.stringify({ ok: true, count: 1, ppd_receipt_tag: "scholar-jouledb-ppd/1", provenance_posture: "Signed Provenance · Self-Checked", receipts: [{ receipt_id: "ppd-1" }] }));
    } else if (req.url === "/api/v1/scholar/verify") {
      res.end(JSON.stringify({ ok: true, valid: true, ppd_receipt_tag: "scholar-jouledb-ppd/1", provenance_posture: "Signed Provenance · Self-Checked", non_arbiter: true }));
    } else if (req.url === "/api/v1/scholar/conformance") {
      res.end(JSON.stringify({ ok: true, self_verified: true, ppd_receipt_tag: "scholar-jouledb-ppd/1", cose_byte_len: 579 }));
    } else if (req.url === "/api/v1/scholar/basins") {
      res.end(JSON.stringify({ ok: true, active_basins: 2, basins: [{ basin_id: 7, frustration_index: 0.5 }] }));
    } else if (req.url === "/api/v1/scholar/checkpoint") {
      res.end(JSON.stringify({ ok: true, durable: true, bytes_written: 16400 }));
    } else if (req.url === "/api/v1/scholar/status") {
      res.end(JSON.stringify({ ok: true, durable: true, status: { total_states: 25000, mitotic_splits_total: 256, accessible_tv_states: 4 } }));
    } else if (req.url === "/api/v1/morphic/distinguish") {
      res.end(JSON.stringify({
        ok: true,
        basin_id: "attractor:CompetitiveComparison#0:blake3:9a4f2c81e7b03d16",
        states_distinguished: 2,
        contradictions_surfaced: [],
        retracted_count: 1,
        non_arbiter: true,
        footprint: { hologram_bytes: 1280, codebook_bytes: 256, materialized_leaf_bytes: 640 },
      }));
    } else if (req.url === "/api/v1/ledger/ppd/verify") {
      res.end(JSON.stringify({
        ok: true,
        verified: true,
        jc_receipt: "scholar-jouledb-ppd/1",
        kid: "ed25519:jcr1-v0281",
        provenance_label: "Signed Provenance · Self-Checked",
        non_arbiter: true,
        unmetered: false,
        measured_j: null,
        reported_j: 0.00028,
        est_j: 7.2e-10,
      }));
    } else if (req.url === "/api/v1/worlds/w1/blobs") {
      res.end(JSON.stringify({ ok: true, receipt: { strategy: "fastcdc_64k", hole_spans: 1, tree_depth: 1 } }));
    } else if (req.url.startsWith("/api/v1/worlds/w1/blobs/range?")) {
      res.end(JSON.stringify({ ok: true, byte_len: 16, logical_size: 1048576, utf8: "UE5_ASSET_HEADER" }));
    } else if (req.url === "/api/v1/worlds/w1/locks") {
      res.end(JSON.stringify({ ok: true, lock: { lock_id: "slock-000001", scope_name: "default", unmergeable: true } }));
    } else if (req.url === "/api/v1/worlds/partitions/fork") {
      res.end(JSON.stringify({ ok: true, partition_transfer: { mode: "copy_on_read_snapshot_fork", payload_bytes_copied: 0 } }));
    } else if (req.url === "/api/v1/worlds/w1/media/index") {
      res.end(JSON.stringify({ ok: true, media_index: { world: "w1", spans_extracted: 4, morphic_states_ingested: 4 } }));
    } else if (req.url.startsWith("/api/v1/worlds/w1/media/inspect?")) {
      res.end(JSON.stringify({ ok: true, format: "gguf", span_count: 2 }));
    } else if (req.url.startsWith("/api/v1/worlds/w1/fs/stat-tree?")) {
      res.end(JSON.stringify({ ok: true, world: "w1", file_count: 12 }));
    } else if (req.url === "/api/v1/worlds/formats") {
      res.end(JSON.stringify({ ok: true, format_count: 100, formats: [{ format: "parquet" }, { format: "blender_bphys_openvdb" }] }));
    } else if (req.url === "/api/v1/dbsp/cdc-watchers/stats") {
      res.end(JSON.stringify({ ok: true, watched_table_count: 2 }));
    } else if (req.url === "/api/v1/index/range-filter/build") {
      res.end(JSON.stringify({ ok: true, name: "rf_ts", stats: { partition_count: 8, bits_per_key: 12.4 } }));
    } else if (req.url === "/api/v1/index/range-filter/probe") {
      res.end(JSON.stringify({ ok: true, name: "rf_ts", receipt: { may_contain: true, pruned_partitions: 7 } }));
    } else if (req.url === "/api/v1/world/binary-cas/domain-summary") {
      res.end(JSON.stringify({ ok: true, format_count: 100, domain_count: 30 }));
    } else if (req.url === "/api/v1/index/multidim-pgm/build") {
      res.end(JSON.stringify({ ok: true, name: "mpgm_ts", mpg1_wire_bytes: 512, stats: { leaf_segments: 3 } }));
    } else if (req.url === "/api/v1/index/multidim-pgm/query") {
      res.end(JSON.stringify({ ok: true, name: "mpgm_ts", result: { matched_rows: 16, sum_values: 320.0 } }));
    } else if (req.url === "/api/v1/index/fastlanes-cascade/scan") {
      res.end(JSON.stringify({ ok: true, handle: "jfl_ts", scan_receipt: { matched_rows: 32, compression_ratio: 14.2 } }));
    } else if (req.url === "/api/v1/worlds/media/inspect-protobuf-openvdb-ebpf") {
      res.end(JSON.stringify({ ok: true, format: "blender_bphys_openvdb", supported_format_catalog_count: 100 }));
    } else if (req.url === "/api/v1/index/flood/build") {
      res.end(JSON.stringify({ ok: true, name: "flood_ts", jfld_wire_bytes: 640, stats: { nonempty_cells: 8, sort_axis: 2 } }));
    } else if (req.url === "/api/v1/index/flood/query") {
      res.end(JSON.stringify({ ok: true, name: "flood_ts", result: { matched_rows: 16, sum_values: 320.0 } }));
    } else if (req.url === "/api/v1/index/jcol-v3/scan") {
      res.end(JSON.stringify({ ok: true, handle: "j3_ts", scan_receipt: { matched_rows: 32, segments_full_covered_o1: 1 } }));
    } else if (req.url === "/api/v1/worlds/media/inspect-quantum-cad-proteomics") {
      res.end(JSON.stringify({ ok: true, detected_format: "openqasm_qpy_quantum", supported_format_catalog_count: 100 }));
    } else if (req.url === "/api/v1/index/fastlanes/encode") {
      res.end(JSON.stringify({ ok: true, handle: "fl_qty", receipt: { compression_ratio_vs_i64: 6.4 } }));
    } else if (req.url === "/api/v1/index/fastlanes/scan") {
      res.end(JSON.stringify({ ok: true, handle: "fl_qty", receipt: { match_count: 128, blocks_skipped_o1: 1 } }));
    } else if (req.url === "/api/v1/dbsp/multi-join/sync") {
      res.end(JSON.stringify({ ok: true, session: "mjs1", receipt: { sync_mode: "cdc_zero_scan", max_abs_error_vs_full_join: 0.0 } }));
    } else if (req.url === "/api/v1/index/pgm/build") {
      res.end(JSON.stringify({ ok: true, name: "pgm_ts", stats: { leaf_segments: 4, model_bytes: 128 } }));
    } else if (req.url === "/api/v1/index/pgm/query") {
      res.end(JSON.stringify({ ok: true, name: "pgm_ts", result: { count: 64, exact_sum: 12800 } }));
    } else if (req.url === "/api/v1/dbsp/multi-join/checkpoint") {
      res.end(JSON.stringify({ ok: true, action: "save", session: "mjs1", receipt: { magic: "JMJD\\x01", rows_scanned_from_sql: 0 } }));
    } else if (req.url === "/api/v1/dbsp/multi-join/restore") {
      res.end(JSON.stringify({ ok: true, action: "restore", session: "mjs1", receipt: { magic: "JMJD\\x01", rows_scanned_from_sql: 0 } }));
    } else if (req.url === "/api/v1/index/dynamic-pgm/mutate") {
      res.end(JSON.stringify({ ok: true, name: "dpgm_ts", stats: { live_rows: 3, occupied_levels: 1 } }));
    } else if (req.url === "/api/v1/index/dynamic-pgm/query") {
      res.end(JSON.stringify({ ok: true, name: "dpgm_ts", result: { matched_rows: 2, sum_values: 40.0 } }));
    } else if (req.url === "/api/v1/dbsp/multi-join/delta-checkpoint") {
      res.end(JSON.stringify({ ok: true, action: "append", session: "mjs1", receipt: { mode: "delta_append", rows_scanned_from_sql: 0 } }));
    } else if (req.url === "/api/v1/sql/reg-vm/eval") {
      res.end(JSON.stringify({ ok: true, summary: { cse_hits: 1, peephole_fusions: 2, sums: [110.0] } }));
    } else if (req.url === "/api/v1/dbsp/join-delta/init") {
      res.end(JSON.stringify({ ok: true, session: "j1", receipt: { max_abs_error_vs_full_join: 0.0 } }));
    } else if (req.url === "/api/v1/dbsp/join-delta/apply") {
      res.end(JSON.stringify({ ok: true, session: "j1", receipt: { work_saved_ratio_est: 24.5, max_abs_error_vs_full_join: 0.0 } }));
    } else if (req.url === "/api/v1/dbsp/join-delta/sync-tables") {
      res.end(JSON.stringify({ ok: true, session: "js1", sync_receipt: { left_updated: 2, delta_receipt: { max_abs_error_vs_full_join: 0.0 } } }));
    } else if (req.url === "/api/v1/index/roaring/upsert") {
      res.end(JSON.stringify({ ok: true, name: "bm_a", stats: { cardinality: 1024, run_containers: 1 } }));
    } else if (req.url === "/api/v1/index/roaring/intersect") {
      res.end(JSON.stringify({ ok: true, receipt: { result_cardinality: 512, pairwise_jaccard_01: 0.5 } }));
    } else if (req.url === "/api/v1/semantic/abacus/calibrate") {
      res.end(JSON.stringify({ ok: true, session: "ab1", recommendation: { selected_arm_id: "rabitq_int8", energy_savings_vs_max_arm_ratio: 36.2 } }));
    } else if (req.url === "/api/v1/semantic/cascade") {
      res.end(JSON.stringify({ ok: true, receipt: { oracle_calls_saved_pct: 75.0 } }));
    } else if (req.url === "/api/v1/query/free_join") {
      res.end(JSON.stringify({ ok: true, receipt: { total_bag_multiplicity: 4, is_cyclic: true } }));
    } else if (req.url === "/api/v1/semantic/plan") {
      res.end(JSON.stringify({ ok: true, receipt: { pareto_frontier_size: 4, energy_savings_vs_naive_pct: 88.5 } }));
    } else if (req.url === "/api/v1/oltp/combiner-stats") {
      res.end(JSON.stringify({ ok: true, combiner: { waves_executed: 12, txns_coalesced_followers: 64 } }));
    } else if (req.url === "/api/v1/vector/acorn-rabitq/upsert") {
      res.end(JSON.stringify({ ok: true, index: "idx1", total_nodes: 1 }));
    } else if (req.url === "/api/v1/vector/acorn-rabitq/search") {
      res.end(JSON.stringify({ ok: true, index: "idx1", report: { filtered_nodes_skipped_zero_dist: 42 } }));
    } else if (req.url === "/api/v1/graphrag/ppr-incremental/init") {
      res.end(JSON.stringify({ ok: true, session: "s1", l1_error_vs_exact_power_iter: 1.2e-8 }));
    } else if (req.url === "/api/v1/graphrag/ppr-incremental/delta") {
      res.end(JSON.stringify({ ok: true, session: "s1", receipt: { work_saved_ratio: 18.4 } }));
    } else {
      res.end(JSON.stringify({ all_36_pillars_passed: true, total_certified_pillars: 36 }));
    }
  });
  await new Promise((resolve) => srv.listen(0, "127.0.0.1", resolve));
  const addr = srv.address();
  try {
    const db = connect(`http://127.0.0.1:${addr.port}`);
    const q = await db.query("SELECT 1 AS v");
    assert.equal(q.rows[0][0], 1);
    const wf = await db.forkWorld("w1");
    assert.equal(wf.ok, true);
    const sn = await db.snapshotWorld("w1", "/bin/agent.wasm", { tag: "cp1" });
    assert.equal(sn.snapshot_id, "snap-abc123");
    const rs = await db.resumeWorldSnapshot("w1", "snap-abc123");
    assert.equal(rs.receipt.resumed_from_snapshot, true);
    const df = await db.diffWorldSnapshots("snap-abc123", "snap-def456");
    assert.equal(df.diff.changed_bytes, 4);
    const vf = await db.verifyWorldSnapshot("snap-abc123", { replay: true });
    assert.equal(vf.verification.blake3_valid, true);
    assert.equal(vf.verification.replay_deterministic, true);
    const fo = await db.fanoutWorldSnapshot("snap-abc123", { count: 8, mergeInto: "main" });
    assert.equal(fo.fanout.branch_count, 8);
    assert.equal(fo.fanout.merged_count, 8);
    const tn = await db.tournamentWorldSnapshot("snap-abc123", "SELECT score FROM metrics", { count: 8, mergeInto: "main" });
    assert.equal(tn.tournament.winner_index, 3);
    assert.equal(tn.tournament.winner_merged, true);
    const tls = await db.listWorldTournaments();
    assert.equal(tls.tournaments.length, 1);
    const pr = await db.pruneWorldSnapshots({ keepLatest: 4 });
    assert.equal(pr.prune.pruned_count, 2);
    const si = await db.ingestScholarSeam("scholar_ask", { payload: { claims: [] } });
    assert.equal(si.report.ingested_new, 3);
    const sd = await db.distinguishScholar("entropy", { limit: 5 });
    assert.equal(sd.receipt.contradiction_dipoles[0].resolution_stance, "non_arbiter_preserved");
    const sr = await db.listDistinctionReceipts();
    assert.equal(sr.count, 1);
    const sv = await db.verifyDistinctionReceipt("d28443a10127");
    assert.equal(sv.valid, true);
    assert.equal(sv.non_arbiter, true);
    const sc = await db.scholarConformance();
    assert.equal(sc.self_verified, true);
    const sb = await db.listMorphicBasins();
    assert.equal(sb.active_basins, 2);
    const stv = await db.ingestScholarTvSeam({ film_id: "tv-01", cut: "90s" }, { world: "w1" });
    assert.equal(stv.ok, true);
    const sck = await db.checkpointScholar();
    assert.equal(sck.durable, true);
    const sst = await db.scholarStatus();
    assert.equal(sst.status.mitotic_splits_total, 256);
    const mc = await db.distinguishMorphicClaims("flux pinning", { topK: 4 });
    assert.equal(mc.non_arbiter, true);
    assert.equal(mc.footprint.hologram_bytes, 1280);
    const mcSnake = await db.distinguish_morphic_claims("flux pinning", { top_k: 4 });
    assert.equal(mcSnake.retracted_count, 1);
    const vp = await db.verifyPpdReceipt("d284", "aa".repeat(32));
    assert.equal(vp.verified, true);
    assert.equal(vp.provenance_label, "Signed Provenance · Self-Checked");
    const vpSnake = await db.verify_ppd_receipt("d284", "aa".repeat(32));
    assert.equal(vpSnake.jc_receipt, "scholar-jouledb-ppd/1");
    const cb = await db.putWorldChunkedBlob("w1", "/assets/hero.uasset", { contentUtf8: "UE5_ASSET_HEADER", logicalSize: 1048576 });
    assert.equal(cb.receipt.strategy, "fastcdc_64k");
    const rr = await db.readWorldBlobRange("w1", "/assets/hero.uasset", 0, 16);
    assert.equal(rr.logical_size, 1048576);
    const lk = await db.lockWorldAsset("w1", "/assets/hero.uasset");
    assert.equal(lk.lock.unmergeable, true);
    const pf = await db.forkPartitionCopyOnRead("tenant_a", "tenant_b");
    assert.equal(pf.partition_transfer.payload_bytes_copied, 0);
    const mi = await db.indexWorldMedia("w1", { pathPrefix: "/assets" });
    assert.equal(mi.media_index.spans_extracted, 4);
    const insp = await db.inspectWorldBinaryHeader("/models/m.gguf", "w1");
    assert.equal(insp.format, "gguf");
    const stree = await db.statWorldDirectoryTree("w1", "/assets");
    assert.equal(stree.file_count, 12);
    const fmts = await db.listWorldBinaryFormats();
    assert.equal(fmts.format_count, 100);
    const cas = await db.semanticLotusCascade("flux pinning", { candidates: [{ id: "1", text: "flux pinning" }] });
    assert.equal(cas.receipt.oracle_calls_saved_pct, 75.0);
    const fj = await db.freeJoin("edges(x,y); edges(y,z); edges(z,w); edges(w,x)", { relations: [{ name: "edges", rows: [[1, 2], [2, 3], [3, 4], [4, 1]] }] });
    assert.equal(fj.receipt.total_bag_multiplicity, 4);
    const pz = await db.semanticPalimpzestPlan({ query: "telemetry && fault", candidates: [{ id: "1", text: "telemetry fault" }] });
    assert.equal(pz.receipt.pareto_frontier_size, 4);
    const cs = await db.oltpCombinerStats();
    assert.equal(cs.combiner.txns_coalesced_followers, 64);
    const aru = await db.acornRabitqUpsert("idx1", [{ id: 7, vector: [1, 0, 0, 0], attrs: { tenant: "a" } }]);
    assert.equal(aru.total_nodes, 1);
    const ars = await db.acornRabitqSearch("idx1", [1, 0, 0, 0], { filter: "tenant=a" });
    assert.equal(ars.report.filtered_nodes_skipped_zero_dist, 42);
    const pi = await db.pprIncrementalInit("s1", [1, 2, 3], [[1, 2], [2, 3]], { "1": 1.0 });
    assert.ok(pi.l1_error_vs_exact_power_iter < 1e-6);
    const pd = await db.pprIncrementalDelta("s1", { addedEdges: [[3, 1]] });
    assert.ok(pd.receipt.work_saved_ratio > 10.0);
    const rvm = await db.regVmEval("disc=price*(1-discount); chg=price*(1-discount)*(1+tax)", { columns: { price: [100], discount: [0.1], tax: [0.2] } });
    assert.equal(rvm.summary.cse_hits, 1);
    const dji = await db.dbspJoinDeltaInit("j1", { initialLeft: [{ join_key: 1, group_key: 10, val: 5, weight: 1 }], initialRight: [{ join_key: 1, group_key: 10, val: 2, weight: 1 }] });
    assert.equal(dji.receipt.max_abs_error_vs_full_join, 0.0);
    const dja = await db.dbspJoinDeltaApply("j1", { deltaLeft: [{ join_key: 1, group_key: 10, val: 3, weight: 1 }] });
    assert.ok(dja.receipt.work_saved_ratio_est > 10.0);
    const abc = await db.abacusCalibrate("ab1", { arms: [{ arm_id: "rabitq_int8", prior_quality: 0.92, prior_joules: 0.002, prior_cost_usd: 1e-6 }] });
    assert.equal(abc.recommendation.selected_arm_id, "rabitq_int8");
    const djs = await db.dbspJoinSyncTables("js1", { leftTable: "orders", leftIdCol: "id", leftJoinCol: "cust_id", leftGroupCol: "region", leftMeasureCol: "amount", rightTable: "customers", rightIdCol: "id", rightJoinCol: "id", rightGroupCol: "region", rightMeasureCol: "tier" });
    assert.equal(djs.sync_receipt.delta_receipt.max_abs_error_vs_full_join, 0.0);
    const rup = await db.roaringUpsert("bm_a", { ranges: [[1, 1024]] });
    assert.equal(rup.stats.run_containers, 1);
    const rin = await db.roaringIntersect(["bm_a", "bm_b"]);
    assert.equal(rin.receipt.result_cardinality, 512);
    const cdc = await db.dbspCdcWatcherStats();
    assert.equal(cdc.watched_table_count, 2);
    const rfb = await db.rangeFilterBuild("rf_ts", { spec: "100..500:5", partitionRows: 64 });
    assert.equal(rfb.stats.partition_count, 8);
    const rfp = await db.rangeFilterProbe("rf_ts", 120, 130);
    assert.equal(rfp.receipt.pruned_partitions, 7);
    const dom = await db.binaryCasDomainSummary();
    assert.equal(dom.format_count, 100);
    const fle = await db.fastlanesEncode("fl_qty", { spec: "1..2048:1" });
    assert.ok(fle.receipt.compression_ratio_vs_i64 > 4.0);
    const fls = await db.fastlanesScan("fl_qty", 100, 227);
    assert.equal(fls.receipt.match_count, 128);
    const dms = await db.dbspMultiJoinSync("mjs1", [{ table: "customers", id_col: "id", in_join_col: "id", out_join_col: "id", group_col: "region", measure_col: "tier" }, { table: "orders", id_col: "id", in_join_col: "cust_id", out_join_col: "id", group_col: "region", measure_col: "amount" }]);
    assert.equal(dms.receipt.max_abs_error_vs_full_join, 0.0);
    const pgb = await db.pgmBuild("pgm_ts", { epsilon: 16, keys: [10, 20, 30, 40] });
    assert.equal(pgb.stats.leaf_segments, 4);
    const pgq = await db.pgmQuery("pgm_ts", 15, 35);
    assert.equal(pgq.result.count, 64);
    const dck = await db.dbspMultiJoinCheckpoint("mjs1");
    assert.equal(dck.receipt.rows_scanned_from_sql, 0);
    const drs = await db.dbspMultiJoinRestore("mjs1");
    assert.equal(drs.receipt.rows_scanned_from_sql, 0);
    const dpm = await db.dynamicPgmMutate("dpgm_ts", { op: "upsert", pairs: [[10, 15.0], [20, 25.0]] });
    assert.equal(dpm.stats.live_rows, 3);
    const dpq = await db.dynamicPgmQuery("dpgm_ts", 10, 25);
    assert.equal(dpq.result.matched_rows, 2);
    const dld = await db.dbspMultiJoinDeltaCheckpoint("mjs1", { action: "append" });
    assert.equal(dld.receipt.mode, "delta_append");
    const mpb = await db.multidimPgmBuild("mpgm_ts", { epsilon: 32, points: [[1, 2, 3, 10.0]] });
    assert.equal(mpb.stats.leaf_segments, 3);
    const mpq = await db.multidimPgmQuery("mpgm_ts", 0, 10, 0, 10, 0, 10);
    assert.equal(mpq.result.matched_rows, 16);
    const jfl = await db.fastlanesCascadeScan("jfl_ts", { values: [7, 7, 7, 8], lo: 7, hi: 7 });
    assert.equal(jfl.scan_receipt.matched_rows, 32);
    const vdb = await db.inspectProtobufOpenvdbEbpfSpans("/sim/smoke.vdb", { world: "w1" });
    assert.equal(vdb.supported_format_catalog_count, 100);
    const flb = await db.floodBuild("flood_ts", { gridBins0: 8, gridBins1: 8, epsilon: 32, points: [[1, 2, 3, 10.0]] });
    assert.equal(flb.stats.nonempty_cells, 8);
    const flq = await db.floodQuery("flood_ts", 0, 10, 0, 10, 0, 10);
    assert.equal(flq.result.matched_rows, 16);
    const j3 = await db.jcolV3Scan("j3_ts", { values: [7, 7, 7, 8], lo: 7, hi: 7 });
    assert.equal(j3.scan_receipt.matched_rows, 32);
    const qpy = await db.inspectQuantumCadProteomicsSpans("/quantum/bell.qpy", { world: "w1" });
    assert.equal(qpy.supported_format_catalog_count, 100);
    const p = await db.powerhouseSuite();
    assert.equal(p.all_36_pillars_passed, true);
  } finally {
    srv.close();
  }
});
