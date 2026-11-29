import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { connect, VERSION } from "../index.mjs";

test("@openie/jouledb v0.24.0 client query, world snapshots & powerhouse roundtrip", async () => {
  assert.equal(VERSION, "0.24.0");
  const liveUrl = process.env.JOULEDB_URL;
  if (liveUrl) {
    const db = connect(liveUrl);
    const q = await db.query("SELECT 42 AS answer");
    assert.equal(q.rows[0][0], 42);
    const p = await db.powerhouseSuite();
    assert.equal(p.all_36_pillars_passed, true);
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
    const p = await db.powerhouseSuite();
    assert.equal(p.all_36_pillars_passed, true);
  } finally {
    srv.close();
  }
});
