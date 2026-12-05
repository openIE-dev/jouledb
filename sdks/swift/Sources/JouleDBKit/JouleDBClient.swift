import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// Official Swift async/await client for JouleDB v0.44.0 (macOS, iOS, iPadOS, tvOS, visionOS, Linux).
public actor JouleDBClient {
    public static let version = "0.44.0"
    private let baseURL: URL
    private let token: String?

    public init(url: String = "http://127.0.0.1:8080", token: String? = nil) throws {
        let trimmed = url.hasSuffix("/") ? String(url.dropLast()) : url
        guard let parsed = URL(string: trimmed) else {
            throw URLError(.badURL)
        }
        self.baseURL = parsed
        self.token = token
    }

    public func query(_ sql: String) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/query", body: ["sql": sql])
    }

    public func migrateCertify() async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/migrate/certify", body: [:])
    }

    public func trustAudit() async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/trust/compliance_audit", body: [:])
    }

    public func powerhouseSuite() async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/bench/v1_powerhouse", body: [:])
    }

    public func forkWorld(name: String, parent: String = "main") async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/worlds/fork", body: ["name": name, "parent": parent])
    }

    public func listWorldTournaments() async throws -> [String: Any] {
        try await getJSON(path: "/api/v1/worlds/tournaments")
    }

    public func ingestScholarSeam(seam: String, payload: [String: Any]? = nil, rawText: String? = nil) async throws -> [String: Any] {
        var body: [String: Any] = ["seam": seam]
        if let payload = payload { body["payload"] = payload }
        if let rawText = rawText { body["raw_text"] = rawText }
        return try await postJSON(path: "/api/v1/scholar/ingest", body: body)
    }

    public func distinguishScholar(_ queryText: String, limit: Int = 8) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/scholar/distinguish", body: ["query_text": queryText, "limit": limit])
    }

    public func verifyDistinctionReceipt(coseSign1Hex: String, verifyingKeyHex: String? = nil) async throws -> [String: Any] {
        var body: [String: Any] = ["cose_sign1_hex": coseSign1Hex]
        if let verifyingKeyHex = verifyingKeyHex { body["verifying_key_hex"] = verifyingKeyHex }
        return try await postJSON(path: "/api/v1/scholar/verify", body: body)
    }

    public func scholarConformance() async throws -> [String: Any] {
        try await getJSON(path: "/api/v1/scholar/conformance")
    }

    public func listDistinctionReceipts() async throws -> [String: Any] {
        try await getJSON(path: "/api/v1/scholar/receipts")
    }

    public func listMorphicBasins() async throws -> [String: Any] {
        try await getJSON(path: "/api/v1/scholar/basins")
    }

    public func ingestScholarTvSeam(payload: [String: Any], world: String? = nil) async throws -> [String: Any] {
        var body: [String: Any] = ["seam": "openie_tv", "payload": payload]
        if let world = world { body["world"] = world }
        return try await postJSON(path: "/api/v1/scholar/ingest", body: body)
    }

    public func checkpointScholar() async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/scholar/checkpoint", body: [:])
    }

    public func scholarStatus() async throws -> [String: Any] {
        try await getJSON(path: "/api/v1/scholar/status")
    }

    public func putWorldChunkedBlob(world: String, path: String, contentBase64: String? = nil, contentUTF8: String? = nil, logicalSize: UInt64? = nil, strategy: String = "fastcdc") async throws -> [String: Any] {
        var body: [String: Any] = ["path": path, "strategy": strategy]
        if let contentBase64 = contentBase64 { body["content_base64"] = contentBase64 }
        if let contentUTF8 = contentUTF8 { body["content_utf8"] = contentUTF8 }
        if let logicalSize = logicalSize { body["logical_size"] = logicalSize }
        let w = world.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? world
        return try await postJSON(path: "/api/v1/worlds/\(w)/blobs", body: body)
    }

    public func readWorldBlobRange(world: String, path: String, offset: UInt64 = 0, len: Int = 4096) async throws -> [String: Any] {
        let w = world.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? world
        let p = path.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? path
        return try await getJSON(path: "/api/v1/worlds/\(w)/blobs/range?path=\(p)&offset=\(offset)&len=\(len)")
    }

    public func lockWorldAsset(world: String, path: String, actor: String = "swift-visionos") async throws -> [String: Any] {
        let w = world.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? world
        return try await postJSON(path: "/api/v1/worlds/\(w)/locks", body: ["path": path, "actor": actor])
    }

    public func obliterateWorldAsset(world: String, selector: String, dryRun: Bool = false, force: Bool = false) async throws -> [String: Any] {
        let w = world.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? world
        return try await postJSON(path: "/api/v1/worlds/\(w)/obliterate", body: ["selector": selector, "dry_run": dryRun, "force": force])
    }

    public func forkPartitionCopyOnRead(srcPartition: String, dstPartition: String) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/worlds/partitions/fork", body: ["src_partition": srcPartition, "dst_partition": dstPartition])
    }

    public func indexWorldMedia(world: String = "main", pathPrefix: String = "/", audioWindowMs: UInt64 = 1000) async throws -> [String: Any] {
        let w = world.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? world
        return try await postJSON(path: "/api/v1/worlds/\(w)/media/index", body: ["path_prefix": pathPrefix, "audio_window_ms": audioWindowMs, "ingest_morphic": true])
    }

    public func listWorldMediaSpans(world: String = "main") async throws -> [String: Any] {
        let w = world.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? world
        return try await getJSON(path: "/api/v1/worlds/\(w)/media/spans")
    }

    public func inspectWorldBinaryHeader(path: String, world: String = "main") async throws -> [String: Any] {
        let w = world.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? world
        let p = path.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? path
        return try await getJSON(path: "/api/v1/worlds/\(w)/media/inspect?path=\(p)")
    }

    public func statWorldDirectoryTree(world: String = "main", prefix: String = "/") async throws -> [String: Any] {
        let w = world.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? world
        let pfx = prefix.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? prefix
        return try await getJSON(path: "/api/v1/worlds/\(w)/fs/stat-tree?prefix=\(pfx)")
    }

    public func listWorldBinaryFormats() async throws -> [String: Any] {
        try await getJSON(path: "/api/v1/worlds/formats")
    }

    public func semanticLotusCascade(table: String, column: String = "body", query: String, tauLow: Double = 0.18, tauHigh: Double = 0.68, topK: Int = 16) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/semantic/cascade", body: [
            "table": table,
            "column": column,
            "query": query,
            "tau_low": tauLow,
            "tau_high": tauHigh,
            "top_k": topK,
        ])
    }

    public func freeJoin(spec: String, maxRows: Int = 1000) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/query/free_join", body: [
            "spec": spec,
            "max_rows": maxRows,
        ])
    }

    public func semanticPalimpzestPlan(table: String, column: String = "body", query: String, policy: String = "balanced_pareto", minQuality: Double = 0.90, topK: Int = 25) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/semantic/plan", body: [
            "table": table,
            "column": column,
            "query": query,
            "policy": policy,
            "min_quality": minQuality,
            "top_k": topK,
        ])
    }

    public func oltpCombinerStats() async throws -> [String: Any] {
        try await getJSON(path: "/api/v1/oltp/combiner-stats")
    }

    public func acornRabitqUpsert(index: String, nodes: [[String: Any]], exBits: Int = 2) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/vector/acorn-rabitq/upsert", body: [
            "index": index,
            "ex_bits": exBits,
            "nodes": nodes,
        ])
    }

    public func acornRabitqSearch(index: String, query: [Double], filter: String? = nil, topK: Int = 10) async throws -> [String: Any] {
        var payload: [String: Any] = [
            "index": index,
            "query": query,
            "top_k": topK,
        ]
        if let f = filter {
            payload["filter"] = f
        }
        return try await postJSON(path: "/api/v1/vector/acorn-rabitq/search", body: payload)
    }

    public func pprIncrementalInit(session: String, nodes: [UInt64], edges: [[UInt64]], seedWeights: [String: Double], damping: Double = 0.85, topK: Int = 10) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/graphrag/ppr-incremental/init", body: [
            "session": session,
            "nodes": nodes,
            "edges": edges,
            "seed_weights": seedWeights,
            "damping": damping,
            "top_k": topK,
        ])
    }

    public func pprIncrementalDelta(session: String, addedEdges: [[UInt64]] = [], removedEdges: [[UInt64]] = [], topK: Int = 10) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/graphrag/ppr-incremental/delta", body: [
            "session": session,
            "added_edges": addedEdges,
            "removed_edges": removedEdges,
            "top_k": topK,
        ])
    }

    public func regVmEval(expressions: String, columns: [String: [Double]] = [:], filters: String? = nil, table: String? = nil) async throws -> [String: Any] {
        var payload: [String: Any] = [
            "expressions": expressions,
            "columns": columns,
        ]
        if let f = filters { payload["filters"] = f }
        if let t = table { payload["table"] = t }
        return try await postJSON(path: "/api/v1/sql/reg-vm/eval", body: payload)
    }

    public func dbspJoinDeltaInit(session: String, initialLeft: [[String: Any]] = [], initialRight: [[String: Any]] = [], measureOp: String = "product", verifyExact: Bool = true) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/dbsp/join-delta/init", body: [
            "session": session,
            "measure_op": measureOp,
            "initial_left": initialLeft,
            "initial_right": initialRight,
            "verify_exact": verifyExact,
        ])
    }

    public func dbspJoinDeltaApply(session: String, deltaLeft: [[String: Any]] = [], deltaRight: [[String: Any]] = [], verifyExact: Bool = true) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/dbsp/join-delta/apply", body: [
            "session": session,
            "delta_left": deltaLeft,
            "delta_right": deltaRight,
            "verify_exact": verifyExact,
        ])
    }

    public func abacusCalibrate(session: String, arms: [[String: Any]] = [], observations: [[String: Any]] = [], minQuality: Double = 0.85) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/semantic/abacus/calibrate", body: [
            "session": session,
            "arms": arms,
            "observations": observations,
            "min_quality": minQuality,
        ])
    }

    public func dbspJoinSyncTables(session: String, leftTable: String, leftIdCol: String, leftJoinCol: String, leftGroupCol: String, leftMeasureCol: String, rightTable: String, rightIdCol: String, rightJoinCol: String, rightGroupCol: String, rightMeasureCol: String, measureOp: String = "product", verifyExact: Bool = true) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/dbsp/join-delta/sync-tables", body: [
            "session": session,
            "left_table": leftTable,
            "left_id_col": leftIdCol,
            "left_join_col": leftJoinCol,
            "left_group_col": leftGroupCol,
            "left_measure_col": leftMeasureCol,
            "right_table": rightTable,
            "right_id_col": rightIdCol,
            "right_join_col": rightJoinCol,
            "right_group_col": rightGroupCol,
            "right_measure_col": rightMeasureCol,
            "measure_op": measureOp,
            "verify_exact": verifyExact,
        ])
    }

    public func roaringUpsert(name: String, ids: [UInt32] = [], ranges: [[UInt32]] = [], replace: Bool = false) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/index/roaring/upsert", body: [
            "name": name,
            "ids": ids,
            "ranges": ranges,
            "replace": replace,
        ])
    }

    public func roaringIntersect(bitmaps: [String], excludeBitmaps: [String] = [], op: String = "and", sampleLimit: Int = 32) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/index/roaring/intersect", body: [
            "bitmaps": bitmaps,
            "exclude_bitmaps": excludeBitmaps,
            "op": op,
            "sample_limit": sampleLimit,
        ])
    }

    public func dbspCdcWatcherStats() async throws -> [String: Any] {
        try await getJSON(path: "/api/v1/dbsp/cdc-watchers/stats")
    }

    public func rangeFilterBuild(name: String, keys: [Int64] = [], spec: String? = nil, partitionRows: Int = 0, resolutionBits: Int = 10) async throws -> [String: Any] {
        var payload: [String: Any] = [
            "name": name,
            "keys": keys,
            "partition_rows": partitionRows,
            "resolution_bits": resolutionBits,
        ]
        if let spec = spec {
            payload["spec"] = spec
        }
        return try await postJSON(path: "/api/v1/index/range-filter/build", body: payload)
    }

    public func rangeFilterProbe(name: String, lo: Int64, hi: Int64) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/index/range-filter/probe", body: [
            "name": name,
            "lo": lo,
            "hi": hi,
        ])
    }

    public func binaryCasDomainSummary() async throws -> [String: Any] {
        try await getJSON(path: "/api/v1/world/binary-cas/domain-summary")
    }

    public func fastLanesEncode(handle: String, values: [Int64] = [], spec: String? = nil) async throws -> [String: Any] {
        var payload: [String: Any] = ["handle": handle, "values": values]
        if let spec = spec {
            payload["spec"] = spec
        }
        return try await postJSON(path: "/api/v1/index/fastlanes/encode", body: payload)
    }

    public func fastLanesScan(handle: String, lo: Int64, hi: Int64) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/index/fastlanes/scan", body: ["handle": handle, "lo": lo, "hi": hi])
    }

    public func dbspMultiJoinSync(session: String, specs: [[String: Any]], groupTableIdx: Int = 0, measureOp: String = "product", verifyExact: Bool = true) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/dbsp/multi-join/sync", body: [
            "session": session,
            "specs": specs,
            "group_table_idx": groupTableIdx,
            "measure_op": measureOp,
            "verify_exact": verifyExact,
        ])
    }

    public func pgmBuild(name: String, epsilon: Int = 64, keys: [Int64] = []) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/index/pgm/build", body: [
            "name": name,
            "epsilon": epsilon,
            "keys": keys,
        ])
    }

    public func pgmQuery(name: String, lo: Int64, hi: Int64) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/index/pgm/query", body: ["name": name, "lo": lo, "hi": hi])
    }

    public func dbspMultiJoinCheckpoint(session: String, path: String? = nil) async throws -> [String: Any] {
        var payload: [String: Any] = ["session": session]
        if let path = path {
            payload["path"] = path
        }
        return try await postJSON(path: "/api/v1/dbsp/multi-join/checkpoint", body: payload)
    }

    public func dbspMultiJoinRestore(session: String, path: String? = nil) async throws -> [String: Any] {
        var payload: [String: Any] = ["session": session]
        if let path = path {
            payload["path"] = path
        }
        return try await postJSON(path: "/api/v1/dbsp/multi-join/restore", body: payload)
    }

    public func dynamicPgmMutate(name: String, op: String = "upsert", epsilon: Int = 32, pairs: [[Double]] = [], keys: [Int64] = []) async throws -> [String: Any] {
        let formattedPairs: [[Any]] = pairs.compactMap { pair in
            guard pair.count >= 2 else { return nil }
            return [Int64(pair[0]), pair[1]]
        }
        return try await postJSON(path: "/api/v1/index/dynamic-pgm/mutate", body: [
            "name": name,
            "op": op,
            "epsilon": epsilon,
            "pairs": formattedPairs,
            "keys": keys,
        ])
    }

    public func dynamicPgmQuery(name: String, lo: Int64, hi: Int64) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/index/dynamic-pgm/query", body: ["name": name, "lo": lo, "hi": hi])
    }

    public func dbspMultiJoinDeltaCheckpoint(session: String, action: String = "append", basePath: String? = nil, deltaPath: String? = nil, maxDeltaFrames: Int = 16, forceCompact: Bool = false) async throws -> [String: Any] {
        var payload: [String: Any] = [
            "session": session,
            "action": action,
            "max_delta_frames": maxDeltaFrames,
            "force_compact": forceCompact,
        ]
        if let basePath = basePath { payload["base_path"] = basePath }
        if let deltaPath = deltaPath { payload["delta_path"] = deltaPath }
        return try await postJSON(path: "/api/v1/dbsp/multi-join/delta-checkpoint", body: payload)
    }

    public func multidimPgmBuild(name: String, epsilon: Int = 64, points: [[Double]] = []) async throws -> [String: Any] {
        let formattedPoints: [[Any]] = points.compactMap { pt in
            guard pt.count >= 3 else { return nil }
            let val = pt.count >= 4 ? pt[3] : 1.0
            return [Int64(pt[0]), Int64(pt[1]), Int64(pt[2]), val]
        }
        return try await postJSON(path: "/api/v1/index/multidim-pgm/build", body: [
            "name": name,
            "epsilon": epsilon,
            "points": formattedPoints,
        ])
    }

    public func multidimPgmQuery(name: String, xLo: Int64, xHi: Int64, yLo: Int64, yHi: Int64, zLo: Int64, zHi: Int64) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/index/multidim-pgm/query", body: [
            "name": name,
            "x_lo": xLo,
            "x_hi": xHi,
            "y_lo": yLo,
            "y_hi": yHi,
            "z_lo": zLo,
            "z_hi": zHi,
        ])
    }

    public func fastlanesCascadeScan(handle: String, action: String = "encode_and_scan", values: [Int64] = [], lo: Int64 = 0, hi: Int64 = 0) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/index/fastlanes-cascade/scan", body: [
            "handle": handle,
            "action": action,
            "values": values,
            "lo": lo,
            "hi": hi,
        ])
    }

    public func inspectProtobufOpenvdbEbpfSpans(path: String, world: String = "main", maxSpans: Int = 64) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/worlds/media/inspect-protobuf-openvdb-ebpf", body: [
            "world": world,
            "path": path,
            "max_spans": maxSpans,
        ])
    }

    public func floodBuild(name: String, gridBins0: Int = 16, gridBins1: Int = 16, epsilon: Int = 32, points: [[Double]] = []) async throws -> [String: Any] {
        let formattedPoints: [[Any]] = points.compactMap { pt in
            guard pt.count >= 3 else { return nil }
            let val = pt.count >= 4 ? pt[3] : 1.0
            return [Int64(pt[0]), Int64(pt[1]), Int64(pt[2]), val]
        }
        return try await postJSON(path: "/api/v1/index/flood/build", body: [
            "name": name,
            "grid_bins_0": gridBins0,
            "grid_bins_1": gridBins1,
            "epsilon": epsilon,
            "points": formattedPoints,
        ])
    }

    public func floodQuery(name: String, xLo: Int64, xHi: Int64, yLo: Int64, yHi: Int64, zLo: Int64, zHi: Int64) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/index/flood/query", body: [
            "name": name,
            "x_lo": xLo,
            "x_hi": xHi,
            "y_lo": yLo,
            "y_hi": yHi,
            "z_lo": zLo,
            "z_hi": zHi,
        ])
    }

    public func jcolV3Scan(handle: String, action: String = "encode_and_scan", values: [Int64] = [], segRows: Int = 16384, lo: Int64 = 0, hi: Int64 = 0) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/index/jcol-v3/scan", body: [
            "handle": handle,
            "action": action,
            "values": values,
            "seg_rows": segRows,
            "lo": lo,
            "hi": hi,
        ])
    }

    public func inspectQuantumCadProteomicsSpans(path: String, world: String = "main", maxSpans: Int = 64) async throws -> [String: Any] {
        try await postJSON(path: "/api/v1/worlds/media/inspect-quantum-cad-proteomics", body: [
            "world": world,
            "path": path,
            "max_spans": maxSpans,
        ])
    }

    private func getJSON(path: String) async throws -> [String: Any] {
        guard let endpoint = URL(string: baseURL.absoluteString + path) else {
            throw URLError(.badURL)
        }
        var req = URLRequest(url: endpoint)
        req.httpMethod = "GET"
        req.setValue("application/json", forHTTPHeaderField: "Accept")
        if let token = token {
            req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        let (data, resp) = try await URLSession.shared.data(for: req)
        if let httpResp = resp as? HTTPURLResponse, httpResp.statusCode >= 400 {
            throw URLError(.badServerResponse)
        }
        let decoded = try JSONSerialization.jsonObject(with: data)
        return (decoded as? [String: Any]) ?? [:]
    }

    private func postJSON(path: String, body: [String: Any]) async throws -> [String: Any] {
        guard let endpoint = URL(string: baseURL.absoluteString + path) else {
            throw URLError(.badURL)
        }
        var req = URLRequest(url: endpoint)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if let token = token {
            req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        req.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (data, resp) = try await URLSession.shared.data(for: req)
        if let httpResp = resp as? HTTPURLResponse, httpResp.statusCode >= 400 {
            throw URLError(.badServerResponse)
        }
        let decoded = try JSONSerialization.jsonObject(with: data)
        return (decoded as? [String: Any]) ?? [:]
    }
}
