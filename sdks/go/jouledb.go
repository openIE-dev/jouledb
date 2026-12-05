// Package jouledb provides the official zero-dependency Go SDK for JouleDB v0.44.0.
package jouledb

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

const Version = "0.44.0"

// Client connects to a JouleDB v0.44.0 server over HTTP/JSON.
type Client struct {
	BaseURL    string
	Token      string
	HTTPClient *http.Client
}

// QueryResponse holds columns, rows, and verifiable energy telemetry.
type QueryResponse struct {
	Columns         []string        `json:"columns"`
	Rows            [][]any         `json:"rows"`
	AffectedRows    *uint64         `json:"affected_rows,omitempty"`
	ExecutionTimeMs uint64          `json:"execution_time_ms"`
	EnergyJoules    *float64        `json:"energy_joules,omitempty"`
	DeviceTarget    string          `json:"device_target,omitempty"`
	EnergyReceipt   json.RawMessage `json:"energy_receipt,omitempty"`
}

// NewClient constructs a JouleDB Go client.
func NewClient(baseURL string, token string) *Client {
	return &Client{
		BaseURL: strings.TrimRight(baseURL, "/"),
		Token:   token,
		HTTPClient: &http.Client{
			Timeout: 60 * time.Second,
		},
	}
}

func (c *Client) doJSON(ctx context.Context, method, path string, reqBody any, out any) error {
	var reader io.Reader
	if reqBody != nil {
		buf, err := json.Marshal(reqBody)
		if err != nil {
			return err
		}
		reader = bytes.NewReader(buf)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.BaseURL+path, reader)
	if err != nil {
		return err
	}
	if reqBody != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if c.Token != "" {
		req.Header.Set("Authorization", "Bearer "+c.Token)
	}
	resp, err := c.HTTPClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return err
	}
	if resp.StatusCode >= 400 {
		return fmt.Errorf("jouledb HTTP %d: %s", resp.StatusCode, string(raw))
	}
	return json.Unmarshal(raw, out)
}

// Query executes a SQL statement and returns rows + energy telemetry.
func (c *Client) Query(ctx context.Context, sql string) (*QueryResponse, error) {
	var out QueryResponse
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/query", map[string]any{"sql": sql}, &out)
	return &out, err
}

// MigrateCertify runs the zero-downtime polyglot migration & shadow-traffic parity suite.
func (c *Client) MigrateCertify(ctx context.Context) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/migrate/certify", map[string]any{}, &out)
	return out, err
}

// TrustAudit executes continuous SOC2/HIPAA/GDPR/SEC17a4/FedRAMP-MLS compliance checks.
func (c *Client) TrustAudit(ctx context.Context) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/trust/compliance_audit", map[string]any{}, &out)
	return out, err
}

// PowerhouseSuite executes the 6 fast in-process subsystem smoke checks (`jouledb self-check`).
func (c *Client) PowerhouseSuite(ctx context.Context) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/bench/v1_powerhouse", map[string]any{}, &out)
	return out, err
}

// ForkWorld forks an O(1) Copy-on-Write WorldCommit workspace unifying VFS, SQL, FinancialLedger, and OpLog.
func (c *Client) ForkWorld(ctx context.Context, name string, parent string) (map[string]any, error) {
	if parent == "" {
		parent = "main"
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/worlds/fork", map[string]any{
		"name":   name,
		"parent": parent,
	}, &out)
	return out, err
}

// ListWorldTournaments returns immutable BLAKE3-attested counterfactual WorldCommit snapshot tournament receipts.
func (c *Client) ListWorldTournaments(ctx context.Context) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodGet, "/api/v1/worlds/tournaments", nil, &out)
	return out, err
}

// IngestScholarSeam ingests Scholar /api/ask JSON, Podcasting 2.0 RSS XML, WebVTT cues, or Bilibili subtitle JSON.
func (c *Client) IngestScholarSeam(ctx context.Context, seam string, payload any, rawText string) (map[string]any, error) {
	body := map[string]any{"seam": seam}
	if payload != nil {
		body["payload"] = payload
	}
	if rawText != "" {
		body["raw_text"] = rawText
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/scholar/ingest", body, &out)
	return out, err
}

// DistinguishScholar executes a metered 4-axis Morphic Distinction query and emits an RFC 9052 COSE_Sign1 envelope.
func (c *Client) DistinguishScholar(ctx context.Context, queryText string, limit int) (map[string]any, error) {
	if limit <= 0 {
		limit = 8
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/scholar/distinguish", map[string]any{
		"query_text": queryText,
		"limit":      limit,
	}, &out)
	return out, err
}

// VerifyDistinctionReceipt verifies an RFC 9052 COSE_Sign1 (Ed25519, scholar-jouledb-ppd/1) receipt envelope.
func (c *Client) VerifyDistinctionReceipt(ctx context.Context, coseSign1Hex string, verifyingKeyHex string) (map[string]any, error) {
	body := map[string]any{"cose_sign1_hex": coseSign1Hex}
	if verifyingKeyHex != "" {
		body["verifying_key_hex"] = verifyingKeyHex
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/scholar/verify", body, &out)
	return out, err
}

// ScholarConformance fetches and self-verifies the cross-repo scholar-jouledb-ppd/1 golden conformance vector.
func (c *Client) ScholarConformance(ctx context.Context) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodGet, "/api/v1/scholar/conformance", nil, &out)
	return out, err
}

// ListDistinctionReceipts lists Merkle-chained PricePerDistinctionReceipts and COSE_Sign1 envelopes.
func (c *Client) ListDistinctionReceipts(ctx context.Context) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodGet, "/api/v1/scholar/receipts", nil, &out)
	return out, err
}

// ListMorphicBasins inspects plastic DeformableAttractorStore basins, well depths, and frustration indices.
func (c *Client) ListMorphicBasins(ctx context.Context) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodGet, "/api/v1/scholar/basins", nil, &out)
	return out, err
}

// IngestScholarTvSeam ingests OpenIE Research TV (WAI-1) accessible film cuts (WCAG 2.2 AA, EU AI Act Art. 50, AD, Braille HTML).
func (c *Client) IngestScholarTvSeam(ctx context.Context, payload any, world string) (map[string]any, error) {
	body := map[string]any{"seam": "openie_tv", "payload": payload}
	if world != "" {
		body["world"] = world
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/scholar/ingest", body, &out)
	return out, err
}

// CheckpointScholar atomically persists all DeformableAttractorStore states & holograms into a BLAKE3-verified JMS1 NVMe snapshot.
func (c *Client) CheckpointScholar(ctx context.Context) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/scholar/checkpoint", map[string]any{}, &out)
	return out, err
}

// ScholarStatus inspects durable JMS1 snapshot status, mitotic sub-basin division counts, and 5th-sort morphic_state_root_hex.
func (c *Client) ScholarStatus(ctx context.Context) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodGet, "/api/v1/scholar/status", nil, &out)
	return out, err
}

// PutWorldChunkedBlob ingests a FastCDC / Fixed-chunk binary or zero-Hole sparse blob into WorldCommit CAS.
func (c *Client) PutWorldChunkedBlob(ctx context.Context, world, path, contentUTF8, contentBase64 string, logicalSize uint64, strategy string) (map[string]any, error) {
	if strategy == "" {
		strategy = "fastcdc"
	}
	body := map[string]any{
		"path":     path,
		"strategy": strategy,
	}
	if contentUTF8 != "" {
		body["content_utf8"] = contentUTF8
	}
	if contentBase64 != "" {
		body["content_base64"] = contentBase64
	}
	if logicalSize > 0 {
		body["logical_size"] = logicalSize
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/worlds/"+url.PathEscape(world)+"/blobs", body, &out)
	return out, err
}

// ReadWorldBlobRange executes an O(log N) sparse byte-range read without materializing untouched chunks or zero Holes.
func (c *Client) ReadWorldBlobRange(ctx context.Context, world, path string, offset uint64, length int) (map[string]any, error) {
	q := fmt.Sprintf("?path=%s&offset=%d&len=%d", url.QueryEscape(path), offset, length)
	var out map[string]any
	err := c.doJSON(ctx, http.MethodGet, "/api/v1/worlds/"+url.PathEscape(world)+"/blobs/range"+q, nil, &out)
	return out, err
}

// LockWorldAsset acquires a causal SuccessorLock (LEP 2026-06-19 ChainLatest check) on an unmergeable binary asset.
func (c *Client) LockWorldAsset(ctx context.Context, world, path, actor string) (map[string]any, error) {
	if actor == "" {
		actor = "go-sdk"
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/worlds/"+url.PathEscape(world)+"/locks", map[string]any{
		"path":  path,
		"actor": actor,
	}, &out)
	return out, err
}

// ObliterateWorldAsset executes crash-safe two-phase GDPR / secret fragment OBLITERATE.
func (c *Client) ObliterateWorldAsset(ctx context.Context, world, selector string, dryRun, force bool) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/worlds/"+url.PathEscape(world)+"/obliterate", map[string]any{
		"selector": selector,
		"dry_run":  dryRun,
		"force":    force,
	}, &out)
	return out, err
}

// ForkPartitionCopyOnRead executes an O(1) snapshot-isolated Copy-on-Read 16-byte multi-tenant Partition fork.
func (c *Client) ForkPartitionCopyOnRead(ctx context.Context, srcPartition, dstPartition string) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/worlds/partitions/fork", map[string]any{
		"src_partition": srcPartition,
		"dst_partition": dstPartition,
	}, &out)
	return out, err
}

// IndexWorldMedia zero-tag indexes binary WAV/PCM, PPM/BMP/PNG, GLB/OBJ 3D meshes, and .safetensors in WorldCommit CAS.
func (c *Client) IndexWorldMedia(ctx context.Context, world, pathPrefix string, audioWindowMs uint64) (map[string]any, error) {
	if world == "" {
		world = "main"
	}
	if pathPrefix == "" {
		pathPrefix = "/"
	}
	if audioWindowMs == 0 {
		audioWindowMs = 1000
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/worlds/"+url.PathEscape(world)+"/media/index", map[string]any{
		"path_prefix":     pathPrefix,
		"audio_window_ms": audioWindowMs,
		"ingest_morphic":  true,
	}, &out)
	return out, err
}

// ListWorldMediaSpans lists indexed sub-chunk binary media, 3D/CAD mesh, GGUF/safetensors, MP4, PDF, and SQLite byte spans.
func (c *Client) ListWorldMediaSpans(ctx context.Context, world string) (map[string]any, error) {
	if world == "" {
		world = "main"
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodGet, "/api/v1/worlds/"+url.PathEscape(world)+"/media/spans", nil, &out)
	return out, err
}

// InspectWorldBinaryHeader executes zero-ETL sparse magic/header/span inspection on a file in WorldCommit CAS.
func (c *Client) InspectWorldBinaryHeader(ctx context.Context, world, path string) (map[string]any, error) {
	if world == "" {
		world = "main"
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodGet, "/api/v1/worlds/"+url.PathEscape(world)+"/media/inspect?path="+url.QueryEscape(path), nil, &out)
	return out, err
}

// StatWorldDirectoryTree returns an O(log N + K) FlatDirIndex prefix subtree summary.
func (c *Client) StatWorldDirectoryTree(ctx context.Context, world, prefix string) (map[string]any, error) {
	if world == "" {
		world = "main"
	}
	if prefix == "" {
		prefix = "/"
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodGet, "/api/v1/worlds/"+url.PathEscape(world)+"/fs/stat-tree?prefix="+url.QueryEscape(prefix), nil, &out)
	return out, err
}

// ListWorldBinaryFormats lists all 43 zero-tag binary software formats natively indexed by BinaryMediaCAS.
func (c *Client) ListWorldBinaryFormats(ctx context.Context) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodGet, "/api/v1/worlds/formats", nil, &out)
	return out, err
}

// SemanticLotusCascade executes VLDB 2025 LOTUS calibrated two-threshold (tauLow, tauHigh) semantic confidence cascade.
func (c *Client) SemanticLotusCascade(ctx context.Context, table, column, query string, tauLow, tauHigh float64, topK int) (map[string]any, error) {
	if topK <= 0 {
		topK = 16
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/semantic/cascade", map[string]any{
		"table":    table,
		"column":   column,
		"query":    query,
		"tau_low":  tauLow,
		"tau_high": tauHigh,
		"top_k":    topK,
	}, &out)
	return out, err
}

// FreeJoin executes SIGMOD 2023 Free Join with COLT Column-Oriented Lazy Tries.
func (c *Client) FreeJoin(ctx context.Context, spec string, maxRows int) (map[string]any, error) {
	if maxRows <= 0 {
		maxRows = 1000
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/query/free_join", map[string]any{
		"spec":     spec,
		"max_rows": maxRows,
	}, &out)
	return out, err
}

// SemanticPalimpzestPlan executes CIDR 2025 Palimpzest 3D Pareto semantic query planning & execution.
func (c *Client) SemanticPalimpzestPlan(ctx context.Context, table, column, query, policy string, minQuality float64, topK int) (map[string]any, error) {
	if topK <= 0 {
		topK = 25
	}
	if policy == "" {
		policy = "balanced_pareto"
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/semantic/plan", map[string]any{
		"table":       table,
		"column":      column,
		"query":       query,
		"policy":      policy,
		"min_quality": minQuality,
		"top_k":       topK,
	}, &out)
	return out, err
}

// OltpCombinerStats snapshots Hendler et al. (SPAA 2010) Flat-Combining OLTP commit-wave telemetry.
func (c *Client) OltpCombinerStats(ctx context.Context) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodGet, "/api/v1/oltp/combiner-stats", nil, &out)
	return out, err
}

// AcornRabitqUpsert upserts attributed vectors into a fused ACORN-gamma + Extended RaBitQ (1/2/4/8-bit) index.
func (c *Client) AcornRabitqUpsert(ctx context.Context, index string, nodes []map[string]any, exBits int) (map[string]any, error) {
	if exBits <= 0 {
		exBits = 2
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/vector/acorn-rabitq/upsert", map[string]any{
		"index":   index,
		"ex_bits": exBits,
		"nodes":   nodes,
	}, &out)
	return out, err
}

// AcornRabitqSearch searches a fused ACORN-gamma + Extended RaBitQ index with zero vector decodes on filtered-out nodes.
func (c *Client) AcornRabitqSearch(ctx context.Context, index string, query []float64, filter string, topK int) (map[string]any, error) {
	if topK <= 0 {
		topK = 10
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/vector/acorn-rabitq/search", map[string]any{
		"index":  index,
		"query":  query,
		"filter": filter,
		"top_k":  topK,
	}, &out)
	return out, err
}

// PprIncrementalInit initializes a stateful Forward-Push Incremental Personalized PageRank session.
func (c *Client) PprIncrementalInit(ctx context.Context, session string, nodes []uint64, edges [][2]uint64, seedWeights map[string]float64, damping float64, topK int) (map[string]any, error) {
	if damping <= 0 {
		damping = 0.85
	}
	if topK <= 0 {
		topK = 10
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/graphrag/ppr-incremental/init", map[string]any{
		"session":      session,
		"nodes":        nodes,
		"edges":        edges,
		"seed_weights": seedWeights,
		"damping":      damping,
		"top_k":        topK,
	}, &out)
	return out, err
}

// PprIncrementalDelta applies dynamic edge additions/deletions to an IncrementalPprSession via signed Forward-Push.
func (c *Client) PprIncrementalDelta(ctx context.Context, session string, addedEdges, removedEdges [][2]uint64, topK int) (map[string]any, error) {
	if topK <= 0 {
		topK = 10
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/graphrag/ppr-incremental/delta", map[string]any{
		"session":       session,
		"added_edges":   addedEdges,
		"removed_edges": removedEdges,
		"top_k":         topK,
	}, &out)
	return out, err
}

// RegVmEval compiles & evaluates arithmetic projections in the 512-lane L1 SSA Register VM with CSE & peephole fusion.
func (c *Client) RegVmEval(ctx context.Context, expressions, filters, table string, columns map[string][]float64) (map[string]any, error) {
	body := map[string]any{
		"expressions": expressions,
		"columns":     columns,
	}
	if filters != "" {
		body["filters"] = filters
	}
	if table != "" {
		body["table"] = table
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/sql/reg-vm/eval", body, &out)
	return out, err
}

// DbspJoinDeltaInit initializes a stateful Bilinear DBSP Z-set incremental join-aggregate IVM session.
func (c *Client) DbspJoinDeltaInit(ctx context.Context, session, measureOp string, initialLeft, initialRight []map[string]any, verifyExact bool) (map[string]any, error) {
	if measureOp == "" {
		measureOp = "product"
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/dbsp/join-delta/init", map[string]any{
		"session":       session,
		"measure_op":    measureOp,
		"initial_left":  initialLeft,
		"initial_right": initialRight,
		"verify_exact":  verifyExact,
	}, &out)
	return out, err
}

// DbspJoinDeltaApply applies signed Z-set tuple deltas via exact bilinear DBSP join identity.
func (c *Client) DbspJoinDeltaApply(ctx context.Context, session string, deltaLeft, deltaRight []map[string]any, verifyExact bool) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/dbsp/join-delta/apply", map[string]any{
		"session":      session,
		"delta_left":   deltaLeft,
		"delta_right":  deltaRight,
		"verify_exact": verifyExact,
	}, &out)
	return out, err
}

// AbacusCalibrate calibrates & queries the Abacus UCB1-Tuned online multi-armed bandit semantic operator router.
func (c *Client) AbacusCalibrate(ctx context.Context, session string, arms, observations []map[string]any, minQuality float64) (map[string]any, error) {
	if minQuality <= 0 {
		minQuality = 0.85
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/semantic/abacus/calibrate", map[string]any{
		"session":      session,
		"arms":         arms,
		"observations": observations,
		"min_quality":  minQuality,
	}, &out)
	return out, err
}

// DbspJoinSyncTables auto-diffs two live SQL tables across INSERT/UPDATE/DELETE and maintains exact bilinear DBSP Z-set join IVM.
func (c *Client) DbspJoinSyncTables(ctx context.Context, session, leftTable, leftIdCol, leftJoinCol, leftGroupCol, leftMeasureCol, rightTable, rightIdCol, rightJoinCol, rightGroupCol, rightMeasureCol, measureOp string, verifyExact bool) (map[string]any, error) {
	if measureOp == "" {
		measureOp = "product"
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/dbsp/join-delta/sync-tables", map[string]any{
		"session":           session,
		"left_table":        leftTable,
		"left_id_col":       leftIdCol,
		"left_join_col":     leftJoinCol,
		"left_group_col":    leftGroupCol,
		"left_measure_col":  leftMeasureCol,
		"right_table":       rightTable,
		"right_id_col":      rightIdCol,
		"right_join_col":    rightJoinCol,
		"right_group_col":   rightGroupCol,
		"right_measure_col": rightMeasureCol,
		"measure_op":        measureOp,
		"verify_exact":      verifyExact,
	}, &out)
	return out, err
}

// RoaringUpsert upserts a 3-container RoaringBitmap32 (Array / Bitmap / Runs RLE) and run-optimizes it.
func (c *Client) RoaringUpsert(ctx context.Context, name string, ids []uint32, ranges [][2]uint32, replace bool) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/index/roaring/upsert", map[string]any{
		"name":    name,
		"ids":     ids,
		"ranges":  ranges,
		"replace": replace,
	}, &out)
	return out, err
}

// RoaringIntersect executes SIMD/branchless AND / OR / AND-NOT across named RoaringBitmap32 containers.
func (c *Client) RoaringIntersect(ctx context.Context, bitmaps, excludeBitmaps []string, op string, sampleLimit int) (map[string]any, error) {
	if op == "" {
		op = "and"
	}
	if sampleLimit <= 0 {
		sampleLimit = 32
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/index/roaring/intersect", map[string]any{
		"bitmaps":         bitmaps,
		"exclude_bitmaps": excludeBitmaps,
		"op":              op,
		"sample_limit":    sampleLimit,
	}, &out)
	return out, err
}

// DbspCdcWatcherStats returns zero-scan O(|Delta|) DBSP_JOIN_SYNC base-table CDC watcher watermarks.
func (c *Client) DbspCdcWatcherStats(ctx context.Context) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodGet, "/api/v1/dbsp/cdc-watchers/stats", nil, &out)
	return out, err
}

// RangeFilterBuild builds a SIGMOD 2024 Grafite/SuRF-class Elias-Fano SuccinctRangeFilter (0 false negatives).
func (c *Client) RangeFilterBuild(ctx context.Context, name string, keys []int64, spec string, partitionRows int, resolutionBits int) (map[string]any, error) {
	if resolutionBits <= 0 {
		resolutionBits = 10
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/index/range-filter/build", map[string]any{
		"name":            name,
		"keys":            keys,
		"spec":            spec,
		"partition_rows":  partitionRows,
		"resolution_bits": resolutionBits,
	}, &out)
	return out, err
}

// RangeFilterProbe probes a named SuccinctRangeFilter over [lo, hi] with 0 false negatives.
func (c *Client) RangeFilterProbe(ctx context.Context, name string, lo, hi int64) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/index/range-filter/probe", map[string]any{
		"name": name,
		"lo":   lo,
		"hi":   hi,
	}, &out)
	return out, err
}

// BinaryCasDomainSummary returns the 75-format zero-tag Binary CAS catalog grouped by software domain.
func (c *Client) BinaryCasDomainSummary(ctx context.Context) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodGet, "/api/v1/world/binary-cas/domain-summary", nil, &out)
	return out, err
}

// FastLanesEncode encodes an i64 slice or range spec into SIGMOD 2023 FastLanes-1024 16-lane transposed bit-planes.
func (c *Client) FastLanesEncode(ctx context.Context, handle string, values []int64, spec string) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/index/fastlanes/encode", map[string]any{
		"handle": handle,
		"values": values,
		"spec":   spec,
	}, &out)
	return out, err
}

// FastLanesScan executes a fused WHERE val BETWEEN lo AND hi + exact i128 SUM scan over a FastLanes-1024 column.
func (c *Client) FastLanesScan(ctx context.Context, handle string, lo, hi int64) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/index/fastlanes/scan", map[string]any{
		"handle": handle,
		"lo":     lo,
		"hi":     hi,
	}, &out)
	return out, err
}

// DbspMultiJoinSync synchronizes a multi-way (2..=6 tables) telescoping zero-scan CDC DBSP Z-Set join + GROUP BY IVM session.
func (c *Client) DbspMultiJoinSync(ctx context.Context, session string, specs []map[string]any, groupTableIdx int, measureOp string, verifyExact bool) (map[string]any, error) {
	if measureOp == "" {
		measureOp = "product"
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/dbsp/multi-join/sync", map[string]any{
		"session":         session,
		"specs":           specs,
		"group_table_idx": groupTableIdx,
		"measure_op":      measureOp,
		"verify_exact":    verifyExact,
	}, &out)
	return out, err
}

// PgmBuild builds a VLDB 2020 Optimal Piecewise Geometric Model Learned Index (PGM-Index).
func (c *Client) PgmBuild(ctx context.Context, name string, epsilon int, keys []int64, table, column string) (map[string]any, error) {
	if epsilon <= 0 {
		epsilon = 64
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/index/pgm/build", map[string]any{
		"name":    name,
		"epsilon": epsilon,
		"keys":    keys,
		"table":   table,
		"column":  column,
	}, &out)
	return out, err
}

// PgmQuery queries a registered PGM-Index for exact [lo, hi] COUNT + i128 SUM.
func (c *Client) PgmQuery(ctx context.Context, name string, lo, hi int64) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/index/pgm/query", map[string]any{
		"name": name,
		"lo":   lo,
		"hi":   hi,
	}, &out)
	return out, err
}

// DbspMultiJoinCheckpoint atomically persists a multi-way DBSP Z-Set IVM session to a JMJD\x01 NVMe snapshot.
func (c *Client) DbspMultiJoinCheckpoint(ctx context.Context, session, path string) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/dbsp/multi-join/checkpoint", map[string]any{
		"session": session,
		"path":    path,
	}, &out)
	return out, err
}

// DbspMultiJoinRestore cold-restores a multi-way DBSP Z-Set IVM session from a JMJD\x01 snapshot (0 SQL rows scanned).
func (c *Client) DbspMultiJoinRestore(ctx context.Context, session, path string) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/dbsp/multi-join/restore", map[string]any{
		"session": session,
		"path":    path,
	}, &out)
	return out, err
}

// DynamicPgmMutate mutates (seed, upsert, delete, compact, status) a VLDB 2020 §4 DynamicPGM-Index LSM cascade.
func (c *Client) DynamicPgmMutate(ctx context.Context, name, op string, epsilon int, pairs [][2]float64, keys []int64) (map[string]any, error) {
	if op == "" {
		op = "upsert"
	}
	if epsilon <= 0 {
		epsilon = 32
	}
	if keys == nil {
		keys = []int64{}
	}
	pairList := make([][]any, 0, len(pairs))
	for _, p := range pairs {
		pairList = append(pairList, []any{int64(p[0]), p[1]})
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/index/dynamic-pgm/mutate", map[string]any{
		"name":    name,
		"op":      op,
		"epsilon": epsilon,
		"pairs":   pairList,
		"keys":    keys,
	}, &out)
	return out, err
}

// DynamicPgmQuery queries a DynamicPGM-Index over [lo, hi] for exact net matched_rows + sum_values.
func (c *Client) DynamicPgmQuery(ctx context.Context, name string, lo, hi int64) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/index/dynamic-pgm/query", map[string]any{
		"name": name,
		"lo":   lo,
		"hi":   hi,
	}, &out)
	return out, err
}

// DbspMultiJoinDeltaCheckpoint appends, cold-replays, compacts, or inspects a self-framing JMDL\x01 DBSP Z-Set delta-log checkpoint.
func (c *Client) DbspMultiJoinDeltaCheckpoint(ctx context.Context, session, action, basePath, deltaPath string, maxDeltaFrames int, forceCompact bool) (map[string]any, error) {
	if action == "" {
		action = "append"
	}
	if maxDeltaFrames <= 0 {
		maxDeltaFrames = 16
	}
	body := map[string]any{
		"session":          session,
		"action":           action,
		"max_delta_frames": maxDeltaFrames,
		"force_compact":    forceCompact,
	}
	if basePath != "" {
		body["base_path"] = basePath
	}
	if deltaPath != "" {
		body["delta_path"] = deltaPath
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/dbsp/multi-join/delta-checkpoint", body, &out)
	return out, err
}

// MultiDimPgmBuild builds a PVLDB 2020 §5 MultiDimPGM 3D Z-order + BIGMIN learned spatial index.
func (c *Client) MultiDimPgmBuild(ctx context.Context, name string, epsilon int, points [][4]float64) (map[string]any, error) {
	if epsilon <= 0 {
		epsilon = 64
	}
	ptList := make([][]any, 0, len(points))
	for _, p := range points {
		ptList = append(ptList, []any{int64(p[0]), int64(p[1]), int64(p[2]), p[3]})
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/index/multidim-pgm/build", map[string]any{
		"name":    name,
		"epsilon": epsilon,
		"points":  ptList,
	}, &out)
	return out, err
}

// MultiDimPgmQuery executes an exact 3D orthogonal box COUNT + SUM query on a MultiDimPGM-Index.
func (c *Client) MultiDimPgmQuery(ctx context.Context, name string, xLo, xHi, yLo, yHi, zLo, zHi int64) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/index/multidim-pgm/query", map[string]any{
		"name": name,
		"x_lo": xLo,
		"x_hi": xHi,
		"y_lo": yLo,
		"y_hi": yHi,
		"z_lo": zLo,
		"z_hi": zHi,
	}, &out)
	return out, err
}

// FastLanesCascadeScan encodes into or range-scans a SIGMOD 2023 × BtrBlocks Cascaded FastLanes-1024 (JFL3\x01) column.
func (c *Client) FastLanesCascadeScan(ctx context.Context, handle, action string, values []int64, lo, hi int64) (map[string]any, error) {
	if action == "" {
		action = "encode_and_scan"
	}
	if values == nil {
		values = []int64{}
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/index/fastlanes-cascade/scan", map[string]any{
		"handle": handle,
		"action": action,
		"values": values,
		"lo":     lo,
		"hi":     hi,
	}, &out)
	return out, err
}

// InspectProtobufOpenvdbEbpfSpans inspects zero-ETL headers and HTTP 206 byte spans across the 100-format Binary CAS.
func (c *Client) InspectProtobufOpenvdbEbpfSpans(ctx context.Context, world, path string, maxSpans int) (map[string]any, error) {
	if world == "" {
		world = "main"
	}
	if maxSpans <= 0 {
		maxSpans = 64
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/worlds/media/inspect-protobuf-openvdb-ebpf", map[string]any{
		"world":     world,
		"path":      path,
		"max_spans": maxSpans,
	}, &out)
	return out, err
}

// FloodBuild builds a SIGMOD 2020 Flood multi-dimensional learned grid + PLA spatial index.
func (c *Client) FloodBuild(ctx context.Context, name string, gridBins0, gridBins1, epsilon int, points [][4]float64) (map[string]any, error) {
	if gridBins0 <= 0 {
		gridBins0 = 16
	}
	if gridBins1 <= 0 {
		gridBins1 = 16
	}
	if epsilon <= 0 {
		epsilon = 32
	}
	ptList := make([][]any, 0, len(points))
	for _, p := range points {
		ptList = append(ptList, []any{int64(p[0]), int64(p[1]), int64(p[2]), p[3]})
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/index/flood/build", map[string]any{
		"name":        name,
		"grid_bins_0": gridBins0,
		"grid_bins_1": gridBins1,
		"epsilon":     epsilon,
		"points":      ptList,
	}, &out)
	return out, err
}

// FloodQuery executes an exact 3D orthogonal box COUNT + SUM query on a FloodIndex.
func (c *Client) FloodQuery(ctx context.Context, name string, xLo, xHi, yLo, yHi, zLo, zHi int64) (map[string]any, error) {
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/index/flood/query", map[string]any{
		"name": name,
		"x_lo": xLo,
		"x_hi": xHi,
		"y_lo": yLo,
		"y_hi": yHi,
		"z_lo": zLo,
		"z_hi": zHi,
	}, &out)
	return out, err
}

// JcolV3Scan encodes into or range-scans an out-of-core .jcol v3 (JCL3\x01 + JFL3\x01) column.
func (c *Client) JcolV3Scan(ctx context.Context, handle, action string, values []int64, segRows int, lo, hi int64) (map[string]any, error) {
	if action == "" {
		action = "encode_and_scan"
	}
	if values == nil {
		values = []int64{}
	}
	if segRows <= 0 {
		segRows = 16384
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/index/jcol-v3/scan", map[string]any{
		"handle":   handle,
		"action":   action,
		"values":   values,
		"seg_rows": segRows,
		"lo":       lo,
		"hi":       hi,
	}, &out)
	return out, err
}

// InspectQuantumCadProteomicsSpans inspects zero-ETL headers and HTTP 206 byte spans across the 100-format Binary CAS.
func (c *Client) InspectQuantumCadProteomicsSpans(ctx context.Context, world, path string, maxSpans int) (map[string]any, error) {
	if world == "" {
		world = "main"
	}
	if maxSpans <= 0 {
		maxSpans = 64
	}
	var out map[string]any
	err := c.doJSON(ctx, http.MethodPost, "/api/v1/worlds/media/inspect-quantum-cad-proteomics", map[string]any{
		"world":     world,
		"path":      path,
		"max_spans": maxSpans,
	}, &out)
	return out, err
}
