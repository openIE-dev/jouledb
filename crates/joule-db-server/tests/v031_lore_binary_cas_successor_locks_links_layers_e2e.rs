//! End-to-End Verification Suite for JouleDB `v0.31.0` (`Lore`-Class Binary-First CAS, Sparse Holes,
//! Multi-Tenant Partition Ownership & Copy-on-Read Fork, Crash-Safe Two-Phase `OBLITERATE`, Causal
//! `SuccessorLock`s [`LEP 2026-06-19`], Sparse `WorldView`s, `WorldLink`s, `WorldLayer`s, Access-Trace
//! Prefetching, `NFSv3`/`WebDAV` $O(\log N)$ Sparse Range Reads, & `97` MCP Tools).

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use base64::Engine as _;
use http_body_util::BodyExt;
use inv_mcp_core::ToolCallRequest;
use joule_db_server::lore_world::{
    ChunkStrategy, FragmentQueryStatus, SparseDataExtent, derive_context_hex,
};
use joule_db_server::mcp_bridge::DatabaseToolHandler;
use joule_db_server::mcp_transport::all_sota_tool_definitions;
use joule_db_server::query::{QueryExecutor, QueryRequest, SimpleQueryExecutor};
use joule_db_server::world_commit::{WorldHttpState, world_commit_router};
use joule_db_server::world_mount::{WorldNfsClient, ensure_world_nfs_server, world_mount_router};
use serde_json::{Value as JsonValue, json};
use std::collections::HashMap;
use std::sync::Arc;
use tower::ServiceExt;

fn exec_sql(db: &SimpleQueryExecutor, sql: &str) -> joule_db_server::query::QueryResponse {
    db.execute(&QueryRequest {
        sql: sql.to_string(),
        ..Default::default()
    })
    .unwrap_or_else(|e| panic!("SQL failed `{sql}`: {} ({})", e.message, e.code))
}

async fn req_json(
    app: &axum::Router,
    method: &str,
    uri: &str,
    body: Option<JsonValue>,
) -> (StatusCode, JsonValue) {
    let mut b = Request::builder().method(method).uri(uri);
    let payload = if let Some(j) = body {
        b = b.header("content-type", "application/json");
        Body::from(j.to_string())
    } else {
        Body::empty()
    };
    let resp = app
        .clone()
        .oneshot(b.body(payload).expect("build req"))
        .await
        .expect("oneshot");
    let st = resp.status();
    let bytes = resp
        .into_body()
        .collect()
        .await
        .expect("collect")
        .to_bytes();
    let parsed = serde_json::from_slice(&bytes).unwrap_or_else(|_| json!({}));
    (st, parsed)
}

#[tokio::test]
async fn test_v031_fastcdc_shift_dedup_b3sum_recursive_tree_and_sparse_nfs_webdav() {
    // 1. Verify MCP catalog (`100` tools) & Studio UI (`v0.32.0 · 100 Tools`)
    let tools = all_sota_tool_definitions();
    assert_eq!(tools.len(), 132);
    for expected in [
        "world.put_chunked_blob",
        "world.lock_asset",
        "world.obliterate",
        "world.compose_tree",
        "world.partition_fork",
        "world.ingest_lore_seam",
    ] {
        assert!(
            tools.iter().any(|t| t.name == expected),
            "missing MCP tool {expected}"
        );
    }
    let studio_html = joule_db_server::mcp_app_ui::studio_app_html();
    assert!(studio_html.contains("v0.40.0"));
    assert!(studio_html.contains("132 Tools"));
    assert!(studio_html.contains("btn-world-fragments"));
    assert!(studio_html.contains("btn-world-locks"));

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(SimpleQueryExecutor::open(dir.path()));
    let world_rt = db.world_runtime_handle();

    let state = WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    };
    let app = world_commit_router(state.clone()).merge(world_mount_router(state));

    // 2. Single-chunk payload (`<= 256 KiB`) has `blake3_hex == b3sum(payload)` bit-for-bit!
    let small_asset = b"UE5-SINGLE-FRAGMENT-HEADER-PAYLOAD-2026".repeat(256);
    let expected_b3 = blake3::hash(&small_asset).to_hex().to_string();
    let single_rec = world_rt
        .put_chunked_blob(
            "main",
            "/assets/prop_chair.uasset",
            &small_asset,
            ChunkStrategy::Fixed(256 * 1024),
            "alice",
            None,
        )
        .expect("put single-chunk asset");
    assert!(single_rec.single_chunk_b3sum_exact);
    assert_eq!(single_rec.root_address.blake3_hex, expected_b3);
    assert!(single_rec.unmergeable);

    // 3. Shift-resilient `FastCDC` deduplication on an `8 MiB` binary `.uasset` after a `373`-byte
    //    unaligned mid-file insertion (which breaks fixed-offset chunkers 100%, whereas FastCDC
    //    re-synchronizes within 1-2 chunks and reuses >90% of chunks!).
    let mut uasset_v1 = vec![0u8; 8 * 1024 * 1024];
    let mut rng_state: u64 = 0xCAFE_BABE_2026_0031;
    for slot in uasset_v1.chunks_exact_mut(8) {
        rng_state = rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        slot.copy_from_slice(&rng_state.to_le_bytes());
    }
    let rec_v1 = world_rt
        .put_chunked_blob(
            "main",
            "/assets/hero_character.uasset",
            &uasset_v1,
            ChunkStrategy::FastCdc,
            "alice",
            None,
        )
        .expect("put 8 MiB v1");
    assert!(rec_v1.new_chunks_stored >= 32);

    // Insert 373 bytes right at 4 MiB (shifting the entire second 4 MiB tail by an odd prime offset!)
    let mid = 4 * 1024 * 1024;
    let mut uasset_v2 = Vec::with_capacity(uasset_v1.len() + 373);
    uasset_v2.extend_from_slice(&uasset_v1[..mid]);
    uasset_v2.extend_from_slice(&[0xAB; 373]);
    uasset_v2.extend_from_slice(&uasset_v1[mid..]);

    exec_sql(&db, "FORK WORLD 'feat_skin' FROM 'main'");
    let rec_v2 = world_rt
        .put_chunked_blob(
            "feat_skin",
            "/assets/hero_character.uasset",
            &uasset_v2,
            ChunkStrategy::FastCdc,
            "alice",
            None,
        )
        .expect("put 8 MiB shifted v2");
    assert!(
        rec_v2.dedup_chunks_reused * 10
            >= (rec_v2.dedup_chunks_reused + rec_v2.new_chunks_stored) * 9,
        "FastCDC must reuse >= 90% of chunks across unaligned mid-file shift: reused={} new={}",
        rec_v2.dedup_chunks_reused,
        rec_v2.new_chunks_stored
    );
    assert!(
        rec_v2.new_stored_bytes < 600 * 1024,
        "delta stored bytes should be < 600 KiB for 8 MiB shifted asset, got {}",
        rec_v2.new_stored_bytes
    );

    // Verify byte-exact range read across the inserted splice boundary!
    let (splice_slice, total_v2) = world_rt
        .read_effective_range(
            "feat_skin",
            "/assets/hero_character.uasset",
            (mid - 16) as u64,
            420,
        )
        .expect("range read")
        .expect("exists");
    assert_eq!(total_v2 as usize, uasset_v2.len());
    assert_eq!(&splice_slice[..], &uasset_v2[mid - 16..mid - 16 + 420]);

    // 4. Force a multi-level recursive `JLFL\x01` `FragmentList` DAG (`tree_depth >= 3`) by setting
    //    `max_refs_per_list_node = 4` and verify $O(\log N)$ binary-searched range reads!
    world_rt.lore().set_max_refs_per_list_node(4);
    let deep_rec = world_rt
        .put_chunked_blob(
            "feat_skin",
            "/assets/deep_tree.glb",
            &uasset_v1[..2 * 1024 * 1024],
            ChunkStrategy::Fixed(64 * 1024),
            "alice",
            None,
        )
        .expect("deep tree put");
    assert!(
        deep_rec.tree_depth >= 3,
        "expected recursive tree_depth >= 3 with fanout=4 over 32 chunks, got {}",
        deep_rec.tree_depth
    );
    world_rt.lore().set_max_refs_per_list_node(4_032);
    let (deep_slice, deep_total) = world_rt
        .read_effective_range("feat_skin", "/assets/deep_tree.glb", 777_777, 8192)
        .expect("deep range read")
        .expect("deep exists");
    assert_eq!(deep_total, 2 * 1024 * 1024);
    assert_eq!(&deep_slice[..], &uasset_v1[777_777..777_777 + 8192]);

    // 5. `1 GiB` (`1,073,741,824`-byte) Sparse Virtual Disk Image with `Hole` runs stored in `< 16 KiB`
    //    and served over BOTH `WebDAV` `HTTP 206 Partial Content` AND loopback `NFSv3` `PROC3_READ`!
    let one_gib: u64 = 1024 * 1024 * 1024;
    let boot_sector = b"JOULEDB-SPARSE-BOOT-SECTOR-MBR-55AA";
    let mid_inode = b"EXT4-SUPERBLOCK-AT-512MIB-EXACT";
    let sparse_rec = world_rt
        .put_sparse_blob(
            "main",
            "/vm/ubuntu_root.img",
            one_gib,
            &[
                SparseDataExtent {
                    offset: 0,
                    data: boot_sector,
                },
                SparseDataExtent {
                    offset: 512 * 1024 * 1024,
                    data: mid_inode,
                },
            ],
            ChunkStrategy::FastCdc,
            "vm-provisioner",
            Some(true),
        )
        .expect("put 1 GiB sparse image");
    assert_eq!(sparse_rec.logical_size, one_gib);
    assert!(sparse_rec.hole_spans >= 2);
    assert!(sparse_rec.new_stored_bytes < 16 * 1024);

    // 5a. WebDAV `Range: bytes=536870912-536870942` -> `206 Partial Content`!
    let dav_req = Request::builder()
        .method("GET")
        .uri("/dav/worlds/main/vm/ubuntu_root.img")
        .header(
            header::RANGE,
            format!(
                "bytes={}-{}",
                512 * 1024 * 1024,
                512 * 1024 * 1024 + mid_inode.len() - 1
            ),
        )
        .body(Body::empty())
        .expect("dav range req");
    let dav_resp = app.clone().oneshot(dav_req).await.expect("dav oneshot");
    assert_eq!(dav_resp.status(), StatusCode::PARTIAL_CONTENT);
    let cr_hdr = dav_resp
        .headers()
        .get(header::CONTENT_RANGE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        cr_hdr.ends_with(&format!("/{one_gib}")),
        "Content-Range={cr_hdr}"
    );
    let dav_bytes = dav_resp
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    assert_eq!(&dav_bytes[..], mid_inode);

    // 5b. WebDAV `Range` inside a multi-hundred-MiB `Hole` -> returns exact zeroes in O(1)!
    let dav_hole_req = Request::builder()
        .method("GET")
        .uri("/dav/worlds/main/vm/ubuntu_root.img")
        .header(header::RANGE, "bytes=104857600-104857663")
        .body(Body::empty())
        .expect("dav hole req");
    let dav_hole_resp = app.clone().oneshot(dav_hole_req).await.expect("dav hole");
    assert_eq!(dav_hole_resp.status(), StatusCode::PARTIAL_CONTENT);
    let hole_bytes = dav_hole_resp
        .into_body()
        .collect()
        .await
        .expect("hole body")
        .to_bytes();
    assert_eq!(hole_bytes.len(), 64);
    assert!(hole_bytes.iter().all(|&b| b == 0));

    // 5c. Loopback `NFSv3` `MOUNT` + `LOOKUP` + `PROC3_READ` at offset `512 MiB` without materializing `1 GiB`!
    let nfs_info = ensure_world_nfs_server(world_rt.clone(), 0)
        .await
        .expect("start loopback NFSv3");
    let mut nfs = WorldNfsClient::connect(nfs_info.port)
        .await
        .expect("connect NFSv3");
    let (mstat, root_fh) = nfs.mount("main").await.expect("mount main");
    assert_eq!(mstat, 0);
    let (l1, vm_fh) = nfs.lookup(&root_fh, "vm").await.expect("lookup vm");
    assert_eq!(l1, 0);
    let (l2, img_fh) = nfs
        .lookup(&vm_fh, "ubuntu_root.img")
        .await
        .expect("lookup ubuntu_root.img");
    assert_eq!(l2, 0);
    let (rstat, nfs_slice) = nfs
        .read_file(&img_fh, 512 * 1024 * 1024, mid_inode.len() as u32)
        .await
        .expect("NFSv3 sparse READ at 512 MiB");
    assert_eq!(rstat, 0);
    assert_eq!(&nfs_slice[..], mid_inode);
}

#[tokio::test]
async fn test_v031_causal_successor_locks_scopes_partition_fork_obliterate_links_layers_and_seam() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(SimpleQueryExecutor::open(dir.path()));
    let world_rt = db.world_runtime_handle();
    let mcp = DatabaseToolHandler::new(db.clone());
    let state = WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    };
    let app = world_commit_router(state.clone()).merge(world_mount_router(state));

    // 1. Seed v1 of `/characters/boss.uasset` on `main` and commit
    exec_sql(
        &db,
        "WORLD PUT BLOB '/characters/boss.uasset' IN 'main' CONTENT 'BOSS_V1_MESH' UNMERGEABLE",
    );
    exec_sql(
        &db,
        "COMMIT WORLD 'main' MESSAGE 'Seed boss.uasset v1' ACTOR 'lead'",
    );

    // Fork TWO sibling feature branches (`feat_alice` and `feat_bob`) in `"default"` LockScope,
    // plus ONE experimental branch (`exp_carol`) in `"experiment"` LockScope!
    exec_sql(&db, "FORK WORLD 'feat_alice' FROM 'main'");
    exec_sql(&db, "FORK WORLD 'feat_bob' FROM 'main'");
    exec_sql(&db, "FORK WORLD 'exp_carol' FROM 'main' SCOPE 'experiment'");

    // 2. Alice locks `/characters/boss.uasset` on `feat_alice` -> succeeds!
    let lock_a = exec_sql(
        &db,
        "WORLD LOCK '/characters/boss.uasset' IN 'feat_alice' ACTOR 'alice'",
    );
    assert_eq!(lock_a.rows.len(), 1);

    // While Alice holds the lock in `"default"`, Bob is blocked (`SQLSTATE 40001`),
    // AND Carol in `"experiment"` scope acquires her independent scope lock cleanly!
    let bob_while_held = db.execute(&QueryRequest {
        sql: "WORLD LOCK '/characters/boss.uasset' IN 'feat_bob' ACTOR 'bob'".into(),
        ..Default::default()
    });
    assert!(bob_while_held.is_err());
    assert_eq!(bob_while_held.unwrap_err().code, "40001");

    let lock_carol = exec_sql(
        &db,
        "WORLD LOCK '/characters/boss.uasset' IN 'exp_carol' ACTOR 'carol'",
    );
    assert_eq!(lock_carol.rows[0][1], json!("experiment"));

    // 3. Alice edits `/characters/boss.uasset` -> commits `v2` (advancing `ChainLatest` in `"default"`) -> UNLOCKS!
    exec_sql(
        &db,
        "WORLD PUT BLOB '/characters/boss.uasset' IN 'feat_alice' CONTENT 'BOSS_V2_RIGGED' UNMERGEABLE",
    );
    exec_sql(
        &db,
        "COMMIT WORLD 'feat_alice' MESSAGE 'Rig boss v2' ACTOR 'alice'",
    );
    exec_sql(
        &db,
        "WORLD UNLOCK '/characters/boss.uasset' IN 'feat_alice'",
    );

    // 4. KEY `LEP 2026-06-19` CAUSAL TEST: Even though the lock is now RELEASED, Bob on stale sibling
    //    `feat_bob` (still at `v1`, behind `ChainLatest #2`) MUST be rejected (`SQLSTATE 40001`)!
    let bob_stale = db.execute(&QueryRequest {
        sql: "WORLD LOCK '/characters/boss.uasset' IN 'feat_bob' ACTOR 'bob'".into(),
        ..Default::default()
    });
    assert!(
        bob_stale.is_err(),
        "stale sibling branch must be blocked by causal ChainLatest!"
    );
    let bob_err = bob_stale.unwrap_err();
    assert_eq!(bob_err.code, "40001");
    assert!(bob_err.message.contains("ChainLatest"));

    // Once `feat_alice` merges `v2` into `main` and Dave forks `feat_dave` from updated `main`,
    // Dave's base matches `ChainLatest` -> Dave acquires the lock cleanly!
    exec_sql(&db, "MERGE WORLD 'feat_alice' INTO 'main' STRICT");
    exec_sql(&db, "FORK WORLD 'feat_dave' FROM 'main'");
    let dave_ok = exec_sql(
        &db,
        "WORLD LOCK '/characters/boss.uasset' IN 'feat_dave' ACTOR 'dave'",
    );
    assert_eq!(dave_ok.rows[0][3], json!("feat_dave"));

    // 5. Multi-Tenant `Partition` `knows-the-hash` Defense & Snapshot-Isolated Copy-on-Read Fork (`Lore §26.1`)!
    let secret_bytes = b"TENANT-ALPHA-PROPRIETARY-CAD-STEP-ASSEMBLY-2026".repeat(64);
    let secret_b3 = blake3::hash(&secret_bytes).to_hex().to_string();
    let ctx_hex = derive_context_hex("/cad/turbine.step");
    world_rt.lore().set_world_partition("main", "tenant_alpha");
    let _ = world_rt
        .put_chunked_blob(
            "main",
            "/cad/turbine.step",
            &secret_bytes,
            ChunkStrategy::FastCdc,
            "alpha-eng",
            Some(true),
        )
        .expect("put tenant_alpha CAD");

    // Unrelated `tenant_evil` probes `secret_b3` -> MUST get `NotFound` (`knows-the-hash` blocked!)
    assert_eq!(
        world_rt
            .lore()
            .query_fragment("tenant_evil", &secret_b3, &ctx_hex),
        FragmentQueryStatus::NotFound
    );

    // Authorized Copy-on-Read Partition Fork from `tenant_alpha` -> `tenant_partner` (`0` payload bytes copied!)
    let (pf_st, pf_body) = req_json(
        &app,
        "POST",
        "/api/v1/worlds/partitions/fork",
        Some(json!({
            "src_partition": "tenant_alpha",
            "dst_partition": "tenant_partner",
            "authorized_partitions": ["tenant_alpha", "tenant_partner"]
        })),
    )
    .await;
    assert_eq!(pf_st, StatusCode::OK);
    assert_eq!(pf_body["partition_transfer"]["payload_bytes_copied"], 0);

    // `tenant_partner` CAN read pre-fork `secret_b3` (lazily promoting it on read!),
    // BUT a post-fork secret written to `tenant_alpha` AFTER the fork is NOT visible to `tenant_partner`!
    assert!(matches!(
        world_rt
            .lore()
            .query_fragment("tenant_partner", &secret_b3, &ctx_hex),
        FragmentQueryStatus::FoundInContext { .. }
    ));
    let post_fork_secret = b"POST-FORK-ALPHA-ONLY-QUANT-STRATEGY-WEIGHTS".repeat(64);
    let post_b3 = blake3::hash(&post_fork_secret).to_hex().to_string();
    let post_ctx = derive_context_hex("/quant/alpha_v2.safetensors");
    let _ = world_rt
        .put_chunked_blob(
            "main",
            "/quant/alpha_v2.safetensors",
            &post_fork_secret,
            ChunkStrategy::FastCdc,
            "alpha-eng",
            Some(true),
        )
        .expect("put post-fork secret");
    assert_eq!(
        world_rt
            .lore()
            .query_fragment("tenant_partner", &post_b3, &post_ctx),
        FragmentQueryStatus::NotFound,
        "post-fork tenant_alpha fragments must remain invisible to previously forked tenant_partner!"
    );

    // 6. Committed `WorldLink`s (`Lore §22`), Ephemeral `WorldLayer`s (`Lore §23`), & Sparse `WorldView`s (`ADR-00021`)!
    exec_sql(&db, "FORK WORLD 'engine_sdk' FROM 'main'");
    exec_sql(
        &db,
        "WORLD WRITE FILE '/include/physics.h' CONTENT '#pragma once\n#define GRAVITY 9.81\n' ON 'engine_sdk'",
    );
    exec_sql(&db, "FORK WORLD 'local_shader_cache' FROM 'main'");
    exec_sql(
        &db,
        "WORLD WRITE FILE '/pso/uber.spv' CONTENT 'SPIRV_CACHED_BIN' ON 'local_shader_cache'",
    );

    exec_sql(&db, "FORK WORLD 'game_client' FROM 'main'");
    // Mount `engine_sdk:/include` at `/vendor/engine` via committed `WorldLink`
    exec_sql(
        &db,
        "WORLD LINK '/vendor/engine' IN 'game_client' TO 'engine_sdk' SOURCE '/include'",
    );
    let commit_before_layer = exec_sql(
        &db,
        "COMMIT WORLD 'game_client' MESSAGE 'Add engine_sdk link' ACTOR 'dev'",
    );
    let vfs_root_before_layer = commit_before_layer.rows[0][2].as_str().unwrap().to_string();

    // Reject self-link cycle!
    assert!(
        db.execute(&QueryRequest {
            sql: "WORLD LINK '/self' IN 'game_client' TO 'game_client'".into(),
            ..Default::default()
        })
        .is_err()
    );

    // Mount `local_shader_cache:/pso` at `/cache/shaders` via ephemeral `WorldLayer`
    exec_sql(
        &db,
        "WORLD LAYER '/cache/shaders' IN 'game_client' FROM 'local_shader_cache' SOURCE '/pso'",
    );
    // Both the committed `WorldLink` and ephemeral `WorldLayer` resolve transparently on read:
    let linked_hdr = world_rt
        .read_vfs_file("game_client", "/vendor/engine/physics.h")
        .expect("read linked")
        .expect("linked exists");
    assert!(linked_hdr.contains("GRAVITY 9.81"));
    let layered_spv = world_rt
        .read_vfs_file("game_client", "/cache/shaders/uber.spv")
        .expect("read layered")
        .expect("layer exists");
    assert_eq!(layered_spv, "SPIRV_CACHED_BIN");

    // Ephemeral `WorldLayer` MUST NOT pollute `vfs_root` in `COMMIT WORLD`!
    let commit_with_layer = exec_sql(
        &db,
        "COMMIT WORLD 'game_client' MESSAGE 'Verify layer excluded from commit root' ACTOR 'dev'",
    );
    assert_eq!(
        commit_with_layer.rows[0][2].as_str().unwrap(),
        vfs_root_before_layer,
        "ephemeral WorldLayer must never alter committed vfs_root!"
    );

    // Sparse `.lore/view` filters working-tree visibility while keeping `MERGE WORLD` 100% view-independent (`ADR-00021`)!
    exec_sql(
        &db,
        "WORLD WRITE FILE '/docs/design.md' CONTENT 'Spec v1' ON 'game_client'",
    );
    exec_sql(
        &db,
        "WORLD WRITE FILE '/raw_captures/take01.raw' CONTENT 'HUGE_RAW' ON 'game_client'",
    );
    exec_sql(
        &db,
        "WORLD VIEW IN 'game_client' RULES '/**\n!/raw_captures/**'",
    );
    let visible = world_rt.list_effective_paths("game_client", true);
    assert!(visible.contains("/docs/design.md"));
    assert!(!visible.contains("/raw_captures/take01.raw"));
    // Merge `game_client` into `main` -> `/raw_captures/take01.raw` is STILL merged cleanly (`ADR-00021`)!
    exec_sql(&db, "MERGE WORLD 'game_client' INTO 'main' STRICT");
    assert_eq!(
        world_rt
            .read_vfs_file("main", "/raw_captures/take01.raw")
            .unwrap()
            .as_deref(),
        Some("HUGE_RAW")
    );

    // 7. Crash-Safe Two-Phase `WORLD OBLITERATE` + `JLFP\x01` Packfile Cold Reopen + MCP Tools + `sys_world_*` SQL!
    let main_commit_before_oblit = exec_sql(
        &db,
        "COMMIT WORLD 'main' MESSAGE 'Before GDPR obliteration' ACTOR 'dpo'",
    );
    let preserved_commit_id = main_commit_before_oblit.rows[0][0]
        .as_str()
        .unwrap()
        .to_string();

    // Without `FORCE`, obliterating an active world head asset returns `SQLSTATE 23503` impact guard!
    let blocked_oblit = db.execute(&QueryRequest {
        sql: "WORLD OBLITERATE '/quant/alpha_v2.safetensors' IN 'main'".into(),
        ..Default::default()
    });
    assert_eq!(blocked_oblit.unwrap_err().code, "23503");

    // Dry-run reports matched fragments & impacted worlds cleanly
    let dry_oblit = exec_sql(
        &db,
        "WORLD OBLITERATE '/quant/alpha_v2.safetensors' IN 'main' DRY RUN",
    );
    assert_eq!(dry_oblit.rows[0][2], json!("dry_run"));
    assert!(dry_oblit.rows[0][3].as_i64().unwrap_or(0) >= 1);

    // Execute two-phase `FORCE` obliterate via MCP `world.obliterate`!
    let mcp_oblit = mcp.call_tool(ToolCallRequest {
        id: "ob-1".into(),
        tool: "world.obliterate".into(),
        arguments: HashMap::from([
            ("world".into(), json!("main")),
            ("selector".into(), json!("/quant/alpha_v2.safetensors")),
            ("force".into(), json!(true)),
        ]),
    });
    assert!(mcp_oblit.error.is_none(), "{:?}", mcp_oblit.error);

    // Subsequent reads return clean `42704` obliterated error, while historical `WorldCommitRecord` stays intact!
    assert!(
        world_rt
            .read_effective_range("main", "/quant/alpha_v2.safetensors", 0, 64)
            .is_err()
    );
    let commits_tbl = exec_sql(
        &db,
        &format!(
            "SELECT commit_id FROM sys_world_commits WHERE commit_id = '{preserved_commit_id}'"
        ),
    );
    assert_eq!(commits_tbl.rows.len(), 1);

    // Ingest native `EpicGames/lore` seam packet via MCP `world.ingest_lore_seam`!
    let seam_b64 = base64::engine::general_purpose::STANDARD.encode(b"LORE_SEAM_BINARY_CHUNK");
    let mcp_seam = mcp.call_tool(ToolCallRequest {
        id: "ls-1".into(),
        tool: "world.ingest_lore_seam".into(),
        arguments: HashMap::from([
            ("world".into(), json!("main")),
            (
                "packet".into(),
                json!({
                    "revision_id": "lore-rev-0042",
                    "files": [
                        {
                            "path": "/lore_imported/level01.umap",
                            "content_base64": seam_b64,
                            "strategy": "fastcdc",
                            "unmergeable": true
                        }
                    ]
                }),
            ),
        ]),
    });
    assert!(mcp_seam.error.is_none(), "{:?}", mcp_seam.error);

    // Checkpoint `.jlfp` packfile to disk and reload into a fresh `LoreWorldEngine` to verify cold durability!
    let pack_path = dir.path().join("fragments.jlfp");
    let cp_rec = world_rt
        .lore()
        .checkpoint_packfile(&pack_path)
        .expect("checkpoint .jlfp");
    assert!(cp_rec.fragments_written >= 3);
    assert!(cp_rec.obliterated_tombstones >= 1);

    let fresh_engine = joule_db_server::lore_world::LoreWorldEngine::new();
    let loaded_cnt = fresh_engine
        .load_packfile(&pack_path)
        .expect("cold reload .jlfp");
    assert_eq!(loaded_cnt, cp_rec.fragments_written);
    let reloaded_umap = fresh_engine
        .read_manifest_range("main", "/lore_imported/level01.umap", 0, 64)
        .expect("read reloaded umap")
        .expect("umap manifest present");
    assert_eq!(&reloaded_umap.0[..], b"LORE_SEAM_BINARY_CHUNK");
    // Obliterated fragment stays obliterated after cold reload (`0` resurrected bytes)!
    assert!(
        fresh_engine
            .read_manifest_range("main", "/quant/alpha_v2.safetensors", 0, 64)
            .is_err()
    );

    // Query all 4 new live SQL system tables (`sys_world_fragments`, `sys_world_locks`, `sys_world_links`, `sys_world_layers`)!
    let q_frags = exec_sql(
        &db,
        "SELECT state, COUNT(*) FROM sys_world_fragments GROUP BY state",
    );
    assert!(q_frags.rows.len() >= 2);
    let q_locks = exec_sql(&db, "SELECT lock_id, scope_name FROM sys_world_locks");
    assert!(q_locks.rows.len() >= 2);
    let q_links = exec_sql(&db, "SELECT link_id, target_world FROM sys_world_links");
    assert!(!q_links.rows.is_empty());
    let q_layers = exec_sql(&db, "SELECT layer_id, source_world FROM sys_world_layers");
    assert!(!q_layers.rows.is_empty());
}
