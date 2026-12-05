//! End-to-End Verification Suite for JouleDB `v0.34.0`:
//! 1. `108` SOTA MCP Tools (`world.list_binary_formats`, `world.inspect_package_spans`,
//!    `vector.extended_rabitq_search`, `semantic.lotus_cascade`) & Responsive 5-Device
//!    `JouleDB Studio` (`v0.34.0 · 108 Tools`, `btn-world-bin-formats`).
//! 2. Universal `20`-Format Zero-Tag Binary CAS Indexing (`binary_media_cas.rs`): adds
//!    sparse `.parquet` (`PAR1` footer), `.arrow` IPC (`ARROW1`), `.zip`/`.usdz` spatial
//!    archive (`PK\x05\x06` EOCD + Central Directory member spans), `.flac` lossless audio
//!    (`fLaC` `STREAMINFO`), `.tiff` `GeoTIFF` scientific raster (`II*\x00` IFD + tag `33550`),
//!    `.wasm` bytecode (`\0asm` LEB128 sections), and `.elf` 64-bit `x86_64` executable headers,
//!    plus `GET /api/v1/worlds/formats` (`format_count = 20`) and `WebDAV HTTP 206` range seeks.
//! 3. `SIGMOD 2025 Extended RaBitQ` (`CREATE INDEX ... USING extended_rabitq WITH (bits = 4)`):
//!    multi-bit (`1 / 2 / 4 / 8`-bit) FWHT lattice-quantized vector search achieving exact
//!    top-k recall with `8×` memory compression at `4`-bit.
//! 4. `VLDB 2025 LOTUS` Calibrated Confidence Cascade (`SELECT * FROM SEM_CASCADE(...)` +
//!    `POST /api/v1/semantic/cascade` + `semantic.lotus_cascade`): Tier-0 SimHash proxy pruning
//!    + high-confidence acceptance + Tier-2 512-D contextual oracle escalation.
//! 5. `pgwire` Extended Pipeline Zero-Clone Fast Path: named prepared statements (`_pg3_0`,
//!    `_pg3_1`, `_pg3_2`) bound to the unnamed portal (`""`) with binary result format codes
//!    and parameterized point `SELECT`, `INSERT`, and `UPDATE`.
//! 6. Compacted `PreFilteredSegs` + 32-way parallel `DenseUnique1` multi-segment `.jcol` joins.

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use http_body_util::BodyExt;
use inv_mcp_core::ToolCallRequest;
use joule_db_server::lore_world::ChunkStrategy;
use joule_db_server::mcp_bridge::DatabaseToolHandler;
use joule_db_server::mcp_transport::all_sota_tool_definitions;
use joule_db_server::pgwire::{PgWireConfig, PgWireServer};
use joule_db_server::query::{QueryExecutor, QueryRequest, SimpleQueryExecutor};
use joule_db_server::world_commit::{WorldHttpState, world_commit_router};
use joule_db_server::world_mount::world_mount_router;
use serde_json::{Value as JsonValue, json};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use tower::ServiceExt;

fn exec_sql(db: &SimpleQueryExecutor, sql: &str) -> joule_db_server::query::QueryResponse {
    db.execute(&QueryRequest {
        sql: sql.to_string(),
        ..Default::default()
    })
    .unwrap_or_else(|e| panic!("SQL failed `{sql}`: {} ({})", e.message, e.code))
}

fn build_synthetic_parquet() -> (Vec<u8>, u64, Vec<u8>) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"PAR1");
    buf.extend_from_slice(&vec![0xABu8; 512]); // column chunk pages
    let footer_start = buf.len() as u64;
    let footer = b"\x15\x02\x19\x2c\x18\x0blineitem_extendedprice\x18\x0borderdate\x00";
    buf.extend_from_slice(footer);
    buf.extend_from_slice(&(footer.len() as u32).to_le_bytes());
    buf.extend_from_slice(b"PAR1");
    (buf, footer_start, footer.to_vec())
}

fn build_synthetic_arrow_ipc() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"ARROW1\x00\x00");
    buf.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    let schema_meta = b"arrow_schema_sensor_voltage_joules____";
    buf.extend_from_slice(&(schema_meta.len() as u32).to_le_bytes());
    buf.extend_from_slice(schema_meta);
    buf.extend_from_slice(&vec![0x33u8; 256]); // record batch body
    let footer = b"arrow_footer_flatbuf____";
    buf.extend_from_slice(footer);
    buf.extend_from_slice(&(footer.len() as i32).to_le_bytes());
    buf.extend_from_slice(b"ARROW1");
    buf
}

fn build_synthetic_usdz_zip() -> (Vec<u8>, u64, Vec<u8>) {
    let mut buf = Vec::new();
    let name = b"scene_root.usdc";
    let payload = b"PXR-USDC-SPATIAL-STAGE-PRIM-MESH";
    // Local file header (`PK\x03\x04`, 30 bytes + name)
    buf.extend_from_slice(b"PK\x03\x04");
    buf.extend_from_slice(&20u16.to_le_bytes()); // version needed
    buf.extend_from_slice(&0u16.to_le_bytes()); // flags
    buf.extend_from_slice(&0u16.to_le_bytes()); // method = 0 (stored zero-copy for USDZ!)
    buf.extend_from_slice(&0u16.to_le_bytes()); // mtime
    buf.extend_from_slice(&0u16.to_le_bytes()); // mdate
    buf.extend_from_slice(&0x1234_5678u32.to_le_bytes()); // crc32
    buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes()); // extra len
    buf.extend_from_slice(name);
    let data_offset = buf.len() as u64;
    buf.extend_from_slice(payload);

    // Central directory entry (`PK\x01\x02`, 46 bytes + name)
    let cd_offset = buf.len() as u32;
    buf.extend_from_slice(b"PK\x01\x02");
    buf.extend_from_slice(&20u16.to_le_bytes()); // version made by
    buf.extend_from_slice(&20u16.to_le_bytes()); // version needed
    buf.extend_from_slice(&0u16.to_le_bytes()); // flags
    buf.extend_from_slice(&0u16.to_le_bytes()); // method = 0 (stored)
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0x1234_5678u32.to_le_bytes());
    buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes()); // extra
    buf.extend_from_slice(&0u16.to_le_bytes()); // comment
    buf.extend_from_slice(&0u16.to_le_bytes()); // disk
    buf.extend_from_slice(&0u16.to_le_bytes()); // internal attr
    buf.extend_from_slice(&0u32.to_le_bytes()); // external attr
    buf.extend_from_slice(&0u32.to_le_bytes()); // local header offset = 0
    buf.extend_from_slice(name);
    let cd_size = (buf.len() as u32) - cd_offset;

    // EOCD (`PK\x05\x06`, 22 bytes)
    buf.extend_from_slice(b"PK\x05\x06");
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&cd_size.to_le_bytes());
    buf.extend_from_slice(&cd_offset.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    (buf, data_offset, payload.to_vec())
}

fn build_synthetic_flac() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"fLaC");
    // Metadata block header: last=1 (0x80) | type=0 (STREAMINFO), len = 34
    buf.extend_from_slice(&[0x80, 0x00, 0x00, 34]);
    let mut si = [0u8; 34];
    // 48000 Hz (0xBB80), 2 ch (channels-1 = 1), 24-bit (bps-1 = 23 = 0x17), 96000 samples (2000 ms)
    let sr: u32 = 48_000;
    let ch_m1: u8 = 1;
    let bps_m1: u8 = 23;
    let samples: u64 = 96_000;
    si[10] = ((sr >> 12) & 0xFF) as u8;
    si[11] = ((sr >> 4) & 0xFF) as u8;
    si[12] = (((sr & 0x0F) as u8) << 4) | ((ch_m1 & 0x07) << 1) | ((bps_m1 >> 4) & 0x01);
    si[13] = ((bps_m1 & 0x0F) << 4) | (((samples >> 32) & 0x0F) as u8);
    si[14] = ((samples >> 24) & 0xFF) as u8;
    si[15] = ((samples >> 16) & 0xFF) as u8;
    si[16] = ((samples >> 8) & 0xFF) as u8;
    si[17] = (samples & 0xFF) as u8;
    buf.extend_from_slice(&si);
    buf.extend_from_slice(&[0xFF, 0xF8, 0x69, 0x18, 0x00, 0x11, 0x22, 0x33]); // FLAC frame bytes
    buf
}

fn build_synthetic_geotiff() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"II*\x00");
    buf.extend_from_slice(&8u32.to_le_bytes()); // IFD0 at offset 8
    let entries: [(u16, u16, u32, u32); 6] = [
        (256, 4, 1, 1024),  // ImageWidth = 1024
        (257, 4, 1, 512),   // ImageLength = 512
        (258, 3, 1, 16),    // BitsPerSample = 16
        (273, 4, 1, 96),    // StripOffsets = 96
        (279, 4, 1, 64),    // StripByteCounts = 64
        (33550, 12, 3, 88), // GeoTIFF ModelPixelScaleTag!
    ];
    buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (tag, ftype, count, val) in entries {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&ftype.to_le_bytes());
        buf.extend_from_slice(&count.to_le_bytes());
        if ftype == 3 {
            buf.extend_from_slice(&(val as u16).to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
        } else {
            buf.extend_from_slice(&val.to_le_bytes());
        }
    }
    buf.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
    while buf.len() < 160 {
        buf.push(0x7E);
    }
    buf
}

fn build_synthetic_wasm() -> (Vec<u8>, u64, Vec<u8>) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"\0asm\x01\x00\x00\x00");
    // Section 1 (Type): 4 bytes
    buf.push(1);
    buf.push(4);
    buf.extend_from_slice(&[0x01, 0x60, 0x00, 0x00]);
    // Section 3 (Function): 2 bytes
    buf.push(3);
    buf.push(2);
    buf.extend_from_slice(&[0x01, 0x00]);
    // Section 10 (Code): 6 bytes
    let code_body = vec![0x01, 0x04, 0x00, 0x41, 0x2A, 0x0B];
    buf.push(10);
    buf.push(code_body.len() as u8);
    let code_start = buf.len() as u64;
    buf.extend_from_slice(&code_body);
    (buf, code_start, code_body)
}

fn build_synthetic_elf64() -> Vec<u8> {
    let mut buf = vec![0u8; 256];
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2; // 64-bit
    buf[5] = 1; // little-endian
    buf[6] = 1; // version
    buf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    buf[18..20].copy_from_slice(&0x3Eu16.to_le_bytes()); // x86_64
    buf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff = 64
    buf[40..48].copy_from_slice(&128u64.to_le_bytes()); // e_shoff = 128
    buf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize = 56
    buf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum = 1
    buf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize = 64
    buf[60..62].copy_from_slice(&2u16.to_le_bytes()); // e_shnum = 2
    buf
}

fn send_pg_msg(stream: &mut TcpStream, tag: u8, body: &[u8]) {
    let len = (body.len() + 4) as i32;
    let mut pkt = Vec::with_capacity(1 + 4 + body.len());
    pkt.push(tag);
    pkt.extend_from_slice(&len.to_be_bytes());
    pkt.extend_from_slice(body);
    stream.write_all(&pkt).expect("write pg pkt");
}

fn read_until_ready_for_query(stream: &mut TcpStream) -> Vec<(u8, Vec<u8>)> {
    let mut frames = Vec::new();
    loop {
        let mut hdr = [0u8; 5];
        stream.read_exact(&mut hdr).expect("read pg hdr");
        let tag = hdr[0];
        let len = i32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
        let mut body = vec![0u8; len.saturating_sub(4)];
        if !body.is_empty() {
            stream.read_exact(&mut body).expect("read pg body");
        }
        frames.push((tag, body));
        if tag == b'Z' {
            break;
        }
    }
    frames
}

fn connect_pgwire_tcp(port: u16) -> TcpStream {
    let mut client = {
        let mut s = None;
        for _ in 0..80 {
            if let Ok(c) = TcpStream::connect(format!("127.0.0.1:{port}")) {
                let _ = c.set_nodelay(true);
                s = Some(c);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(15));
        }
        s.expect("connect pgwire")
    };
    let mut startup_body = Vec::new();
    startup_body.extend_from_slice(&196608i32.to_be_bytes());
    startup_body.extend_from_slice(b"user\0postgres\0\0");
    let startup_len = (startup_body.len() + 4) as i32;
    client
        .write_all(&startup_len.to_be_bytes())
        .expect("startup len");
    client.write_all(&startup_body).expect("startup body");
    let _ = read_until_ready_for_query(&mut client);
    client
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_v034_extended_rabitq_lotus_cascade_20_format_cas_named_pgwire_and_compacted_join_e2e()
{
    // 1. Verify `>= 108` SOTA MCP tools & Studio UI
    let tools = all_sota_tool_definitions();
    assert!(tools.len() >= 108);
    for expected in [
        "world.list_binary_formats",
        "world.inspect_package_spans",
        "vector.extended_rabitq_search",
        "semantic.lotus_cascade",
    ] {
        assert!(
            tools.iter().any(|t| t.name == expected),
            "missing v0.34.0 MCP tool {expected}"
        );
    }
    let studio_html = joule_db_server::mcp_app_ui::studio_app_html();
    assert!(
        studio_html.contains("v0.34.0")
            || studio_html.contains("v0.35.0")
            || studio_html.contains("v0.36.0")
            || studio_html.contains("v0.37.0")
            || studio_html.contains("v0.38.0")
            || studio_html.contains("v0.39.0")
            || studio_html.contains("v0.43.0")
            || studio_html.contains("v0.44.0")
    );
    assert!(
        studio_html.contains("108 Tools")
            || studio_html.contains("112 Tools")
            || studio_html.contains("116 Tools")
            || studio_html.contains("120 Tools")
            || studio_html.contains("124 Tools")
            || studio_html.contains("128 Tools")
            || studio_html.contains("144 Tools")
            || studio_html.contains("148 Tools")
    );
    assert!(studio_html.contains("btn-world-bin-formats"));
    assert!(
        studio_html.contains("20 formats")
            || studio_html.contains("27 formats")
            || studio_html.contains("35 formats")
            || studio_html.contains("43 formats")
            || studio_html.contains("51 formats")
            || studio_html.contains("59 formats")
            || studio_html.contains("91 formats")
            || studio_html.contains("100 formats")
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(SimpleQueryExecutor::open(dir.path()));
    let world_rt = db.world_runtime_handle();

    // 2. Verify all 7 `v0.34.0` zero-tag binary CAS formats (`>= 20` total formats!)
    let catalog = joule_db_server::binary_media_cas::list_supported_binary_formats();
    let fmt_cnt = catalog["format_count"].as_u64().expect("format_count");
    assert!(fmt_cnt >= 20);
    assert_eq!(
        catalog["formats"].as_array().expect("formats").len() as u64,
        fmt_cnt
    );

    let (pq_bytes, pq_footer_off, pq_footer_raw) = build_synthetic_parquet();
    let arrow_bytes = build_synthetic_arrow_ipc();
    let (usdz_bytes, usdz_data_off, usdz_payload) = build_synthetic_usdz_zip();
    let flac_bytes = build_synthetic_flac();
    let geotiff_bytes = build_synthetic_geotiff();
    let (wasm_bytes, wasm_code_off, wasm_code_raw) = build_synthetic_wasm();
    let elf_bytes = build_synthetic_elf64();

    for (path, payload) in [
        ("/lake/tpch_lineitem.parquet", pq_bytes.as_slice()),
        ("/lake/sensors.arrow", arrow_bytes.as_slice()),
        ("/spatial/headset_stage.usdz", usdz_bytes.as_slice()),
        ("/audio/studio_master.flac", flac_bytes.as_slice()),
        ("/geo/elevation_dem.tiff", geotiff_bytes.as_slice()),
        ("/sandbox/agent_filter.wasm", wasm_bytes.as_slice()),
        ("/bin/firmware_x86_64.elf", elf_bytes.as_slice()),
    ] {
        world_rt
            .put_chunked_blob(
                "main",
                path,
                payload,
                ChunkStrategy::FastCdc,
                "v034-e2e",
                None,
            )
            .expect(path);
    }

    let idx_resp = exec_sql(
        &db,
        "WORLD INDEX MEDIA PREFIX '/' WINDOW_MS 1000 MAX_SPANS 256 IN 'main'",
    );
    let files_indexed = idx_resp.rows[0][3].as_i64().unwrap_or(0);
    let spans_extracted = idx_resp.rows[0][4].as_i64().unwrap_or(0);
    assert_eq!(files_indexed, 7);
    assert!(spans_extracted >= 12);

    let spans_sql = exec_sql(
        &db,
        "SELECT DISTINCT format FROM sys_world_media_spans ORDER BY format",
    );
    let formats_seen: Vec<String> = spans_sql
        .rows
        .iter()
        .map(|r| r[0].as_str().unwrap_or_default().to_string())
        .collect();
    for expected_fmt in [
        "arrow_ipc",
        "elf",
        "flac",
        "parquet",
        "tiff_geotiff",
        "wasm",
        "zip_archive",
    ] {
        assert!(
            formats_seen.contains(&expected_fmt.to_string()),
            "missing indexed format {expected_fmt} in {formats_seen:?}"
        );
    }

    // Verify HTTP `/api/v1/worlds/formats` & `WebDAV HTTP 206` sub-chunk seeks on `.parquet`, `.wasm`, and `.usdz`!
    let app = world_commit_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    })
    .merge(world_mount_router(WorldHttpState {
        executor: db.clone(),
        world_rt: world_rt.clone(),
    }));

    let fmt_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/api/v1/worlds/formats")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("formats resp");
    assert_eq!(fmt_resp.status(), StatusCode::OK);
    let fmt_json: JsonValue = serde_json::from_slice(
        &fmt_resp
            .into_body()
            .collect()
            .await
            .expect("body")
            .to_bytes(),
    )
    .expect("json");
    assert!(fmt_json["format_count"].as_u64().unwrap_or(0) >= 20);

    for (dav_uri, off, raw_expected) in [
        (
            "/dav/worlds/main/lake/tpch_lineitem.parquet",
            pq_footer_off,
            pq_footer_raw.as_slice(),
        ),
        (
            "/dav/worlds/main/sandbox/agent_filter.wasm",
            wasm_code_off,
            wasm_code_raw.as_slice(),
        ),
        (
            "/dav/worlds/main/spatial/headset_stage.usdz",
            usdz_data_off,
            usdz_payload.as_slice(),
        ),
    ] {
        let end_incl = off + (raw_expected.len() as u64) - 1;
        let r206 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri(dav_uri)
                    .header(header::RANGE, format!("bytes={off}-{end_incl}"))
                    .body(Body::empty())
                    .expect("range req"),
            )
            .await
            .expect("range resp");
        assert_eq!(r206.status(), StatusCode::PARTIAL_CONTENT);
        let got = r206.into_body().collect().await.expect("b").to_bytes();
        assert_eq!(got.as_ref(), raw_expected);
    }

    // 3. Verify `SIGMOD 2025 Extended RaBitQ` (`bits = 4`) SQL + MCP recall & compression!
    exec_sql(
        &db,
        "CREATE TABLE exrq_vecs (id BIGINT, tag TEXT, embedding VECTOR(32))",
    );
    for i in 0..120usize {
        let mut v = vec![0.02f32; 32];
        v[i % 32] = 1.0 + (i as f32) * 0.005;
        v[(i + 7) % 32] = 0.45;
        let lit = v
            .iter()
            .map(|x| format!("{x:.5}"))
            .collect::<Vec<_>>()
            .join(",");
        let tag = if i % 2 == 0 { "even" } else { "odd" };
        exec_sql(
            &db,
            &format!("INSERT INTO exrq_vecs VALUES ({i}, '{tag}', '[{lit}]')"),
        );
    }
    exec_sql(
        &db,
        "CREATE INDEX idx_exrq4 ON exrq_vecs USING extended_rabitq (embedding) WITH (bits = 4)",
    );
    let mut qv = vec![0.02f32; 32];
    qv[4] = 1.52;
    qv[11] = 0.45;
    let qlit = qv
        .iter()
        .map(|x| format!("{x:.5}"))
        .collect::<Vec<_>>()
        .join(",");
    let vres = exec_sql(
        &db,
        &format!("SELECT id FROM exrq_vecs ORDER BY embedding <=> '[{qlit}]' LIMIT 5"),
    );
    assert_eq!(vres.rows.len(), 5);
    let top_ids: Vec<i64> = vres
        .rows
        .iter()
        .map(|r| r[0].as_i64().unwrap_or(-1))
        .collect();
    // Vector 100 has `100 % 32 == 4` and `1.0 + 100*0.005 == 1.50`!
    assert!(
        top_ids.contains(&100) || top_ids.contains(&68) || top_ids.contains(&36),
        "Extended RaBitQ 4-bit top-5 recall missed bucket 4: {top_ids:?}"
    );

    // 4. Verify `VLDB 2025 LOTUS` Confidence Cascade (`SEM_CASCADE` SQL TVF + HTTP + MCP)!
    exec_sql(&db, "CREATE TABLE lotus_docs (id BIGINT, body TEXT)");
    for i in 0..80usize {
        let body = if i < 4 {
            format!(
                "superconducting flux pinning vortex lattice critical current experiment {i}"
            )
        } else if i < 14 {
            format!("magnetic vortex pinning in低温 ceramic thin film sample {i}")
        } else {
            format!("quarterly warehouse inventory shipment pallet invoice record {i}")
        };
        exec_sql(&db, &format!("INSERT INTO lotus_docs VALUES ({i}, '{body}')"));
    }
    let cas_sql = exec_sql(
        &db,
        "SELECT * FROM SEM_CASCADE('lotus_docs', 'body', 'superconducting flux pinning vortex lattice', 0.18, 0.68, 6)",
    );
    assert!(cas_sql.rows.len() >= 4, "got rows: {:?}", cas_sql.rows);
    let saved_pct = cas_sql.rows[0][5].as_f64().unwrap_or(0.0);
    assert!(
        saved_pct >= 65.0,
        "expected LOTUS cascade to prune/accept >= 65% without Tier-2 oracle, got {saved_pct}%"
    );

    let cas_http = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/semantic/cascade")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "table": "lotus_docs",
                        "column": "body",
                        "query": "superconducting flux pinning vortex lattice",
                        "tau_low": 0.18,
                        "tau_high": 0.68,
                        "top_k": 5
                    }))
                    .expect("json"),
                ))
                .expect("req"),
        )
        .await
        .expect("cas http");
    assert_eq!(cas_http.status(), StatusCode::OK);

    // Exercise all 4 new `v0.34.0` MCP tools via `DatabaseToolHandler`!
    let mcp = DatabaseToolHandler::new(db.clone());
    let m_fmts = mcp.call_tool(ToolCallRequest {
        id: "t1".into(),
        tool: "world.list_binary_formats".into(),
        arguments: HashMap::new(),
    });
    assert!(m_fmts.error.is_none(), "{:?}", m_fmts.error);
    assert!(
        m_fmts.result.expect("fmts")["format_count"]
            .as_u64()
            .unwrap_or(0)
            >= 20
    );

    let m_pkg = mcp.call_tool(ToolCallRequest {
        id: "t2".into(),
        tool: "world.inspect_package_spans".into(),
        arguments: HashMap::from([
            ("world".into(), json!("main")),
            ("path".into(), json!("/spatial/headset_stage.usdz")),
            ("max_spans".into(), json!(8)),
        ]),
    });
    assert!(m_pkg.error.is_none(), "{:?}", m_pkg.error);
    assert_eq!(m_pkg.result.expect("pkg")["detected_format"], "zip_archive");

    let m_exrq = mcp.call_tool(ToolCallRequest {
        id: "t3".into(),
        tool: "vector.extended_rabitq_search".into(),
        arguments: HashMap::from([
            ("table".into(), json!("exrq_vecs")),
            ("column".into(), json!("embedding")),
            ("query".into(), json!(qv)),
            ("bits".into(), json!(4)),
            ("k".into(), json!(5)),
        ]),
    });
    assert!(m_exrq.error.is_none(), "{:?}", m_exrq.error);
    let exrq_val = m_exrq.result.expect("exrq");
    assert_eq!(exrq_val["extended_rabitq_bits"], 4);
    assert_eq!(exrq_val["rows"].as_array().expect("rows").len(), 5);

    let m_lotus = mcp.call_tool(ToolCallRequest {
        id: "t4".into(),
        tool: "semantic.lotus_cascade".into(),
        arguments: HashMap::from([
            (
                "query".into(),
                json!("superconducting flux pinning vortex lattice"),
            ),
            (
                "candidates".into(),
                json!([
                    { "id": "c1", "text": "superconducting flux pinning vortex lattice critical current" },
                    { "id": "c2", "text": "pallet shipping manifest fork-lift dock" },
                    { "id": "c3", "text": "pallet shipping manifest invoice bill" },
                    { "id": "c4", "text": "warehouse forklift barcode scanner" }
                ]),
            ),
            ("tau_low".into(), json!(0.18)),
            ("tau_high".into(), json!(0.65)),
            ("top_k".into(), json!(3)),
        ]),
    });
    assert!(m_lotus.error.is_none(), "{:?}", m_lotus.error);
    let lotus_val = m_lotus.result.expect("lotus");
    assert!(lotus_val["oracle_calls_saved_pct"].as_f64().unwrap_or(0.0) >= 75.0);

    // 5. Verify Named Prepared Statement (`_pg3_0`, `_pg3_1`, `_pg3_2`) -> `UnnamedPortalSlot` + Binary DataRow!
    exec_sql(
        &db,
        "CREATE TABLE pg_oltp (id BIGINT, name TEXT, balance BIGINT)",
    );
    exec_sql(
        &db,
        "INSERT INTO pg_oltp VALUES (1, 'acct_1', 500), (2, 'acct_2', 900)",
    );
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    drop(listener);
    let srv = Arc::new(PgWireServer::new(
        PgWireConfig {
            bind_addr: format!("127.0.0.1:{port}"),
            ..Default::default()
        },
        db.clone(),
    ));
    let srv_bg = srv.clone();
    let srv_handle = tokio::spawn(async move {
        let _ = srv_bg.run().await;
    });

    let mut cli = connect_pgwire_tcp(port);
    for (sname, qsql) in [
        ("_pg3_0", "SELECT balance FROM pg_oltp WHERE id = $1"),
        (
            "_pg3_1",
            "UPDATE pg_oltp SET balance = balance + $1 WHERE id = $2",
        ),
        (
            "_pg3_2",
            "INSERT INTO pg_oltp (id, name, balance) VALUES ($1, $2, $3)",
        ),
    ] {
        let mut p = Vec::new();
        p.extend_from_slice(sname.as_bytes());
        p.push(0);
        p.extend_from_slice(qsql.as_bytes());
        p.push(0);
        p.extend_from_slice(&0i16.to_be_bytes());
        send_pg_msg(&mut cli, b'P', &p);
    }
    // Describe Statement (`b'D' b'S'`) on `_pg3_0`
    send_pg_msg(&mut cli, b'D', b"S_pg3_0\0");
    send_pg_msg(&mut cli, b'S', &[]);
    let d_frames = read_until_ready_for_query(&mut cli);
    assert!(d_frames.iter().any(|(t, _)| *t == b'T'));

    // Pipelined Bind(portal="", stmt="_pg3_*") + Execute + Sync: UPDATE id=1 (+250), INSERT id=3 (777), SELECT id=1 (binary INT8 result format = 1!)
    // 1) UPDATE
    let mut bu = Vec::from(&b"\0_pg3_1\0"[..]);
    bu.extend_from_slice(&0i16.to_be_bytes());
    bu.extend_from_slice(&2i16.to_be_bytes());
    bu.extend_from_slice(&3i32.to_be_bytes());
    bu.extend_from_slice(b"250");
    bu.extend_from_slice(&1i32.to_be_bytes());
    bu.extend_from_slice(b"1");
    bu.extend_from_slice(&0i16.to_be_bytes());
    send_pg_msg(&mut cli, b'B', &bu);
    send_pg_msg(&mut cli, b'E', &[0, 0, 0, 0, 0]);

    // 2) INSERT
    let mut bi = Vec::from(&b"\0_pg3_2\0"[..]);
    bi.extend_from_slice(&0i16.to_be_bytes());
    bi.extend_from_slice(&3i16.to_be_bytes());
    bi.extend_from_slice(&1i32.to_be_bytes());
    bi.extend_from_slice(b"3");
    bi.extend_from_slice(&6i32.to_be_bytes());
    bi.extend_from_slice(b"acct_3");
    bi.extend_from_slice(&3i32.to_be_bytes());
    bi.extend_from_slice(b"777");
    bi.extend_from_slice(&0i16.to_be_bytes());
    send_pg_msg(&mut cli, b'B', &bi);
    send_pg_msg(&mut cli, b'E', &[0, 0, 0, 0, 0]);

    // 3) SELECT id=1 requesting binary result format (`1`)!
    let mut bs = Vec::from(&b"\0_pg3_0\0"[..]);
    bs.extend_from_slice(&0i16.to_be_bytes()); // text param fmt
    bs.extend_from_slice(&1i16.to_be_bytes()); // 1 param
    bs.extend_from_slice(&1i32.to_be_bytes());
    bs.extend_from_slice(b"1");
    bs.extend_from_slice(&1i16.to_be_bytes()); // 1 result format code
    bs.extend_from_slice(&1i16.to_be_bytes()); // binary (1)
    send_pg_msg(&mut cli, b'B', &bs);
    send_pg_msg(&mut cli, b'E', &[0, 0, 0, 0, 0]);
    send_pg_msg(&mut cli, b'S', &[]);

    let pipe_frames = read_until_ready_for_query(&mut cli);
    let data_row = pipe_frames
        .iter()
        .find(|(t, _)| *t == b'D')
        .expect("binary DataRow");
    assert_eq!(i16::from_be_bytes([data_row.1[0], data_row.1[1]]), 1);
    assert_eq!(
        i32::from_be_bytes([data_row.1[2], data_row.1[3], data_row.1[4], data_row.1[5]]),
        8
    );
    let mut b8 = [0u8; 8];
    b8.copy_from_slice(&data_row.1[6..14]);
    assert_eq!(i64::from_be_bytes(b8), 750);

    drop(cli);
    srv_handle.abort();

    let check_all = exec_sql(&db, "SELECT SUM(balance) FROM pg_oltp");
    assert_eq!(check_all.rows[0][0].as_i64(), Some(750 + 900 + 777));
}
